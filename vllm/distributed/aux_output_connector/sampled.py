# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.distributed.aux_output_connector.fields import (
    SAMPLED_FIELD_BINDERS,
    FieldCaptureContext,
    FieldSnapshot,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass
class SampledFieldBatch:
    tensors: dict[str, torch.Tensor] = field(default_factory=dict)
    ranges: dict[str, dict[str, slice]] = field(default_factory=dict)

    def copy_to_cpu(self) -> dict[str, dict[str, np.ndarray]]:
        result: dict[str, dict[str, np.ndarray]] = {}
        for name, tensor in self.tensors.items():
            rows = tensor.to("cpu", non_blocking=True, copy=True).numpy()
            for req_id, span in self.ranges[name].items():
                result.setdefault(req_id, {})[name] = rows[span]
        return result


@dataclass
class SampledFields:
    requests: dict[str, list[str]] = field(default_factory=dict)
    snapshots: dict[str, FieldSnapshot] = field(default_factory=dict)

    def add_request(
        self,
        req_id: str,
        names: list[str],
        model: torch.nn.Module,
        config: "VllmConfig",
    ) -> None:
        for name in names:
            if name not in self.snapshots:
                self.snapshots[name] = SAMPLED_FIELD_BINDERS[name](model, config)
        self.requests[req_id] = names

    def capture(
        self, batch: "InputBatch", hidden: torch.Tensor
    ) -> SampledFieldBatch | None:
        selections: dict[str, dict[str, slice]] = {}
        for i, req_id in enumerate(batch.req_ids):
            names = self.requests.get(req_id)
            if (
                not names
                or batch.num_computed_prefill_tokens_np[i]
                + batch.num_scheduled_tokens[i]
                < batch.prefill_len_np[i]
            ):
                continue
            start, end = batch.cu_num_logits_np[i : i + 2]
            for name in names:
                selections.setdefault(name, {})[req_id] = slice(start, end)
        if not selections:
            return None
        result = SampledFieldBatch()
        for name, spans in selections.items():
            indices = torch.cat([batch.logits_indices[s] for s in spans.values()])
            ctx = FieldCaptureContext(hidden_states=hidden[indices])
            tensors, metadata = self.snapshots[name](len(indices), ctx)
            rows = tensors.get(name)
            if (
                rows is None
                or metadata
                or len(tensors) != 1
                or rows.ndim != 2
                or rows.shape[0] != len(indices)
                or not rows.shape[1]
                or rows.device != hidden.device
                or not rows.is_floating_point()
            ):
                raise ValueError(
                    f"{name} must return one floating-point [num_logits, width] "
                    "tensor without metadata"
                )
            result.tensors[name] = rows.detach().float().contiguous()
            offset = 0
            result.ranges[name] = {}
            for req_id, span in spans.items():
                end = offset + span.stop - span.start
                result.ranges[name][req_id] = slice(offset, end)
                offset = end
        return result
