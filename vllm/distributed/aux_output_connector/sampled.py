# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from vllm.forward_context import get_forward_context

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch


def get_sampled_aux_indices() -> dict[str, torch.Tensor]:
    """Per-field packed row indices in output order for this forward, or empty."""
    return get_forward_context().additional_kwargs.get("sampled_aux_indices", {})


@dataclass(slots=True)
class SampledRows:
    indices: dict[str, torch.Tensor] = field(default_factory=dict)
    spans: dict[str, dict[str, slice]] = field(default_factory=dict)

    @classmethod
    def from_batch(
        cls, batch: "InputBatch", requests: dict[str, list[str]]
    ) -> "SampledRows":
        rows = cls()
        parts: dict[str, list[torch.Tensor]] = {}
        offsets: dict[str, int] = {}
        for i, req_id in enumerate(batch.req_ids):
            names = requests.get(req_id)
            if not names:
                continue
            end = (
                batch.num_computed_prefill_tokens_np[i] + batch.num_scheduled_tokens[i]
            )
            if end < batch.prefill_len_np[i]:
                continue
            lo, hi = batch.cu_num_logits_np[i : i + 2]
            for name in names:
                parts.setdefault(name, []).append(batch.logits_indices[lo:hi])
                start = offsets.get(name, 0)
                offsets[name] = start + int(hi - lo)
                rows.spans.setdefault(req_id, {})[name] = slice(start, offsets[name])
        rows.indices = {name: torch.cat(chunks) for name, chunks in parts.items()}
        return rows

    def set_forward_context(self) -> None:
        get_forward_context().additional_kwargs["sampled_aux_indices"] = self.indices
