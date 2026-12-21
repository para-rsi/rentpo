"""Mask control rows for ordinary text and keep the per-position native draw."""
import torch
from vllm.v1.sample.logits_processor import AdapterLogitsProcessor

from experiments.native_readout.sampling import nucleus_id
from .dory_turn import NATIVE_VOCAB


class PairedDepth(AdapterLogitsProcessor):
    def is_argmax_invariant(self):
        return False

    def new_req_logits_processor(self, params):
        extras = params.extra_args
        allowed = params.allowed_token_ids

        def process(output_ids, logits):
            if allowed:
                masked = torch.full_like(logits, -torch.inf)
                masked[allowed] = logits[allowed]
                logits = masked
            else:
                logits[NATIVE_VOCAB:] = -torch.inf
            token = nucleus_id(logits, extras["pair_seed"], extras["pair_offset"] + len(output_ids))
            return torch.full_like(logits, -torch.inf).scatter_(0, token.reshape(1), 0.)

        return process
