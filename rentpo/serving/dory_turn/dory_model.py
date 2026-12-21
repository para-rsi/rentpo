"""Dory weight loader with three digit-initialized, untied vocabulary rows."""
import torch
from vllm.model_executor.models.dory import DoryForCausalLM

from .dory_turn import DIGITS


def extend_vocab(weight):
    return torch.cat((weight, weight[list(DIGITS)]), dim=0)


class DoryTurnForCausalLM(DoryForCausalLM):
    def load_weights(self, weights):
        names = {"backbone.embeddings.weight", "lm_head.weight", "lm_head.logit_scale"}
        seen = set()

        def expanded():
            for name, weight in weights:
                if name in names:
                    if weight.shape[0] + len(DIGITS) != self.config.vocab_size:
                        raise ValueError(f"Unexpected Dory vocabulary width for {name}: {weight.shape}")
                    weight = extend_vocab(weight)
                    seen.add(name)
                yield name, weight

        loaded = super().load_weights(expanded())
        if seen != names:
            raise RuntimeError(f"Missing Dory vocabulary weights: {names - seen}")
        return loaded
