"""A seed ensemble of one predictor: copies that differ only in their initial weights.

Everything around the predictor (encoders, readout heads, training batches) is shared, so the copies' disagreement on
an input shows how far training leaves the prediction open there.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Iterable, Iterator

import torch
from torch import nn


class EnsemblePredictor(nn.Module):
    """``members[0]`` is the given predictor; the others are copies whose linear layers are drawn again as ``nn.Linear``
    initializes them, each copy from its own generator, so building them leaves the global random stream untouched.
    ``member`` picks the copy that answers; None answers with the copies' mean."""

    def __init__(self, first: nn.Module, count: int):
        super().__init__()
        self.members = nn.ModuleList([first])
        for seed in range(1, count):
            member = copy.deepcopy(first)
            generator = torch.Generator().manual_seed(seed)
            for layer in member.modules():
                if isinstance(layer, nn.Linear):
                    bound = layer.in_features ** -0.5
                    for parameter in (layer.weight, layer.bias):
                        parameter.data.copy_(torch.empty(parameter.shape).uniform_(-bound, bound, generator=generator))
            self.members.append(member)
        self.member: int | None = None

    def forward(self, *inputs: torch.Tensor):
        if self.member is not None:
            return self.members[self.member](*inputs)
        outputs = [member(*inputs) for member in self.members]
        if isinstance(outputs[0], tuple):
            return tuple(torch.stack(parts).mean(0) for parts in zip(*outputs))
        return torch.stack(outputs).mean(0)


def each_member(predictor: EnsemblePredictor) -> Iterator[int]:
    """One pass per member, with that member answering during the pass; then the answer is as it was before."""
    before = predictor.member
    try:
        for index in range(len(predictor.members)):
            predictor.member = index
            yield index
    finally:
        predictor.member = before


@contextmanager
def answering(predictors: Iterable[nn.Module], member: int | None) -> Iterator[None]:
    """Within the block, ``member`` answers for each ensemble among ``predictors``; None leaves them as they are."""
    ensembles = [predictor for predictor in predictors if isinstance(predictor, EnsemblePredictor)] if member is not None else []
    before = [predictor.member for predictor in ensembles]
    for predictor in ensembles:
        if not 0 <= member < len(predictor.members):
            raise ValueError(f"member {member} of an ensemble of {len(predictor.members)}")
        predictor.member = member
    try:
        yield
    finally:
        for predictor, earlier in zip(ensembles, before):
            predictor.member = earlier
