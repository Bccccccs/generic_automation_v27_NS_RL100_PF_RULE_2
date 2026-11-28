"""Condition the interaction on the reconstructed load immediately before the second pulse."""
from dataclasses import replace

import numpy as np
from .taskb_pair_direction import PairInput


def condition(encoded: PairInput, commands, off, *, use_history: bool):
    if off.shape != encoded.additive.shape or not np.isfinite(off).all():
        raise ValueError('全关参考须与命令等长，包含对齐的六区力')
    if encoded.edge is None:
        return encoded
    starts = [np.flatnonzero(q)[0] for q in commands.T if np.any(q)]
    onset = max(starts)
    values = np.zeros(19, dtype=np.float32)
    if use_history and onset >= 1000 and min(starts) < onset:
        # The second jet is still off at all of these samples.
        previous = (off + encoded.additive)[onset-1000:onset] / 5000.
        recent = previous[-250:]
        values[:] = np.r_[previous[-1]-recent.mean(0),recent.mean(0)-previous.mean(0),
                          previous.std(0),1.]
    extra = np.zeros((*encoded.edge.shape[:2],len(values)),dtype=np.float32)
    extra[onset:] = values
    return replace(encoded,edge=np.concatenate((encoded.edge,extra),axis=-1))
