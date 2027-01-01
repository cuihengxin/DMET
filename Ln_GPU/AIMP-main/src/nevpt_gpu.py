"""Compatibility import for embed_sim.nevpt_gpu."""
from embed_sim import nevpt_gpu as _impl


def __getattr__(name):
    return getattr(_impl, name)
