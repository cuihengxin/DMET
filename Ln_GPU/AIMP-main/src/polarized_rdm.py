"""Compatibility import for embed_sim.polarized_rdm."""
from embed_sim import polarized_rdm as _impl


def __getattr__(name):
    return getattr(_impl, name)
