"""Compatibility import for embed_sim.df_pt_gpu."""
from embed_sim import df_pt_gpu as _impl


def __getattr__(name):
    return getattr(_impl, name)
