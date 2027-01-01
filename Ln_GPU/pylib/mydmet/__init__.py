"""Standalone DMET package for GPU4PySCF."""

__version__ = '0.1.0'
__all__ = ['DMET', 'AODMET', 'LODMET']


def __getattr__(name):
    if name in __all__:
        from .dmet import AODMET, DMET

        globals().update(DMET=DMET, AODMET=AODMET, LODMET=DMET)
        return globals()[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
