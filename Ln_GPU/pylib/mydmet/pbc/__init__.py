"""Gamma-point periodic DMET and spin-orbit state interaction."""

__all__ = ['DMET', 'AODMET', 'LODMET', 'PeriodicSISO', 'ROHF']


def __getattr__(name):
    if name == 'ROHF':
        from .rohf import ROHF

        globals()[name] = ROHF
        return ROHF
    if name == 'PeriodicSISO':
        from .siso import PeriodicSISO

        globals()[name] = PeriodicSISO
        return PeriodicSISO
    if name in ('DMET', 'AODMET', 'LODMET'):
        from .dmet import AODMET, DMET

        globals().update(DMET=DMET, AODMET=AODMET, LODMET=DMET)
        return globals()[name]
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
