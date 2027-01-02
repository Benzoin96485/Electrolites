"""One-electron SCF references that diagonalize the bare core Hamiltonian."""


def core_only(mf):
    """Identify the HF1e driver, including its density-fitting wrappers.

    A normal one-electron UHF reference can retain exchange in its virtual
    block and UKS can also have XC. Keep their own response equations.
    """
    return (mf.mol.nelectron == 1 and not hasattr(mf, 'xc')
            and any(cls.__name__ == 'HF1e' for cls in type(mf).__mro__))


def zero_response(dm):
    """The one-body Hamiltonian has no induced mean field."""
    return 0.*dm


def stationary_fock(mf, xp=None, **kwargs):
    """Use the same Fock as the actual solver, including for virtual orbitals."""
    if xp is None:
        from ._population import array_module
        xp = array_module(mf.mo_coeff)
    if not core_only(mf):
        return xp.asarray(mf.get_fock(**kwargs))
    h = xp.asarray(mf.get_hcore())
    if h.ndim == 2 and mf.mo_coeff[0].ndim == 2:
        h = xp.stack((h, h))
    return h
