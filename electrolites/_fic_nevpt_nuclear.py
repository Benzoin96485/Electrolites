"""Analytic nuclear derivatives of the orbital-relaxed FIC-NEVPT series."""
import numpy as np
from pyscf import gto, scf
from pyscf.grad import rhf as rhf_grad

from electrolites._population import host
from electrolites.fic_nevpt_relax import _check_close, _sym


def _reference(mol, reference, mc, *, fit=None):
    """Check the field-free Hamiltonian even if the response is cached."""
    if reference in ('casci', 'sa-casci'):
        raise ValueError("choose 'rhf', 'casscf' or 'sa-casscf' orbital response for nuclear gradients")
    if not np.all(mc.converged) or (reference == 'rhf' and not mc._scf.converged):
        raise ValueError('a converged reference is required for nuclear gradients')
    if (mol.has_ecp() or mol._pseudo or mol.omega
            or np.any(mol._atm[:, gto.mole.NUC_MOD_OF] != gto.mole.NUC_POINT)
            or any(getattr(obj, 'with_df', None) is not None and obj.with_df is not fit
                   for obj in (mc, mc._scf))
            or any(getattr(obj, key, None) is not None for obj in (mc, mc._scf)
                   for key in ('with_x2c', 'with_solvent', 'mm_mol'))):
        raise NotImplementedError('use a vacuum all-electron point-nucleus Coulomb Hamiltonian')
    # The result owns a copy of the molecule. Exclude changes to centres,
    # basis data or the interaction since the energy calculation.
    start = gto.mole.PTR_ENV_START
    for other in (mc.mol, mc._scf.mol):
        if (other.cart != mol.cart or other.omega or other.nelec != mol.nelec
                or not np.array_equal(other._atm, mol._atm)
                or not np.array_equal(other._bas, mol._bas)
                or not np.array_equal(other._env[start:], mol._env[start:])):
            raise ValueError('the matching geometry and basis are required')
    _check_close(mc.get_hcore(), scf.hf.get_hcore(mol), 'field-free core Hamiltonian', 1e-12)
    _check_close(mc.energy_nuc(), mol.energy_nuc(), 'nuclear repulsion', 1e-12)


def _transform(xp, c, pair):
    """Transform each MO index in turn, with one order-batched intermediate."""
    # Contract the last slot, inserting the new AO index after the order.
    for _ in range(4):
        pair = xp.moveaxis(xp.tensordot(pair, c, axes=(-1, 1)), -1, 1)
    return pair


def _contract(xp, mol, density, pair, weighted, *, fitted_two=None):
    """Atom-blocked AO terms, optionally with a precontracted RI derivative."""
    hcore = rhf_grad.Gradients(scf.RHF(mol)).hcore_generator(mol)
    ds = xp.asarray(rhf_grad.get_ovlp(mol))
    shape = (len(density), mol.natm, 3)
    one = xp.empty(shape)
    two = xp.zeros(shape) if fitted_two is None else xp.asarray(fitted_two)
    pulay = xp.empty(shape)
    for a, (sh0, sh1, p0, p1) in enumerate(mol.aoslice_by_atom()):
        dh = xp.asarray(hcore(a))
        one[:, a] = xp.einsum('kij,xij->kx', density, dh)
        # dS below contains only the row derivative. The conjugate column
        # makes an equal contribution for real symmetric W.
        block = slice(p0, p1)
        pulay[:, a] = -2 * xp.einsum('kij,xij->kx', weighted[:, block], ds[:, block])
        if fitted_two is not None or sh0 == sh1:
            continue
        # ip1 is the electronic gradient on the first AO. Each of the four
        # slots gives the same contraction with the eightfold ERI derivative
        # density. Centre derivative and ERI prefactor give -4 / 2.
        dg = xp.asarray(mol.intor('int2e_ip1', comp=3, aosym='s1',
                                 shls_slice=(sh0, sh1, 0, mol.nbas, 0, mol.nbas, 0, mol.nbas)))
        two[:, a] = -2 * xp.einsum('kijrs,xijrs->kx', pair[:, block], dg)
        del dg
    nuclear = np.zeros(shape)
    nuclear[0] = rhf_grad.grad_nuc(mol)
    return dict(one_body=host(one), two_body=host(two), pulay=host(pulay), nuclear=nuclear)


def nuclear_gradient(properties, *, by_order, components):
    r = properties._result
    properties._nuclear_reference()
    response = properties._response(pairs=True)
    # After all orbital constraints have been eliminated, rotations of the
    # complete orthonormal frame cannot change any energy increment.
    a = response.weighted
    _check_close(2 * (a - a.swapaxes(1, 2)), 0., 'relaxed orbital stationarity', 2e-7)
    density, gamma = response.density, response.pair
    if not by_order:
        # Sum before transferring and back-transforming the O(n^4) arrays.
        density, gamma, a = (x.sum(0, keepdims=True) for x in (density, gamma, a))
    xp = r._space.data.xp
    c = xp.asarray(r.mo_coeff)
    dm = c @ xp.asarray(density) @ c.T
    weighted = c @ xp.asarray(_sym(a)) @ c.T
    pair = fitted = None
    if response.fitting is None:
        pair = _transform(xp, c, xp.asarray(gamma))
    else:
        fitted = sum(properties._fitting_terms().values())
        if not by_order:
            fitted = fitted.sum(0, keepdims=True)
    parts = _contract(xp, r._mol, dm, pair, weighted, fitted_two=fitted)
    if not by_order:
        parts = {key: value[0] for key, value in parts.items()}
    total = sum(parts.values())
    if not np.all(np.isfinite(total)):
        raise ArithmeticError('nonfinite nuclear gradient')
    return dict(parts, total=total) if components else total
