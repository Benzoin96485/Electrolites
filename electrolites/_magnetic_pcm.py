"""London derivatives of the static C-PCM potential for magnetic Hessians."""

import numpy as np
from pyscf import gto

from ._population import array_module, host, real_array


def _blocks(mol, coords, exponents, block):
    """Coulomb integrals against normalized surface Gaussians or point charges."""
    # int2e_gg1 carries both London factors on the first electron pair.
    # On the second electron the ket is 1 and the bra is the charge.
    unit = gto.fakemol_for_charges(np.zeros((1, 3)), expnt=1.)
    unit._env[unit._bas[0, gto.PTR_EXP]] = 0.
    unit._env[unit._bas[0, gto.PTR_COEFF]] = np.sqrt(4*np.pi)
    unit.cart = mol.cart
    n = mol.nbas
    for start in range(0, len(coords), block):
        idx = slice(start, start+block)
        if exponents is None:
            charges = gto.fakemol_for_charges(coords[idx])
        else:
            charges = gto.fakemol_for_charges(coords[idx], expnt=exponents[idx])
        charges.cart = mol.cart
        system = mol + charges + unit
        t = system.nbas-1
        yield idx, system, (0, n, 0, n, n, t, t, t+1)


def _integrals(mol, dm, coords, exponents, q, *, block=None, order=2):
    """Return the surface ESP, static potential and requested London derivatives."""
    n = mol.nao
    if block is None:
        budget = min(64*1024**2, mol.max_memory*1.e5)
        block = max(1, int(budget/(9*n*n*8)))
    potential = np.zeros_like(dm)
    f1 = np.zeros((3, n, n)) if order else None
    e2 = np.zeros(9)
    electronic = np.empty_like(q)
    for idx, system, shells in _blocks(mol, coords, exponents, block):
        def eri(name, comp):
            a = system.intor(name, comp=comp, shls_slice=shells)
            return a.reshape(comp, n, n, -1)

        j = eri('int2e', 1)[0]
        electronic[idx] = np.einsum('ijs,ji->s', j, dm)
        potential -= j @ q[idx]
        del j
        # The imaginary unit has been removed as in _vcd._fock. The
        # derivative represented by libcint ig1 has the opposite sign.
        if order:
            f1 += eri('int2e_ig1', 3) @ q[idx]
        if order == 2:
            e2 -= np.einsum('xij,ji->x', eri('int2e_gg1', 9) @ q[idx], dm)
    return electronic, potential, f1, e2.reshape(3, 3) if order == 2 else None


def prepare(mf):
    """Return an unwrapped view with the solved MOs, and the two extra terms."""
    from ._tda_cpcm import _check
    from .td_point_potential import _is_point

    if not mf.converged:
        raise ValueError('converge the SCF reference first')
    pcm = mf.with_solvent
    if array_module(mf.mo_coeff) is np:
        from pyscf.solvent.pcm import PCM
    else:
        from gpu4pyscf.solvent.pcm import PCM
    point = _is_point(pcm)
    if point:
        if pcm is not getattr(mf, '_point_model', None):
            raise ValueError('C-PCM point potential does not match its SCF driver')
        mf._check_solved()
    elif hasattr(mf, '_point_model'):
        raise ValueError('mismatched point-potential SCF driver')
    _check(pcm, mf.mol, PCM)
    data = pcm._intermediates
    if ('e_solvent' not in mf.scf_summary or pcm.v is None
            or 'q_sym' not in data or 'v_grids' not in data):
        raise ValueError('solve SCF with the attached C-PCM field')
    q = real_array(np, host(data['q_sym']), 'C-PCM charges')
    v = real_array(np, host(data['v_grids']), 'surface potentials')
    coords = host(pcm.surface['grid_coords'])
    if q.shape != (len(coords),) or v.shape != q.shape:
        raise ValueError('invalid C-PCM surface charges or potentials')
    e = float(mf.scf_summary['e_solvent'])
    if not np.isclose(.5*q @ v, e, atol=1e-9, rtol=0.):
        raise ValueError('stale C-PCM energy, rerun SCF')
    bare = mf.undo_solvent()
    return bare, (q, v, coords, point)


def response(mf, state, *, order=2):
    """At zero field, the derivative of the scalar ESP vanishes by time reversal."""
    q, v, coords, point = state
    pcm = mf.with_solvent
    dm = host(mf.make_rdm1())
    if dm.ndim == 3:
        dm = dm.sum(axis=0)
    exp = None if point else host(pcm.surface['charge_exp'])**2
    el, potential, f1, e2 = _integrals(mf.mol, dm, coords, exp, q, order=order)
    if (not np.allclose(host(pcm.v_grids_n)-el, v, atol=1e-8, rtol=0.)
            or not np.allclose(host(pcm.v), potential, atol=1e-8, rtol=0.)):
        raise ValueError('inconsistent C-PCM charges or density, rebuild and solve SCF again')
    return f1, e2
