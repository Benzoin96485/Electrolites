"""Clark–Davidson local spins for determinants and correlated CAS states.

Fragment indices and atom indices are zero-based. The default Löwdin*
projector orthogonalizes within fragments before global symmetric
orthogonalization. See ORCA 7 §5.1.10 and docs/M3_POPULATION.md.
"""
from numbers import Integral

import numpy as np

from ._population import array_module, host, real_array, spin_dm
from .dlpno.fragments import _partition

__all__ = ['local_spin', 'from_rdms', 'from_cas']


def _roots(s, xp):
    e, v = xp.linalg.eigh(s)
    if float(e.min()) <= 1e-12:
        raise ValueError('linearly dependent AO basis for the local spin projector')
    return xp.sqrt(e), v


def _projector(mol, fragments, projector, xp):
    """Map AO coefficients to an orthonormal basis and its fragment labels."""
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('molecular local spins only')
    if fragments is None:
        fragments = [(i,) for i in range(mol.natm)]
    labels = _partition(mol.natm, fragments, 'atom')
    aos = mol.aoslice_by_atom()
    group = np.repeat(labels, aos[:, 3] - aos[:, 2])
    sites = np.arange(len(fragments))
    if len(np.unique(group)) != len(sites):
        raise ValueError('each fragment must have at least one AO')
    mask = xp.asarray(group[:, None] == sites, dtype=xp.float64)
    s = xp.asarray(mol.intor_symmetric('int1e_ovlp'))
    if projector == 'lowdin':
        root, v = _roots(s, xp)
        return (v * root) @ v.T, mask
    if projector != 'lowdin_star':
        raise ValueError("projector must be 'lowdin' or 'lowdin_star'")
    # U removes intra-fragment overlap. The MO transform is (U S U)^1/2 U^-1.
    within = s * xp.asarray(group[:, None] == group)
    root, v = _roots(within, xp)
    u, inv = (v / root) @ v.T, (v * root) @ v.T
    root, v = _roots(u @ s @ u, xp)
    return (v * root) @ (v.T @ inv), mask


def _result(xp, corr, n, sz, projector):
    corr = host((corr + corr.T) * .5)
    local = corr.diagonal().copy()
    if not np.isfinite(corr).all() or local.min() < -1e-8:
        raise ValueError('invalid local spin, check the supplied density matrices')
    return dict(correlation=corr, s2=local, total_s2=float(corr.sum()),
                effective_spin=(np.sqrt(1 + 4*np.maximum(local, 0)) - 1) * .5,
                population=host(n), sz=None if sz is None else host(sz),
                projector=projector, backend='cpu' if xp is np else 'gpu')


def local_spin(mf, fragments=None, *, dm=None, projector='lowdin_star'):
    """Return <S_A.S_B>, diagonal <S_A²>, <Sz_A>, populations and effective S.

    For real, collinear single determinants (including the KS determinant).
    The full symmetric correlation matrix sums to <S²>. Omitted fragments
    give one site per atom. A correlated density requires :func:`from_rdms`.
    """
    xp, d = spin_dm(mf, dm)
    transform, mask = _projector(mf.mol, fragments, projector, xp)
    d = transform @ d @ transform.T
    if not bool(xp.allclose(d @ d, d, atol=1e-7, rtol=0)):
        raise ValueError('local_spin requires idempotent spin densities, use from_rdms for CAS')
    a, b = d
    n = (a + b).diagonal() @ mask
    if abs(float(n.sum())-mf.mol.nelectron) > 1e-6:
        raise ValueError('determinant electron count disagrees with the molecule')
    sz = .5 * ((a - b).diagonal() @ mask)
    exchange = mask.T @ (.25 * (a*a + b*b) + a*b) @ mask
    corr = .75 * xp.diag(n) + xp.outer(sz, sz) - exchange
    return _result(xp, corr, n, sz, projector)


def from_rdms(mol, mo_coeff, dm1, dm2, fragments=None, *, ncore=0,
              spin_dm1=None, include_core=False, projector='lowdin_star', backend=None):
    """Local spins from spin-summed active-space 1- and 2-RDMs.

    Use PySCF make_rdm12 ordering, dm2[p,q,r,s] = <p⁺ r⁺ s q> summed
    over spins, with trace N(N-1). Columns of mo_coeff start with ncore
    doubly occupied orbitals, then the active orbitals. Optional spin_dm1
    is the alpha-minus-beta 1-RDM for <Sz_A>. Only the active 2-RDM is
    needed. By default the partition includes only active electrons, as in
    the ORCA CAS controls. Set include_core=True for all-electron fragment
    populations and spin correlations including core exchange. backend='gpu'
    selects device contractions when a solver returns NumPy arrays.
    """
    if backend not in (None, 'cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if backend == 'gpu':
        import cupy as xp
    else:
        xp = np if backend == 'cpu' else array_module(mo_coeff)

    def array(a, name):
        return real_array(xp, host(a) if xp is np else a, name)

    if isinstance(ncore, bool) or not isinstance(ncore, Integral) or ncore < 0:
        raise ValueError('ncore must be a nonnegative integer')
    c = array(mo_coeff, 'MO coefficients')
    d = array(dm1, '1-RDM')
    g = array(dm2, '2-RDM')
    if d.ndim != 2 or d.shape[0] != d.shape[1] or g.shape != d.shape*2:
        raise ValueError('expected matching active 1- and 2-RDM dimensions')
    na = len(d)
    ne = mol.nelectron - 2*ncore
    if (na == 0 or ne < 0 or ne > 2*na or c.ndim != 2 or c.shape[0] != mol.nao
            or c.shape[1] < ncore+na):
        raise ValueError('incompatible active space, core or MO dimensions')
    if (abs(float(d.trace())-ne) > 1e-7
            or not bool(xp.allclose(d, d.T, atol=1e-8, rtol=0))
            or not bool(xp.allclose(xp.einsum('pqrr->pq', g), (ne-1)*d, atol=1e-7, rtol=0))):
        raise ValueError('RDM traces or contraction disagree with the active electron count')
    transform, mask = _projector(mol, fragments, projector, xp)
    u = transform @ c[:, :ncore+na]
    if not bool(xp.allclose(u.T @ u, xp.eye(u.shape[1]), atol=1e-7, rtol=0)):
        raise ValueError('core and active MOs must be orthonormal in the AO metric')
    core, active = u[:, :ncore], u[:, ncore:]
    p = active.T @ (mask.T[:, :, None] * active)
    n = xp.einsum('aij,ij->a', p, d)
    corr = xp.zeros((len(p), len(p)))
    if include_core and ncore:
        # Terms with at least one closed-shell index reduce to exchange.
        closed = core @ core.T
        density = active @ d @ active.T
        n += 2 * (closed.diagonal() @ mask)
        corr -= 1.5 * (mask.T @ (closed * (closed + density)) @ mask)
    # The remaining spin trace uses the direct and exchanged active 2-RDM.
    corr += .75 * xp.diag(n)
    p = p.reshape(len(p), -1)
    corr -= .25 * (p @ (g + 2*g.transpose(0, 3, 2, 1)).reshape(na*na, -1) @ p.T)
    sz = None
    if spin_dm1 is not None:
        spin = array(spin_dm1, 'spin 1-RDM')
        if spin.shape != d.shape or not bool(xp.allclose(spin, spin.T, atol=1e-8, rtol=0)):
            raise ValueError('expected a symmetric active spin 1-RDM')
        sz = .5 * (p @ spin.ravel())
    result = _result(xp, corr, n, sz, projector)
    result['include_core'] = include_core
    return result


def from_cas(mc, fragments=None, *, state=0, include_core=False, projector='lowdin_star',
             backend=None):
    """Analyze a zero-based CAS root. By default only active electrons contribute."""
    from pyscf.mcscf.addons import StateAverageFCISolver, StateAverageMixFCISolver
    solver = mc.fcisolver
    if isinstance(solver, StateAverageMixFCISolver) or not isinstance(mc.ncore, Integral):
        raise NotImplementedError('mixed solvers and unrestricted CAS orbitals need explicit RDMs')
    if isinstance(solver, StateAverageFCISolver):
        solver = solver.undo_state_average()
    roots = mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci]
    if (isinstance(state, bool) or not isinstance(state, Integral)
            or not 0 <= state < len(roots) or roots[state] is None):
        raise ValueError('select a computed CAS root by zero-based index')
    if not np.all(mc.converged):
        raise ValueError('converge the CAS calculation before analyzing local spin')
    ci = roots[state]
    d, g = solver.make_rdm12(ci, mc.ncas, mc.nelecas)
    a, b = solver.make_rdm1s(ci, mc.ncas, mc.nelecas)
    return from_rdms(mc.mol, mc.mo_coeff, d, g, fragments, ncore=mc.ncore,
                     spin_dm1=a-b, include_core=include_core, projector=projector, backend=backend)
