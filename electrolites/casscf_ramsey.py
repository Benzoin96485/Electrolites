"""Static indirect nuclear spin couplings of stationary real CASSCF singlets.

The orbital effects are differentiated on the variational single-state
surface after eliminating the CI tangent. See docs/M6_CASSCF_RAMSEY.md.
"""
import sys
from numbers import Real

import numpy as np
from pyscf import scf
from pyscf.data import nist

from . import _casscf_ramsey_response as response
from . import cas_ramsey as fixed
from . import nmr
from ._cas_ramsey_ci import Sector, multiplet
from ._hfc_gauge import _quadrature
from ._population import host

__all__ = ['spin_spin']


def _reference(ref):
    if ref.mol.spin:
        raise NotImplementedError('singlet with mol.spin=0 required')
    if getattr(ref, 'with_df', None) is not None:
        # The direct GPU driver holds a fitting object only to precondition
        # the orbital optimization. Its converged Hamiltonian is exact.
        gpu = sys.modules.get(__package__+'.casscf_gpu')
        if gpu is None or not isinstance(ref, gpu._GPUDirect):
            raise NotImplementedError('use a stationary exact-integral reference')
    if hasattr(ref, 'ncas'):
        if (getattr(ref.fcisolver, 'nroots', 1) != 1 or hasattr(ref, 'weights')
                or not np.isscalar(ref.e_tot)):
            raise NotImplementedError('single-state CASSCF required')
        if getattr(ref, 'frozen', None) is not None:
            raise NotImplementedError('frozen orbital constraints are not supported')
        if tuple(ref.nelecas)[0] != tuple(ref.nelecas)[1]:
            raise NotImplementedError('equal alpha and beta populations required')
        d = fixed._space(ref, None, None, None, 0)
    else:
        if hasattr(ref, 'xc'):
            raise NotImplementedError('use RHF for the single-determinant limit')
        # All doubly occupied orbitals active. The CI space is a singleton.
        d = fixed._space(ref, ref.mol.nelectron//2, ref.mol.nelectron, None, 0)
    d.c = np.asarray(host(ref.mo_coeff), dtype=float)
    if (d.c.shape != (d.mol.nao, d.mol.nao)
            or not np.allclose(d.c.T @ d.mol.intor_symmetric('int1e_ovlp') @ d.c,
                               np.eye(d.mol.nao), rtol=0., atol=1.e-8)):
        raise ValueError('a complete real S-orthonormal MO matrix is required')
    return d


def _operators(d, terms, atoms):
    fc, sd = 'fc' in terms, 'sd' in terms
    names = ('fc',) if fc else ()
    if sd:
        names += tuple('sd_'+'xyz'[x]+'xyz'[y] for x, y in nmr._SD)
    select = slice(0 if fc else 1, None if sd else 1)
    ops = {}
    if names:
        x = np.concatenate([nmr._spin_operators(d.mol, d.mol.atom_coord(a))[select]
                            for a in atoms])
        ops['spin'] = d.xp.asarray(d.c.T @ x @ d.c)
    if 'pso' in terms:
        x = np.concatenate([nmr._pso(d.mol, d.mol.atom_coord(a)) for a in atoms])
        ops['pso'] = d.xp.asarray(d.c.T @ x @ d.c)
    return names, ops


def _terms(parts, label, x, terms, atoms, pairs):
    k = len(atoms)
    a = len(x)//k
    m = x.reshape(k, a, k, a)
    sub = np.array([m[atoms.index(i), :, atoms.index(j)] for i, j in pairs])
    if label == 'spin':
        parts.update(fixed._spin_parts(sub, terms, np.eye(3)))
    else:
        parts['pso'] = sub
    return sub


def spin_spin(ref, pairs=None, *, terms=nmr.TERMS, backend='cpu', solver='auto',
              grad_tol=1.e-6, stability_tol=1.e-7, metric_tol=1.e-9,
              gap_tol=1.e-7, tol=1.e-9, max_cycle=600, max_memory=None,
              nquad=100, g_factors=None, details=False):
    """Fully relax the orbital and CI tangents of a real CASSCF ground singlet.

    Pass an exact-integral, converged, single-state common-orbital CASSCF
    object (or RHF for the single-determinant limit). The lowest CAS root
    across all spins is recomputed. It must be an isolated singlet. The
    real singlet gradient must pass grad_tol and all four real/imaginary
    singlet/triplet orbital Hessians must be positive on a nonsingular
    tangent space. The solver does not reoptimize a poor reference.

    Select zero-based atom pairs, terms, nquad, nuclear g_factors, backend,
    solver, gap_tol and max_memory (MB) as for cas_ramsey.spin_spin. solver
    applies to the CI equations. The orbital Hessian is always dense.
    K and J give the spin-isotropic Ramsey tensors in 1e19 T^2/J and Hz.
    The _fixed and _relax dictionaries separate the fixed-orbital response
    and the orbital increment. K_spin contains the scalar spin response
    in spin_operators order. details=True returns CI-eliminated Hessians,
    orbital/field derivatives and orbital responses in channels.
    """
    d = _reference(ref)
    terms = (terms,) if isinstance(terms, str) else tuple(terms)
    if not terms or not set(terms) <= set(nmr.TERMS):
        raise ValueError(f'terms must be chosen from {nmr.TERMS}')
    _quadrature(nquad)
    grad_tol = fixed._positive(grad_tol, 'grad_tol')
    stability_tol = fixed._positive(stability_tol, 'stability_tol')
    metric_tol = fixed._positive(metric_tol, 'metric_tol')
    if not isinstance(details, bool):
        raise ValueError('details must be boolean')
    if pairs is not None:
        pairs = [(fixed._index(a, 'atom'), fixed._index(b, 'atom')) for a, b in pairs]
    pairs = nmr._pairs(d.mol, pairs)
    if not pairs:
        raise ValueError('at least one pair of nuclei is required')
    atoms = sorted({a for pair in pairs for a in pair})
    g = nmr.atom_gyro_list(d.mol)
    for a, value in (g_factors or {}).items():
        if (fixed._index(a, 'g factor atom') >= d.mol.natm or not isinstance(value, Real)
                or isinstance(value, bool) or not np.isfinite(value)):
            raise ValueError('invalid nuclear g factor or atom')
        g[a] = value
    memory = fixed._positive(d.mol.max_memory if max_memory is None else max_memory,
                             'max_memory')
    if backend == 'gpu':
        import cupy
        memory = min(memory, .85*cupy.cuda.runtime.memGetInfo()[0]*1.e-6)
    # Reserve the orbital workspace before choosing dense vs iterative CI.
    nfields = len(atoms)*max(int('fc' in terms)+6*('sd' in terms), 3*('pso' in terms))
    reserve = response.coordinates(d, nfields)
    if reserve >= memory:
        raise MemoryError(f'orbital response alone needs about {reserve:.3g} MB, '
                          f'available {memory:.3g} MB')
    fixed._prepare(d, solver, backend, 0, terms, atoms, pairs, tol, max_cycle,
                   gap_tol, memory-reserve)
    d.memory += reserve
    d.sector = Sector(d, 0)
    e, d.ci, gap = d.sector.root(0)
    multiplet(d.xp, d.ci, d.n, d.ne, 0)
    d.sector.resolvent(e, d.ci)
    e_tot = e+d.ecore
    if not abs(e_tot-float(ref.e_tot)) <= 1.e-7:
        raise ValueError('reference energy differs from the exact-integral CAS ground state')
    d.hao = scf.hf.get_hcore(d.mol)
    response.prepare(d, grad_tol, metric_tol, memory)
    names, ops = _operators(d, terms, atoms)
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
    ku = unit/nist.NUC_MAGNETON**2*1.e-19
    ju = unit/nist.PLANCK*np.array([g[a]*g[b] for a, b in pairs])[:, None, None]
    base, change, channels = {}, {}, {}
    out = {}
    for label in response.MODES:
        b, r, diag = response.channel(d, label, ops.get(label), stability_tol, details)
        if diag:
            channels[label] = diag
        if label in ops:
            raw = _terms(base, label, b, terms, atoms, pairs)
            delta = _terms(change, label, r, terms, atoms, pairs)
            if label == 'spin':
                out.update(spin_operators=names, K_spin=ku*(raw+delta),
                           K_spin_fixed=ku*raw, K_spin_relax=ku*delta)
    if 'dso' in terms:
        base['dso'] = fixed._dso(d, d.ci, pairs, nquad)
        change['dso'] = np.zeros_like(base['dso'])
    base['total'] = sum(base.values())
    change['total'] = sum(change.values())
    for key, factor in (('J', ju), ('K', ku)):
        out[key+'_fixed'] = {t: factor*v for t, v in base.items()}
        out[key+'_relax'] = {t: factor*v for t, v in change.items()}
        out[key] = {t: factor*(v+change[t]) for t, v in base.items()}
        out[key+'_iso'] = {t: np.trace(v, axis1=1, axis2=2)/3 for t, v in out[key].items()}
        if 'fc' in terms:
            out[key+'_fc'] = out[key+'_iso']['fc']
    residual = max([d.sector.residual]+[v['residual'] for v in channels.values()])
    out.update(pairs=pairs, atoms=atoms, g_factors=g, ncas=d.n, nelecas=d.ne,
               ncore=d.nc, backend=backend, solver='dense' if d.dense else 'iterative',
               spin=0, root=0, gap=gap, e_tot=e_tot, memory_mb=d.memory, residual=residual,
               state_residual=d.sector.state_residual, matvecs=d.sector.calls,
               ci_size=d.sector.size, orbital_pairs=d.pairs, channels=channels,
               gradient_norm=d.grad, min_metric=d.min_metric)
    return out
