"""Fixed-orbital CASCI Ramsey tensors of an isolated spin multiplet (I07).

See docs/M6_CAS_RAMSEY.md for the projected energy centroid, its distinction
from a thermal response and how to choose the active space and target state.
"""
from math import comb
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo, gto, scf
from pyscf.data import nist
from pyscf.fci import direct_spin1

from . import nmr
from ._cas_ramsey_ci import Sector, multiplet, one_body, populations
from ._hfc_gauge import _diamagnetic, _quadrature
from ._population import host

__all__ = ['spin_spin']


def _index(v, name):
    if not isinstance(v, Integral) or isinstance(v, bool) or v < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(v)


def _positive(v, name):
    if not isinstance(v, Real) or isinstance(v, bool) or not np.isfinite(v) or v <= 0:
        raise ValueError(f'{name} must be positive and finite')
    return float(v)


def _space(ref, ncas, nelecas, mo_coeff, spin):
    mol = ref.mol
    if (hasattr(mol, 'lattice_vectors') or mol.has_ecp() or mol._pseudo
            or np.any(mol._atm[:, gto.NUC_MOD_OF] != gto.NUC_POINT)):
        raise NotImplementedError('expected an all-electron molecule with point nuclei')
    for obj in (ref, getattr(ref, '_scf', None)):
        for flag in ('with_solvent', 'with_x2c', 'with_pressure', 'mm_mol'):
            if getattr(obj, flag, None) is not None:
                raise NotImplementedError(f'{flag} not included in the vacuum CAS Hamiltonian')
    if mo_coeff is None:
        if not np.all(host(getattr(ref, 'converged', True))):
            raise ValueError('converge the reference or supply mo_coeff explicitly')
        mo_coeff = ref.mo_coeff
    c = host(mo_coeff)
    if c.ndim != 2 or c.shape[0] != mol.nao or c.dtype.kind != 'f' or not np.isfinite(c).all():
        raise ValueError('expected a common finite real AO-by-MO orbital matrix')
    is_cas = hasattr(ref, 'ncas') and hasattr(ref, 'nelecas')
    if is_cas:
        if ncas is not None or nelecas is not None:
            raise ValueError('a CAS reference already defines ncas and nelecas')
        ncas, nelecas = ref.ncas, ref.nelecas
    elif ncas is None and nelecas is None:
        ncas, nelecas = c.shape[1], mol.nelectron
    n = _index(ncas, 'ncas')
    if not 1 <= n < 64:
        raise ValueError('require 1 <= ncas < 64')
    if isinstance(nelecas, (tuple, list)) and len(nelecas) == 2:
        na, nb = (_index(x, 'nelecas') for x in nelecas)
        ne = na+nb
        if max(na, nb) > n:
            raise ValueError('active spin population exceeds ncas')
        if spin is None:
            spin = abs(na-nb)
    else:
        ne = _index(nelecas, 'nelecas')
    ncore, rem = divmod(mol.nelectron-ne, 2)
    if (ne < 1 or ne > 2*n or rem or ncore < 0 or ncore+n > c.shape[1]
            or (is_cas and ncore != ref.ncore)):
        raise ValueError('inconsistent active space or doubly occupied core')
    spin = _index(abs(mol.spin) if spin is None else spin, 'spin')
    if spin > min(ne, 2*n-ne) or (ne-spin) % 2:
        raise ValueError('spin=2S incompatible with the active electrons and orbitals')
    c = np.asarray(c[:, :ncore+n], dtype=float)
    if not np.allclose(c.T @ mol.intor_symmetric('int1e_ovlp') @ c,
                       np.eye(ncore+n), rtol=0, atol=1.e-8):
        raise ValueError('core and active orbitals must be S-orthonormal')
    return SimpleNamespace(mol=mol, core=c[:, :ncore], active=c[:, ncore:],
                           n=n, ne=ne, spin=spin)


def _prepare(d, solver, backend, root, terms, atoms, pairs, tol, max_cycle, gap_tol, max_memory):
    n, ne, spin = d.n, d.ne, d.spin
    if backend not in ('cpu', 'gpu'):
        raise ValueError("backend must be 'cpu' or 'gpu'")
    if solver not in ('dense', 'iterative', 'auto'):
        raise ValueError("solver must be 'dense', 'iterative' or 'auto'")
    root = _index(root, 'root')
    d.tol = _positive(tol, 'tol')
    d.max_cycle = _index(max_cycle, 'max_cycle')
    if not d.max_cycle:
        raise ValueError('max_cycle must be positive')
    d.gap_tol = _positive(gap_tol, 'gap_tol')
    d.eigen_tol = min(d.tol, 1.e-9, .01*d.gap_tol)
    na, nb = populations(ne, ne % 2)
    size = comb(n, na)*comb(n, nb)
    if root >= size:
        raise ValueError('root outside the minimal-|M_S| sector')
    if size >= 2**31:
        raise MemoryError('CAS sector exceeds signed 32-bit determinant indexing')
    d.ncv = min(size-1, max(28, 2*root+10))
    has_spin = 'fc' in terms or 'sd' in terms
    edge = min(spin+2*has_spin, ne, 2*n-ne)
    d.sectors = list(range(-edge, edge+1, 2))
    strings = max(comb(n, populations(ne, m)[0]) for m in d.sectors)
    memory = _positive(d.mol.max_memory if max_memory is None else max_memory, 'max_memory')
    d.xp = np
    if backend == 'gpu':
        import cupy
        d.xp = cupy
        memory = min(memory, .85*cupy.cuda.runtime.memGetInfo()[0]*1.e-6)
    # CI arrays including all partners, blocked sources, response work vectors,
    # operator/address tables and, for GPU sigma, two padded beta tiles.
    nop = max(int('fc' in terms)+6*('sd' in terms), 3*('pso' in terms))
    words = (size*(spin+5+(len(atoms)+6)*nop) + 4*n**4
             + 40*d.mol.nao**2 + len(atoms)*10*n*n
             + 6*n*n*strings*(len(d.sectors) if backend == 'gpu' else 1)
             + len(pairs)*(4*(spin+1)*nop**2+300))
    if backend == 'gpu' and 'dso' in terms:
        # The default spin-free RDM kernel tiles T[pq,I] at 2 GiB.
        words += min(n*n*size, 2**28)
    dense = 8.e-6*(words+12*size**2)
    restart_ok = root+4 <= size
    d.dense = solver == 'dense' or (solver == 'auto' and size <= 500
                                    and (dense <= memory or not restart_ok))
    d.memory = dense
    if not d.dense:
        if size > 1 and not restart_ok:
            raise ValueError('iterative solver needs at least three states above root, use dense')
        if backend == 'gpu' and strings >= 65536:
            raise NotImplementedError('GPU CI products require <65536 strings for each spin')
        tile = n*(n+1)*strings*32 if backend == 'gpu' else 0
        d.memory = 8.e-6*(words+size*(2*d.ncv+35)+tile)
    if d.memory > memory:
        raise MemoryError(f'CAS response needs about {d.memory:.3g} MB, available {memory:.3g} MB')
    core, active = d.core, d.active
    h = scf.hf.get_hcore(d.mol)
    d.dcore = 2.*core @ core.T
    v = 0.
    if core.shape[1]:
        j, k = scf.hf.get_jk(d.mol, d.dcore, hermi=1)
        v = j-.5*k
    d.ecore = d.mol.energy_nuc()+np.sum(d.dcore*(h+.5*v))
    d.h = active.T @ (h+v) @ active
    d.eri = ao2mo.kernel(d.mol, active, compact=True, max_memory=memory)
    if not d.dense:
        d.packed = d.xp.asarray(direct_spin1.absorb_h1e(d.h, d.eri, n, ne, .5))
    return root


def _operators(d, terms, atoms):
    fc, sd = 'fc' in terms, 'sd' in terms
    names = ('fc',) if fc else ()
    if sd:
        names += tuple('sd_'+'xyz'[x]+'xyz'[y] for x, y in nmr._SD)
    select = slice(0 if fc else 1, None if sd else 1)
    spin, pso = {}, {}
    for a in atoms:
        r = d.mol.atom_coord(a)
        if names:
            op = nmr._spin_operators(d.mol, r)[select]
            spin[a] = d.xp.asarray(d.active.T @ op @ d.active)
        if 'pso' in terms:
            pso[a] = d.xp.asarray(d.active.T @ nmr._pso(d.mol, r) @ d.active)
    return names, spin, pso


def _bilinear(d, sector, pairs, ci, m, delta, ops, spin):
    """2 <A ci|Q(E-H)^-1 Q|B ci>, real factors of common phases only."""
    b = {i: one_body(d.xp, ci, d.n, populations(d.ne, m), op, delta, spin)
         for i, op in ops.items()}
    k = len(next(iter(ops.values())))
    out = np.empty((len(pairs), k, k))
    # Group by the right nucleus so only one block of responses is needed.
    for j in sorted({j for _, j in pairs}):
        response = sector.inverse(b[j])
        for p, (i, a) in enumerate(pairs):
            if a == j:
                out[p] = 2*host(b[i] @ response.T)
    return out


def _spin_parts(raw, terms, metric):
    fc = 'fc' in terms
    parts = {}

    def contract(left, right):
        return np.einsum('xpu,pq,auv,yqv->axy', left, metric, raw, right)

    if fc:
        f = np.zeros((3, 3, raw.shape[-1]))
        f[:, :, 0] = np.eye(3)
        parts['fc'] = contract(f, f)
    if 'sd' in terms:
        t = np.zeros((3, 3, raw.shape[-1]))
        for i, (x, p) in enumerate(nmr._SD, start=int(fc)):
            t[x, p, i] = t[p, x, i] = 1.
        parts['sd'] = contract(t, t)
        if fc:
            parts['fc_sd'] = contract(f, t)+contract(t, f)
    return parts


def _dso(d, ci, pairs, nquad):
    # The spin-traced density is independent of M_S. Include every core pair.
    nelec = populations(d.ne, d.spin)
    if d.xp is np:
        dm = direct_spin1.make_rdm1(ci, d.n, nelec)
    else:
        from .fci_gpu import _rdm12
        dm, _ = _rdm12(ci, ci, d.n, nelec, False)
    dm = d.dcore+d.active @ dm @ d.active.T
    r = d.mol.atom_coords()
    return np.array([_diamagnetic(d.mol, dm, r[i], r[j], nquad) for i, j in pairs])


def spin_spin(ref, ncas=None, nelecas=None, pairs=None, *, mo_coeff=None,
              root=0, spin=None, terms=nmr.TERMS, backend='cpu', solver='auto',
              gap_tol=1.e-7, tol=1.e-9, max_cycle=600, max_memory=None,
              nquad=100, g_factors=None):
    """Mixed nuclear-moment derivative of an isolated CAS multiplet centroid.

    Use a common real orbital set from an SCF or CASCI/CASSCF calculation.
    Only the geometry and orbitals (and, on a CAS object, the space) are used.
    For SCF, omit both space arguments for FCI or supply ncas and nelecas.
    The first (N-nelecas)/2 orbitals are frozen doubly occupied, followed by
    the active orbitals. No response outside the CAS is included.

    root is zero-based in increasing energy across ALL spins at minimum |M_S|.
    spin=2S is checked independently, defaulting to |na-nb| for an active
    population pair, otherwise |mol.spin|. Reject other multiplets within
    gap_tol Eh. This is the arithmetic mean of split energies, without a
    thermal population derivative or intramultiplet Curie term.

    pairs are ordered zero-based atom pairs. terms selects fc, sd, pso and
    dso (all by default). fc and sd together include both FC-SD products.
    g_factors overrides the default nuclear g factor by atom. nquad sets
    the DSO quadrature. J (Hz), K (1e19 T^2/J) index [pair, A, B]. The
    longitudinal and transverse K dictionaries separate the spin pieces.
    K_spin_ms[ms, delta_ms, pair, operator_A, operator_B] holds unaveraged
    matrix elements for Pauli z or unit raising/lowering at the indicated M_S.

    Use 'cpu' or 'gpu' for the CI response. 'dense' uses CI diagonalization,
    'iterative' uses direct CI products, Lanczos and projected MINRES. 'auto'
    chooses dense up to 500 determinants in the largest sector if memory
    permits. max_memory (MB) bounds the estimated working arrays. tol sets
    the explicit response residual test. See docs/M6_CAS_RAMSEY.md.
    """
    d = _space(ref, ncas, nelecas, mo_coeff, spin)
    terms = (terms,) if isinstance(terms, str) else tuple(terms)
    if not terms or not set(terms) <= set(nmr.TERMS):
        raise ValueError(f'terms must be chosen from {nmr.TERMS}')
    _quadrature(nquad)
    if pairs is not None:
        pairs = [(_index(a, 'atom'), _index(b, 'atom')) for a, b in pairs]
    pairs = nmr._pairs(d.mol, pairs)
    if not pairs:
        raise ValueError('at least one pair of nuclei is required')
    atoms = sorted({a for pair in pairs for a in pair})
    g = nmr.atom_gyro_list(d.mol)
    for a, value in (g_factors or {}).items():
        if (_index(a, 'g factor atom') >= d.mol.natm or not isinstance(value, Real)
                or isinstance(value, bool) or not np.isfinite(value)):
            raise ValueError('invalid nuclear g factor or atom')
        g[a] = value
    root = _prepare(d, solver, backend, root, terms, atoms, pairs, tol, max_cycle,
                    gap_tol, max_memory)
    names, ops, orbital = _operators(d, terms, atoms)
    origin = Sector(d, d.ne % 2)
    e, ci, gap = origin.root(root)
    states = multiplet(d.xp, ci, d.n, d.ne, d.spin)
    ms = sorted(states, reverse=True)
    shifts = (-1, 0, 1)
    raw = np.zeros((len(ms), 3, len(pairs), len(names), len(names)))
    pso = np.zeros((len(pairs), 3, 3))
    sectors = {}
    for target in d.sectors:
        sec = origin if target == origin.m else Sector(d, target)
        sec.resolvent(e, states.get(target))
        for idx, m in enumerate(ms):
            delta = (target-m)//2
            if ops and delta in shifts:
                raw[idx, delta+1] = _bilinear(d, sec, pairs, states[m], m, delta, ops, True)
            if orbital and delta == 0:
                # The imaginary unit cancels between the conjugate bra and ket.
                pso += _bilinear(d, sec, pairs, states[m], m, 0, orbital, False)
        sectors[target/2] = dict(size=sec.size, matvecs=sec.calls, residual=sec.residual,
                                 state_residual=sec.state_residual)
        del sec

    parts = {}
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
    gg = np.array([g[a]*g[b] for a, b in pairs])[:, None, None]
    ku = unit/nist.NUC_MAGNETON**2*1.e-19
    ju = unit/nist.PLANCK*gg
    out = dict(pairs=pairs, g_factors=g, root=root, spin=d.spin, ms=np.array(ms)/2,
               ncas=d.n, nelecas=d.ne, ncore=d.core.shape[1], e_tot=e+d.ecore,
               gap=gap, sectors=sectors, backend=backend, memory_mb=d.memory,
               solver='dense' if d.dense else 'iterative',
               residual=max(info['residual'] for info in sectors.values()),
               state_residual=max(info['state_residual'] for info in sectors.values()))
    if names:
        z = raw[:, 1].mean(axis=0)
        # For each source and target, sigma_x and sigma_y differ only by
        # an imaginary phase. Their real mixed derivative vanishes.
        xy = (raw[:, 0]+raw[:, 2]).mean(axis=0)
        long = _spin_parts(z, terms, np.diag([0., 0., 1.]))
        trans = _spin_parts(xy, terms, np.diag([1., 1., 0.]))
        parts.update({t: long[t]+trans[t] for t in long})
        out.update(spin_operators=names, delta_ms=shifts, K_spin_ms=ku*raw,
                   K_longitudinal={t: ku*v for t, v in long.items()},
                   K_transverse={t: ku*v for t, v in trans.items()},
                   spin_isotropy_error=float(np.max(abs(z-xy)))*ku)
    if orbital:
        parts['pso'] = pso/len(ms)
    if 'dso' in terms:
        parts['dso'] = _dso(d, states[d.spin], pairs, nquad)
    parts['total'] = sum(parts.values())
    j = {t: ju*v for t, v in parts.items()}
    k = {t: ku*v for t, v in parts.items()}
    out.update(J=j, K=k,
               J_iso={t: np.trace(v, axis1=1, axis2=2)/3 for t, v in j.items()},
               K_iso={t: np.trace(v, axis1=1, axis2=2)/3 for t, v in k.items()})
    if 'fc' in parts:
        out.update(J_fc=out['J_iso']['fc'], K_fc=out['K_iso']['fc'])
    return out
