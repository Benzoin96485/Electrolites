"""Spin densities and first-order magnetic and electric properties of DLPNO-CCSD.

For an open-shell ROHF or UHF determinant use kernel(mf, pno='tight').
The unrelaxed density holds the reference orbitals and PNOs fixed. The
derivative density follows the full energy response at fixed discrete
selection. See docs/M5_DLPNO_HFC.md.
"""
from types import SimpleNamespace

import numpy as np

from electrolites import efg_hfc
from electrolites._population import host
from electrolites.dlpno.open_gradient import _validate
from electrolites.dlpno.options import PRESETS
from electrolites.dlpno.setup import count_frozen_core

__all__ = ['densities', 'spin_populations', 'kernel']


def _solver(mf, pno, frozen_core, auxbasis, driver, options):
    if driver not in ('cpu', 'gpu'):
        raise ValueError("driver must be 'cpu' or 'gpu'")
    if not isinstance(pno, str) or pno not in (*PRESETS, 'full'):
        raise ValueError(f'pno must be one of {[*PRESETS, "full"]}')
    if options.get('triples') is not None:
        raise NotImplementedError('This property driver supports DLPNO-CCSD without triples')
    if options.get('fragments') is not None or options.get('hfld_nev'):
        raise NotImplementedError('Fragment-dependent properties are not implemented')
    _validate(mf, options.get('localizer', 'boys'))
    if mf.mol.nelec[0] >= mf.mo_occ.shape[-1]:
        raise ValueError('The alpha space needs at least one virtual orbital')
    ncore = count_frozen_core(mf.mol) if frozen_core else 0
    if mf.mol.nelectron - 2*ncore < 2:
        raise ValueError('The DLPNO model requires at least two active electrons')
    opts = dict(E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, MAXITER=150)
    opts.update(options)
    opts.update(triples=None, frozen_core=frozen_core, auxbasis=auxbasis)
    if pno == 'full':
        # Make zero-occupation directions explicit even with small negative
        # eigenvalues of a rank-deficient pair density. Retain the independent
        # PAO span and the usual overlap linear-dependence threshold.
        full = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_DO=0., T_CUT_MKN=0.,
                    T_CUT_DO_IJ=-1., T_CUT_DO_UV=-1., T_CUT_MKN_PRE=0., T_CUT_DO_PRE=0.,
                    T_CUT_PRE=0., T_CUT_PAIRS=0., T_CUT_PAIRS_MP2=0., F_CUT=0.,
                    T_CUT_CLMO=0., T_CUT_CPAO=0., MIN_PNOS=mf.mol.nao)
        if (any(k in opts and opts[k] != v for k, v in full.items()) or
                any(opts.get(k) for k in ('pao_cut', 'lmo_cut', 'ri_pair_cut')) or
                opts.get('somo_hops') is not None):
            raise ValueError('Conflicting truncation options for full PNO spaces')
        opts.update(full)
        pno = 'tight'
    if driver == 'gpu':
        if opts.get('integral_backend', 'dense') != 'dense':
            raise ValueError("Use driver='cpu' for a local RI energy")
        from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
        return DLPNO_CCSD_T(mf, pno=pno, **opts)
    from electrolites.dlpno.reference_cpu import CPUUDLPNO
    opts.setdefault('integral_backend', 'local')
    opts.setdefault('ensure_minimum', True)
    opts.setdefault('verbose', 0)
    reference = 'qro' if mf.mo_occ.ndim == 2 else 'rohf'
    return CPUUDLPNO(mf, reference=reference, pno=pno, **opts)


def _kinds(density):
    try:
        kinds = (density,) if isinstance(density, str) else tuple(density)
    except TypeError as exc:
        raise ValueError('Expected a density name or sequence of names') from exc
    if (not kinds or any(not isinstance(k, str) or k not in ('unrelaxed', 'derivative')
                         for k in kinds) or len(set(kinds)) != len(kinds)):
        raise ValueError("density must name 'unrelaxed', 'derivative' or both")
    return kinds


def densities(solver, density='unrelaxed', *, level='ccsd', **options):
    """Return dictionaries of spin-resolved AO matrices and diagnostics.

    The solver can be an open-shell DLPNO_CCSD_T wrapper or CPUUDLPNO.
    The Hamiltonian perturbation is real and symmetric in the AO basis.
    The unrelaxed mode holds all orbital spaces fixed. In derivative mode
    the reference, localization and both PNO generations respond. Discrete
    domains and retained ranks stay fixed. For a solver with triples
    the result refers to its underlying CCSD energy only.
    """
    if solver.mf.mol.spin <= 0:
        raise ValueError('Spin densities need an open-shell state')
    if level != 'ccsd':
        raise NotImplementedError('This property driver supports the CCSD level')
    dm, diagnostics = {}, {}
    s = host(solver.mf.get_ovlp())
    for kind in _kinds(density):
        method = solver.nuc_grad_method(level=level, **options)
        fixed = kind == 'unrelaxed'
        _, _, response, energy = method.replay(fixed_pnos=fixed)
        d = response.density(energy, relaxed=not fixed)
        if not np.isfinite(d).all():
            raise FloatingPointError('Nonfinite DLPNO density')
        error = np.einsum('sij,ji->s', d, s) - solver.mf.mol.nelec
        if np.max(abs(error)) > 1e-7:
            raise RuntimeError(f'DLPNO density changes the spin electron counts by {error}')
        method.diagnostics.update(electron_error=error, fixed_pnos=fixed)
        if response.ri is not None:
            method.diagnostics['ri'] = response.ri.statistics()
        dm[kind], diagnostics[kind] = d, method.diagnostics
    return dm, diagnostics


def spin_populations(mol, dm):
    """Mulliken and symmetric Loewdin spin populations per atom."""
    d = host(dm)
    if d.shape != (2, mol.nao, mol.nao) or not np.isrealobj(d) or not np.isfinite(d).all():
        raise ValueError('Expected finite real alpha and beta AO densities')
    s = mol.intor('int1e_ovlp')
    w, u = np.linalg.eigh(s)
    half = (u*np.sqrt(np.maximum(w, 0.))) @ u.T
    spin = d[0]-d[1]
    ao = dict(mulliken=np.einsum('ij,ji->i', spin, s),
              lowdin=np.einsum('ij,jk,ki->i', half, spin, half, optimize=True))
    slices = mol.aoslice_by_atom()[:, 2:]
    return {k: np.array([v[a:b].sum() for a, b in slices]) for k, v in ao.items()}


def kernel(mf, pno='tight', *, frozen_core=False, qro_fock='average', density='unrelaxed', atoms=None,
           auxbasis=None, driver='cpu', backend='numpy', g_factors=None, quad_moments=None,
           **options):
    """Compute DLPNO-CCSD spin densities, hyperfine tensors (MHz) and EFGs (a.u.).

    Use an existing PNO level or 'full' for the canonical-limit control.
    All electrons are correlated by default. For a UHF reference
    qro_fock='spin_blocks' uses the beta Fock in the DOMO block and
    the alpha Fock in the virtual block. The driver selects the CPU
    or GPU energy solver. The backend selects numpy or cupy for supported
    adjoint contractions. Additional options go to the energy driver.
    Results include the solver and energy, diagnostics, dm, hfc, efg and
    populations. The property dictionaries also include 'scf' for the
    input reference after any requested UHF stability search.
    """
    if mf.mol.spin <= 0:
        raise ValueError('Hyperfine couplings need an open-shell state')
    if backend not in ('numpy', 'cupy'):
        raise ValueError("backend must be 'numpy' or 'cupy'")
    density = _kinds(density)
    if atoms is not None:
        atoms = list(atoms)
        if (not atoms or any(not isinstance(i, (int, np.integer)) or
                             isinstance(i, (bool, np.bool_)) or i < 0 or i >= mf.mol.natm
                             for i in atoms) or len(set(atoms)) != len(atoms)):
            raise ValueError('atoms must contain distinct valid atom indices')
    mf = mf.to_cpu() if hasattr(mf, 'to_cpu') else mf
    options['qro_fock'] = qro_fock
    solver = _solver(mf, pno, frozen_core, auxbasis, driver, options)
    solver.kernel()
    replay = dict(integral_backend='local', ri_backend='gpu') if driver == 'gpu' else {}
    dm, diagnostics = densities(solver, density, backend=backend, **replay)
    mf = solver.mf
    dm = dict(scf=host(mf.make_rdm1()), **dm)
    kw = dict(atoms=atoms, verbose=0)
    return SimpleNamespace(
        e_tot=solver.e['tot'], e=dict(solver.e), solver=solver, diagnostics=diagnostics, dm=dm,
        hfc={k: efg_hfc.hfc(mf, dm=d, g_factors=g_factors, **kw) for k, d in dm.items()},
        efg={k: efg_hfc.efg(mf, dm=d, quad_moments=quad_moments, **kw) for k, d in dm.items()},
        populations={k: spin_populations(mf.mol, d) for k, d in dm.items()})
