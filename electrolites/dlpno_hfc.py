"""Spin densities, hyperfine couplings and field gradients of high-spin
DLPNO-CCSD (roadmap F05).

    from electrolites import dlpno_hfc
    r = dlpno_hfc.kernel(mf, preset='dlpno-hfc2')      # UHF (QRO) or ROHF
    r.hfc['unrelaxed'][0]['A_iso']                       # MHz, see efg_hfc.hfc
    r.dm['relaxed']                                      # alpha/beta AO densities

The densities are responses of the DLPNO energy to a spin-dependent
one-electron field, from the reverse sweep of ``dlpno.open_adjoint``:

* ``unrelaxed``: fixed reference orbitals and pair natural orbitals (PNOs).
  Without truncation this is ``<(1+L) exp(-T) p^+ q exp(T)>`` of CCSD;
* ``relaxed``: the SCF, QRO, frozen-core and localization conditions respond.
  The PNOs keep their coefficients in the projected atomic orbitals;
* ``derivative``: the PNOs respond too. This is the exact derivative of the
  truncated energy, but it converges less smoothly with the thresholds.

See docs/M5_DLPNO_HFC.md for the presets and the validation.
"""
from types import SimpleNamespace

import numpy as np

from electrolites._population import host

__all__ = ['PRESETS', 'preset_options', 'densities', 'spin_populations', 'kernel']

# Thresholds that ORCA 7.0 prints for !DLPNO-HFC1 and !DLPNO-HFC2, in the
# names of dlpno.options. Occupation criterion only. TCutPNOSingles = 0 keeps
# the complete domain for the diagonal pairs, which carry the singles here.
_HFC = dict(T_CUT_PAIRS=1e-4, T_CUT_PRE=1e-6, T_CUT_DO=5e-3, T_CUT_MKN=1e-4, T_CUT_CPAO=1e-4,
            T_CUT_DO_IJ=1e-5, S_CUT=1e-8, T_CUT_PNO_DIAG_SCALE=0., T_CUT_PNO_SD_SCALE=.1,
            T_CUT_PNO_OPEN_CORE_SCALE=1e-3, SEPARATE_CORE=True, T_CUT_TRACE=0., T_CUT_ENERGY=0.,
            T_CUT_TRACE_MP2=0., T_CUT_ENERGY_MP2=0.)
PRESETS = {
    'dlpno-hfc1': dict(_HFC, T_CUT_PNO=1e-7, T_CUT_PNO_MP2=1e-9),
    'dlpno-hfc2': dict(_HFC, T_CUT_PNO=1e-8, T_CUT_PNO_MP2=1e-10),
}
# Tight amplitudes: the density is a derivative of the converged energy.
_CONVERGENCE = dict(E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, MAXITER=150)


def preset_options(preset, **overrides):
    """Thresholds of 'dlpno-hfc1' or 'dlpno-hfc2', with overrides applied last."""
    key = str(preset).lower().replace('_', '-')
    key = key if key.startswith('dlpno-') else 'dlpno-' + key
    if key not in PRESETS:
        raise ValueError(f'unknown preset {preset!r}; one of {list(PRESETS)}')
    return dict(PRESETS[key], **overrides)


def _solver(mf, preset, frozen_core, auxbasis, driver, options):
    options = dict(_CONVERGENCE, **options)
    if preset.lower().replace('_', '-').replace('dlpno-', '') in ('hfc1', 'hfc2'):
        options = dict(pno='tight', **preset_options(preset, **options))
    else:
        options['pno'] = preset
    options.setdefault('triples', None)
    options.update(frozen_core=frozen_core, auxbasis=auxbasis)
    if driver == 'gpu':
        from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T
        return DLPNO_CCSD_T(mf, **options)
    if driver != 'cpu':
        raise ValueError("driver must be 'cpu' or 'gpu'")
    from electrolites.dlpno.reference_cpu import CPUUDLPNO
    if hasattr(mf, 'to_cpu'):
        mf = mf.to_cpu()
    options.setdefault('verbose', 0)
    options.setdefault('integral_backend', 'local')    # same numbers, faster transpose
    # A Boys saddle point (planar CH3) changes the truncation and breaks symmetry
    options.setdefault('ensure_minimum', True)
    return CPUUDLPNO(mf, reference='qro' if np.ndim(mf.mo_occ) == 2 else 'rohf', **options)


def _kinds(density):
    kinds = (density,) if isinstance(density, str) else tuple(density)
    if not kinds or set(kinds)-{'unrelaxed', 'relaxed', 'derivative'}:
        raise ValueError("density must name 'unrelaxed', 'relaxed' or 'derivative'")
    return kinds


def densities(solver, density='unrelaxed', *, level='auto', **options):
    """Alpha/beta AO densities of an open-shell DLPNO energy.

    ``solver`` is a ``DLPNO_CCSD_T`` or ``CPUUDLPNO`` object, evaluated when
    needed. ``level`` and ``options`` are those of its analytic gradient.
    Triples allow only 'derivative'. Returns ``(dm, diagnostics)``,
    two dictionaries with the requested densities as keys.
    """
    if solver.mf.mol.spin <= 0:
        raise ValueError('spin densities need an open-shell state (mol.spin > 0)')
    dm, diagnostics = {}, {}
    for kind in _kinds(density):
        method = solver.nuc_grad_method(level=level, **options)
        _, _, response, energy = method.replay(fixed_pnos=kind != 'derivative')
        dm[kind] = response.density(energy, relaxed=kind != 'unrelaxed')
        diagnostics[kind] = method.diagnostics
        if not np.isfinite(dm[kind]).all():
            raise FloatingPointError('nonfinite DLPNO density')
    return dm, diagnostics


def spin_populations(mol, dm):
    """Mulliken and Loewdin spin populations of the atoms, on the host."""
    d = host(dm)
    if d.shape != (2, mol.nao, mol.nao):
        raise ValueError('expected alpha and beta AO densities')
    s = mol.intor('int1e_ovlp')
    w, u = np.linalg.eigh(s)
    half = (u*np.sqrt(np.maximum(w, 0.))) @ u.T
    spin = d[0]-d[1]
    ao = dict(mulliken=np.einsum('ij,ji->i', spin, s),
              lowdin=np.einsum('ij,jk,ki->i', half, spin, half, optimize=True))
    slices = mol.aoslice_by_atom()[:, 2:]
    return {k: np.array([v[a:b].sum() for a, b in slices]) for k, v in ao.items()}


def kernel(mf, preset='dlpno-hfc2', *, frozen_core=False, density='unrelaxed', atoms=None,
           auxbasis=None, driver='cpu', backend='numpy', g_factors=None, quad_moments=None,
           **options):
    """DLPNO-CCSD spin densities and first-order hyperfine and EFG tensors.

    ``preset`` is 'dlpno-hfc1', 'dlpno-hfc2' or a level of ``dlpno.options``.
    ``options`` override single thresholds. The core is correlated unless
    ``frozen_core=True`` (ORCA freezes it unless !NoFrozenCore is given).
    ``driver`` selects the amplitude solver and ``backend`` ('numpy' or
    'cupy') the transpose solves.

    Returns ``e_tot``, ``e`` (energy components), ``solver``, ``diagnostics``
    and the dictionaries ``dm``, ``hfc``, ``efg`` and ``populations``, each
    with the entries 'scf' and the requested densities.
    """
    from electrolites import efg_hfc
    mol = mf.mol
    if mol.spin <= 0:
        raise ValueError('hyperfine couplings need an open-shell state (mol.spin > 0)')
    density = _kinds(density)
    solver = _solver(mf, preset, frozen_core, auxbasis, driver, options)
    solver.kernel()
    replay = dict(integral_backend='local', ri_backend='gpu') if driver == 'gpu' else {}
    dm, diagnostics = densities(solver, density, backend=backend, **replay)
    dm = dict(scf=host(mf.make_rdm1()), **dm)
    kw = dict(atoms=atoms, verbose=0)
    return SimpleNamespace(
        e_tot=solver.e['tot'], e=dict(solver.e), solver=solver, diagnostics=diagnostics, dm=dm,
        hfc={k: efg_hfc.hfc(mf, dm=d, g_factors=g_factors, **kw) for k, d in dm.items()},
        efg={k: efg_hfc.efg(mf, dm=d, quad_moments=quad_moments, **kw) for k, d in dm.items()},
        populations={k: spin_populations(mol, d) for k, d in dm.items()})
