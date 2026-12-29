"""Equilibrium PCM response at moving nuclei, with and without grid motion."""
from copy import copy
from pathlib import Path

import numpy as np
import pytest
from pyscf import dft, gto, scf, solvent

from benchmarks.efg_hfc_grad import COORDS, DIRECTION, TightDIIS
from electrolites import efg_hfc as eh
from electrolites._efg_hfc_grad import _equilibrium_pcm


def _solvated(h=0., *, method='COSMO', surface='ISWIG', order=11, level=0,
              spin=1, xc='B3LYP5', fitted=False, fixed=None, eps=80.151, atom_grid=None):
    mol = gto.M(atom=list(zip(('N' if spin else 'O', 'H', 'H'), COORDS+h*DIRECTION)),
                unit='Bohr', spin=spin, basis='def2-svp', verbose=0)
    if xc:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = level
        if atom_grid is not None:
            mf.grids.atom_grid = atom_grid
        mf.small_rho_cutoff = 0
        if fixed is not None:
            mf.grids.coords = fixed.coords.copy()
            mf.grids.weights = fixed.weights.copy()
    else:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    if fitted and fitted != 'outer':
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf = solvent.PCM(mf)
    if fitted == 'outer':
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    pcm = mf.with_solvent
    pcm.method = method
    pcm.eps = eps
    pcm.surface_discretization_method = surface
    pcm.lebedev_order = order
    mf.direct_scf = False
    mf.chkfile = None
    mf.DIIS = TightDIIS
    mf.diis_space = 12
    mf.run(conv_tol=1e-13, conv_tol_grad=2e-11, max_cycle=150)
    assert mf.converged
    return mf


def _values(mf):
    # Evaluate contact densities directly at the displaced nuclei.
    ao = mf.mol.eval_gto('GTOval', mf.mol.atom_coords())
    rho = np.einsum('ki,...ij,kj->...k', ao, mf.make_rdm1(), ao)
    result = dict(rho0=rho.reshape(-1, 3).sum(axis=0),
                  V=np.array([r['V'] for r in eh.efg(mf)]))
    if mf.mol.spin:
        result.update(A=np.array([r['A'] for r in eh.hfc(mf)]), rho_spin=rho[0]-rho[1])
    return result


def _displacements(results, **kw):
    central = []
    # The fixed-grid control moves sharp core densities across stationary
    # quadrature points. Reduce the displacement to resolve that variation.
    steps = (.001, .0005) if kw.get('fixed') is not None else (.008, .004)
    for h in steps:
        minus, plus = [_values(_solvated(s*h, **kw)) for s in (-1, 1)]
        central.append({k: (plus[k]-minus[k])/(2*h) for k in plus})
    for k in central[0]:
        g = np.array([r['d'+k] for r in results])
        value = np.einsum('sax...,ax->s...', g, DIRECTION)
        ref = (4*central[1][k]-central[0][k])/3
        tol = 4e-5 if k == 'A' else 2e-7
        np.testing.assert_allclose(value, ref, atol=tol, rtol=0, err_msg=k)
        if k == 'V':
            assert abs(central[1][k]-value).max() < .3*abs(central[0][k]-value).max()
        if kw.get('fixed') is None:
            np.testing.assert_allclose(g.sum(axis=1), 0., atol=tol, rtol=0)


@pytest.mark.parametrize('options', [
    dict(surface='SWIG'),
    dict(surface='SWIG', atom_grid={'N': (61, 302)}),
    dict(surface='ISWIG', level=1, order=17),
    dict(surface='ISWIG', level=3, order=29),
    dict(surface='ISWIG', fitted=True),
    dict(surface='SWIG', fitted='outer'),
    dict(method='C-PCM', spin=0, xc=None),
    dict(method='CPCM', spin=1, xc=None),
    dict(method='COSMO', spin=0, xc='pbe0'),
    dict(method='IEF-PCM', surface='SWIG'),
    dict(method='SS(V)PE', spin=0, xc=None),
])
def test_reoptimized_solvent(options):
    mf = _solvated(**options)
    pcm = mf.with_solvent
    cache = pcm._intermediates
    saved = {k: cache[k].copy() for k in ('q', 'v_grids', 'q_sym', 'dm')}
    assert not pcm.equilibrium_solvation
    rows = eh.gradients(mf, tol=1e-11)
    assert rows[0]['solvent'] == dict(method=pcm.method, eps=80.151, equilibrium=True,
                                      surface=pcm.surface_discretization_method,
                                      lebedev_order=pcm.lebedev_order)
    assert rows[0]['response_residual'] < 1e-8
    assert not pcm.equilibrium_solvation and pcm._intermediates is cache
    for key, val in saved.items():
        np.testing.assert_array_equal(cache[key], val)
    _displacements(rows, **options)


def test_fixed_xc_grid_still_moves_cavity():
    mf = _solvated()
    moving = eh.efg_grad(mf, atoms=[0], tol=1e-11)[0]
    fixed = eh.gradients(mf, grid_response=False, tol=1e-11)
    assert not fixed[0]['grid_response']
    assert abs(moving['dV']-fixed[0]['dV']).max() > 1e-4
    _displacements(fixed, fixed=mf.grids)


def test_iron_and_ligand_quadratures():
    """Isolate point motion and partition weights on the production Fe grid."""
    from electrolites import mossbauer
    from electrolites._td_grid import _blocks

    path = Path(__file__).parents[1]/'benchmarks/molecules/tmc_fecl4.xyz'
    mol = gto.M(atom=str(path), spin=5, charge=-1, basis='def2-svp', verbose=0)
    coords = mol.atom_coords()
    step = np.zeros_like(coords)
    step[:2] = [[-.1, .2, .5], [.4, -.8, .3]]
    center = .6*coords[0] + .4*coords[1] + [.35, .14, -.33]
    wave = np.array([2.1, -1.6, 3.3])

    def grid(h):
        m = mol.set_geom_(coords+h*step, unit='Bohr', inplace=False)
        mf = solvent.PCM(dft.UKS(m, xc='B3LYP5'))
        mf.with_solvent.method = 'COSMO'
        mf.with_solvent.eps = 80.151
        mossbauer.configure_grid(mf)
        mf.grids.build()
        return mf

    def probe(x):
        # Fixed, off-center oscillatory Gaussian. Only the quadrature moves.
        y = x-center
        exp = np.exp(-.2*(y*y).sum(axis=1))
        value = exp*np.cos(y @ wave)
        gradient = -.4*value[:, None]*y - (exp*np.sin(y @ wave))[:, None]*wave
        return value, gradient

    def integral(mf):
        return mf.grids.weights @ probe(mf.grids.coords)[0]

    mf = grid(0.)
    counts = np.zeros(mol.natm, dtype=int)
    total = partition = motion = 0.
    for x, w, a, dw in _blocks(mf, np, 4096, True):
        f, g = probe(x)
        counts[a] += len(x)
        total += w @ f
        partition += np.einsum('axg,ax,g->', dw, step, f)
        motion += w @ (g @ step[a])
    assert counts[0] > counts[1] > 0
    assert abs(total-integral(mf)) < 1.e-10
    assert min(abs(partition), abs(motion)) > 1.e-3
    central = []
    for h in (.008, .004, .002):
        central.append((integral(grid(h))-integral(grid(-h)))/(2*h))
        if len(central) > 1:
            ref = (4*central[-1]-central[-2])/3
            assert abs(partition+motion-ref) < 1.e-10


def test_explicit_and_induced_pcm_operators():
    mf = _solvated()
    bare = mf.undo_solvent()
    work = _equilibrium_pcm(mf, bare, np)
    dm = mf.make_rdm1()
    # Isolate the explicit reaction-field term of the Fock derivative.
    full, gas = [np.asarray(x.Hessian().make_h1(x.mo_coeff, x.mo_occ)) for x in (work, bare)]
    v1 = np.einsum('saxij,ax->sij', full-gas, DIRECTION)

    def reaction(h):
        mol = mf.mol.set_geom_(COORDS+h*DIRECTION, unit='Bohr', inplace=False)
        pcm = copy(mf.with_solvent).reset(mol)
        return pcm.kernel(dm)[1]

    h = 1e-4
    exact = (reaction(h)-reaction(-h))/(2*h)
    np.testing.assert_allclose(v1, np.stack([exact]*2), atol=1.e-8, rtol=0)
    # Only the total variation sources the charge response. Check a batch
    # containing independent perturbations of both spins and a pure spin mode.
    rng = np.random.default_rng(18)
    p = rng.normal(size=(2, 3, *dm.shape[1:]))
    p = p+p.swapaxes(-1, -2)
    p[1, 2] = -p[0, 2]
    induced = work.gen_response(hermi=1)(p) - bare.gen_response(hermi=1)(p)
    op = copy(mf.with_solvent).reset(mf.mol)
    for i in range(3):
        target = (op.kernel(dm+h*p[:, i])[1]-op.kernel(dm-h*p[:, i])[1])/(2*h)
        np.testing.assert_allclose(induced[:, i], np.stack([target]*2), atol=1.e-9, rtol=0)


def test_pcm_reference_guards():
    mf = _solvated(spin=0, xc=None)
    pcm = mf.with_solvent
    for eps in (float('nan'), .99):
        pcm.eps = eps
        with pytest.raises(ValueError, match='dielectric'):
            eh.efg_grad(mf)
    pcm.eps = 80.151
    pcm.lebedev_order = 12
    with pytest.raises(ValueError, match='order'):
        eh.efg_grad(mf)
    pcm.lebedev_order = 11
    pcm.frozen = True
    with pytest.raises(ValueError, match='frozen'):
        eh.efg_grad(mf)
    pcm.frozen = False
    for attr, changed in [('eps', 7.), ('method', 'CPCM'), ('lebedev_order', 17),
                          ('surface_discretization_method', 'SWIG')]:
        saved = getattr(pcm, attr)
        setattr(pcm, attr, changed)
        with pytest.raises(ValueError, match='stale'):
            eh.efg_grad(mf)
        setattr(pcm, attr, saved)
    fresh = scf.RHF(mf.mol).run().PCM()
    with pytest.raises(ValueError, match='converge'):
        eh.efg_grad(fresh)
    fresh.with_solvent.lebedev_order = 11
    fresh.with_solvent.kernel(fresh.make_rdm1())
    with pytest.raises(ValueError, match='converge'):
        eh.efg_grad(fresh)
    pcm.reset(mf.mol.set_geom_(COORDS+.1*DIRECTION, unit='Bohr', inplace=False))
    with pytest.raises(ValueError, match='inconsistent'):
        eh.efg_grad(mf)
    pcm.reset(mf.mol)
    pcm.eps = 7.
    with pytest.raises(ValueError, match='stale'):
        eh.efg_grad(mf)


def test_unit_dielectric_limit():
    mf = _solvated(eps=1.)
    gas = eh.gradients(mf.undo_solvent(), tol=1e-11)
    pcm = eh.gradients(mf, tol=1e-11)
    for a, b in zip(gas, pcm):
        for k, v in a.items():
            if isinstance(v, np.ndarray):
                np.testing.assert_allclose(v, b[k], atol=1e-10, rtol=0, err_msg=k)


def test_one_electron_pcm():
    def build(r, driver):
        mol = gto.M(atom=f'H 0 0 0; He 0 0 {r}', unit='Bohr', charge=2, spin=1,
                    basis='def2-svp', verbose=0)
        mf = solvent.PCM(driver(mol))
        mf.with_solvent.method = 'COSMO'
        mf.with_solvent.lebedev_order = 11
        mf.with_solvent.eps = 80.151
        return mf.run(conv_tol=1e-13, conv_tol_grad=1e-11)

    auto = build(1.4, scf.UHF)
    if auto.istype('HF1e'):
        with pytest.raises(ValueError, match='HF1e'):
            eh.efg_grad(auto)
    real = build(1.4, scf.uhf.UHF)
    assert real.scf_summary['e_solvent'] < -.5
    row = eh.efg_grad(real, atoms=[0])[0]
    estimates = []
    for h in (.008, .004):
        minus, plus = [eh.efg(build(1.4+s*h, scf.uhf.UHF), atoms=[0])[0] for s in (-1, 1)]
        estimates.append((plus['rho0']-minus['rho0'])/(2*h))
    assert abs(row['drho0'][1, 2]-(4*estimates[1]-estimates[0])/3) < 1e-8
