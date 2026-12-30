"""Stationary CASSCF response, on-top branch and quadrature controls."""
import copy

import numpy as np
import pytest
from pyscf import fci, mcscf
from pyscf.dft import gen_grid, radi
from scipy.linalg import block_diag

from benchmarks import ct_mcpdft_gradient as bench
from benchmarks import ct_mcpdft_gradient_orca as orca
from electrolites import ct_mcpdft
from electrolites._ct_partials import partials
from electrolites.ct_mcpdft_grad import gradient, response


@pytest.mark.parametrize('xc', ['LDA', 'PBE'])
def test_real_and_imaginary_spin(xc):
    # Independent energy and Cauchy contour partials, including R=1.
    r = np.array([.08, .8, 1.-1.e-12, 1., 1.+1.e-12, 1.03, 1.7, 4.])
    n = np.full_like(r, .28)
    s = .03*np.ones_like(n) if xc == 'PBE' else None
    analytic = partials(n, s, r, xc)
    contour = ct_mcpdft.energy_derivatives(n, s, r, xc)
    for parts, reference in zip(analytic, contour):
        for x, y in zip(parts, reference):
            if x is None:
                assert y is None
                continue
            np.testing.assert_allclose(x, y, rtol=2.e-9, atol=5.e-12)
            assert np.ptp(x[2:5]) < 1.e-12
        assert abs(parts[-1][3]) > .001
        assert abs(parts[-1][5]) > .001


def test_small_nonzero_minority_channel():
    n = np.full(4, .4)
    s = np.full(4, .12)
    r = np.array([0., 1.e-24, 8.e-24, 1.e-12])
    x, c = partials(n, s, r, 'PBE')
    assert np.isfinite([*x, *c]).all()
    assert c[3][0] == 0.
    assert abs(c[3][1]) > 1.e4
    assert abs(c[3][1]/c[3][2] - 2.) < 1.e-5
    # At sigma=0 the GGA exchange and correlation gradient coefficients
    # cancel. No division by sigma is needed to take either derivative.
    x, c = partials(n, np.zeros(4), 1.-r, 'PBE')
    assert abs(x[2]).min() > .001 and abs(x[2]+c[2]).max() < 1.e-13


@pytest.mark.parametrize('case, state, models, axes', [
    ('lih', 0, ['lda', 'pbe', 'pbe0'], [(1, 2)]),
    ('sa', 0, ['pbe'], [(1, 2)]),
    ('sa', 1, ['lda', 'pbe', 'sf'], [(1, 2)]),
    ('unequal', 1, ['pbe'], [(1, 2)]),
    ('nh2', 0, ['lda', 'pbe', 'ex', 'sf'], [(0, 1), (1, 2)]),
    ('water', 1, ['pbe0'], [(0, 0), (2, 2)]),
    ('h4', 0, ['pbe'], [(1, 2)]),
    ('ion', 0, ['pbe'], [(1, 2)]),
    ('h2', 0, ['pbe'], [(1, 2)]),
])
def test_reoptimized_geometries(case, state, models, axes):
    opts = [dict(bench.MODELS[name], state=state) for name in models]
    results, g, de, err = bench.geometry(bench.CASES[case], opts, axes=axes)
    assert abs(de).max() < 1.e-9
    assert abs(err[:, :, -1]).max() < 3.e-8
    assert abs(g.sum(axis=1)).max() < 1.e-10
    for r in results:
        assert r.diagnostics['response_residual'] < 1.e-10
        assert r.diagnostics['rotation_residual'] < 1.e-7
        if case in ('lih', 'sa', 'water'):
            assert r.diagnostics['fraction_complex'] > .05
            assert r.diagnostics['ci_z_norm'] > 1.e-3
            assert r.diagnostics['orbital_z_norm'] > 1.e-3
        if case in ('ion', 'h2'):
            assert r.diagnostics['fraction_complex'] < 1.e-10
        if case == 'h4':
            assert r.diagnostics['orbital_z_norm'] == 0.
            assert r.diagnostics['ci_z_norm'] > .01
        assert abs(r.gradient([1, 0]) - r.gradient()[[1, 0]]).max() < 1.e-10
    if case == 'nh2':
        assert abs(g[2]-g[3]).max() > 1.e-4


@pytest.mark.parametrize('case, kind', [('triplet', 'PBE'), ('h2', 'LDA'), ('ion', 'PBE')])
def test_independent_translated_gradient(case, kind):
    pytest.importorskip('pyscf.mcpdft')
    de, dg = bench.real_limit(bench.CASES[case], kind)
    assert abs(de) < 1.e-8 and abs(dg).max() < 1.e-7


def test_grid_derivatives_separately():
    opts = dict(functional='ctPBE', state=1)
    parts, err = bench.quadrature(bench.CASES['sa'], opts)
    assert abs(parts).min() > .01
    assert abs(err[-1]).max() < 1.e-9


def test_independent_ao_h_eri_and_metric():
    opts = dict(functional='ctPBE0', hybrid='exchange', state=0)
    parts, err = bench.integral_controls(bench.CASES['nh2'], opts)
    assert abs(parts).min() > .05
    assert abs(err[:, -1]).max() < 2.e-8


def test_single_vector_excited_root():
    # In a complete CAS the first excited singlet is stationary without
    # any choice of an excited-state orbital optimization strategy.
    case = bench.CASES['h4']

    def excited(settings):
        mc = bench.reference(**settings)
        mc.state_specific_(1)
        mc.kernel(mc.mo_coeff)
        assert mc.converged
        return mc

    mc = excited(case)
    r = response(mc, grids=bench.mesh(mc.mol, 1))
    assert r.diagnostics['cas_root'] == 1 and r.diagnostics['state'] == 0

    def shifted(h):
        positions = mc.mol.atom_coords()
        positions[1, 2] += h
        m = excited(dict(case, atom=list(zip('HHHH', positions))))
        return ct_mcpdft.energy(m, grids=bench.mesh(m.mol, 1))['e_tot']

    assert abs(bench.finite_difference(shifted, .002)[-1]-r.gradient()[1, 2]) < 2.e-8


def test_relaxed_density():
    kw = dict(functional='ctPBE0', hybrid='exchange')
    case = bench.CASES['beh']
    _, err = bench.finite_field(case, kw)
    assert abs(err[-1]) < 1.e-6
    mc = bench.reference(**case)
    r = response(mc, grids=bench.mesh(mc.mol, 1), **kw)
    d = r.make_rdm1(ao_repr=True)
    assert abs(np.trace(d @ mc._scf.get_ovlp())-mc.mol.nelectron) < 1.e-10
    assert abs(d - mc.make_rdm1()).max() > 1.e-3
    shift = np.array([1., .2, -.6])
    assert abs(r.dipole(shift)-r.dipole()+shift).max() < 1.e-10


def test_average_rotations_phase_and_order():
    mc = bench.reference(**bench.CASES['water'])
    grids = bench.mesh(mc.mol, 1, build=True)
    r = response(mc, 'ctPBE', 1, grids, block_size=721)
    rng = np.random.default_rng(9204)
    n, a = mc.ncore, mc.ncas
    rotations = [np.linalg.qr(rng.normal(size=(k, k)))[0] for k in (n, a, mc.mol.nao-n-a)]
    mc.mo_coeff = mc.mo_coeff @ block_diag(*rotations)
    mc.ci = [-fci.addons.transform_ci_for_orbital_rotation(v, a, mc.nelecas, rotations[1])
             for v in mc.ci[::-1]]
    q = response(mc, 'ctPBE', 0, grids)
    assert q.diagnostics['cas_root'] == 1
    assert abs(q.e_tot-r.e_tot) < 1.e-10
    assert abs(q.gradient()-r.gradient()).max() < 2.e-10
    assert abs(q.make_rdm1(True)-r.make_rdm1(True)).max() < 2.e-10


def test_fail_closed():
    mc = bench.reference(**bench.CASES['sa'])
    g = bench.mesh(mc.mol, 1, build=True)
    for kw in [dict(device='auto'), dict(state=-1), dict(state=2), dict(state=True),
               dict(block_size=0), dict(block_size=2.5), dict(max_det=1),
               dict(gap_tol=np.nan), dict(gap_tol=1.), dict(curvature_tol=1.)]:
        with pytest.raises(ValueError):
            response(mc, grids=g, **kw)
    with pytest.raises(NotImplementedError, match='ctLDA'):
        response(mc, 'tPBE')
    for key, val, error in [('max_memory', .01, MemoryError), ('converged', False, ValueError),
                            ('with_df', True, NotImplementedError), ('frozen', 1, NotImplementedError),
                            ('mo_coeff', mc.mo_coeff*1j, ValueError),
                            ('e_tot', mc.e_tot+.001, ValueError)]:
        obj = copy.copy(mc)
        setattr(obj, key, val)
        with pytest.raises(error):
            response(obj)
    with pytest.raises(TypeError, match='CASSCF'):
        response(mcscf.CASCI(mc._scf, 2, 2))
    with pytest.raises(ValueError, match='atmlst'):
        gradient(mc, atmlst=[0, 0])
    with pytest.raises(ValueError, match='Grids'):
        response(mc, grids=bench.mesh(mc.mol.copy(), 1))
    g.weights[300] += 1.e-4
    with pytest.raises(ValueError, match='grid coordinates'):
        response(mc, grids=g)
    a, b = mc.ci
    mc.ci = [(a+b)/np.sqrt(2.), (a-b)/np.sqrt(2.)]
    with pytest.raises(ValueError, match='projector'):
        response(mc)
    oxygen = bench.reference('O 0 0 0', 'sto-3g', 3, 4, spin=2)
    with pytest.raises(ValueError, match='non-isolated'):
        response(oxygen)


@pytest.mark.parametrize('scheme, adjust', [
    (gen_grid.stratmann, radi.becke_atomic_radii_adjust),
    (gen_grid.original_becke, None),
])
def test_nondefault_partition(scheme, adjust):
    case = bench.CASES['lih']
    mc = bench.reference(**case)

    def mesh(m):
        g = bench.mesh(m.mol, 1)
        g.becke_scheme, g.radii_adjust = scheme, adjust
        g.build()
        return g

    def shifted(h):
        m = bench.reference(**dict(case, atom=f'Li 0 0 0; H 0 0 {4.4+h:.10f}'), previous=mc)
        return ct_mcpdft.energy(m, grids=mesh(m))['e_tot']

    analytic = gradient(mc, grids=mesh(mc), atmlst=[1])[0, 2]
    assert abs(bench.finite_difference(shifted, .002)[-1] - analytic) < 2.e-8


def test_high_precision_partials():
    pytest.importorskip('mpmath')
    from benchmarks.ct_mcpdft_partials import compare

    for _, _, errors in compare():
        assert errors.max() < 5.e-12


def test_nh2_internal_and_competing_solutions():
    # The same geometry also has a stationary solution with both H 1s
    # populations close to one half. Keep it as a distinct control.
    case = bench.CASES['nh2']
    mc = bench.reference(**case)
    np.testing.assert_allclose(orca._pair_weights(mc), [.007137, .980550], atol=2.e-5)
    assert abs(mc.e_tot + 54.85232225153) < 1.e-9
    guess = [
        [1., -.2, .1, 0., 0., 0., .2],
        [0.,  .8, -.6, 0., 0., 0., -1.],
        [0.,  0., 0., 0., 1., 0., 0.],
        [0.,  0., 0., -.5, 0., 1.1, 0.],
        [0.,  .2, .8, 0., 0., 0., -.8],
        [0.,  .2, .3, -.5, 0., -.8, .9],
        [0.,  .2, .3, .5, 0., .8, .9],
    ]
    other = bench.reference(**dict(case, initial_mo=guess))
    np.testing.assert_allclose(orca._pair_weights(other), [.492701, .507287], atol=2.e-5)
    grid = bench.mesh(other.mol, 1, build=True)
    a, b = [response(other, grids=grid, **bench.MODELS[x]).gradient() for x in ('ex', 'sf')]
    assert abs(abs(a-b).max() - 2.9659812e-5) < 1.e-9


def test_nh2_active_bond(monkeypatch):
    # Converged solutions can differ by the identity of the active bond.
    center = orca._reference('nh2')
    np.testing.assert_allclose(orca._pair_weights(center), [.98095, .007], atol=2.e-5)
    for k in (-2, -1, 1, 2):
        mc = orca._reference('nh2', k, center)
        ref = orca.load()['nh2']['points'][2+k]
        assert abs(mc.e_tot - ref['final']) < 2.e-9

    # Reflect the initial guess in y, assigning the pair to the other H.
    reflected = np.array(orca._NH2_PAIR)
    reflected[3] *= -1
    reflected[[5, 6]] = reflected[[6, 5]]
    monkeypatch.setattr(orca, '_NH2_PAIR', reflected)
    with pytest.raises(RuntimeError, match='changed bonds'):
        orca._reference('nh2')



def test_orca_root_tables():
    scans = orca.load()
    for name, scan in scans.items():
        point = scan['points'][2]
        assert abs(point['final']-point['cas']) < 1.e-9
        assert abs(point['final']-point['roots'][0]) > .01
        assert np.isfinite(orca.differences(scan['points'], 0)).all()
    rows = list(orca.compare())
    assert len(rows) == 12
    assert max(abs(row[2]) for row in rows) < 2.e-9
    lih = [row for row in rows if not row[0].startswith('n')]
    assert max(abs(row[3]) for row in lih) < 5.e-6
    assert max(abs(row[3]) for row in rows) < 2.5e-5
    assert max(abs(row[-1]) for row in lih if row[0] not in ('lda3', 'pbe3')) < 3.e-7
    assert min(abs(row[-1]) for row in lih if row[0] in ('lda3', 'pbe3')) > 2.e-6
    assert max(abs(row[-1]) for row in rows if row[0].startswith('nh2')) < 5.e-7
    assert max(abs(row[-1]) for row in rows if row[0].startswith('n2')) < 2.5e-6


def test_printed_constants_are_only_a_sensitivity_control():
    mc = orca._reference('lih')
    grids = bench.mesh(mc.mol, 4, build=True)
    base = ct_mcpdft.energy(mc, grids=grids)['e_tot']
    x, c, pw = orca.coefficient_shift(mc, grids, 0)
    target = orca.load()['pbe']['points'][2]['roots'][0]
    assert 4.e-6 < x < 4.5e-6 and 3.e-7 < c < 4.e-7 and -5.e-7 < pw < -4.e-7
    assert abs(base-target) > 4.e-6
    assert abs(base-target+x+c+pw) < 3.e-8
    assert abs(response(mc, grids=grids).e_tot-base) < 1.e-10
