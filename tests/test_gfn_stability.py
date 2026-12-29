"""Real, fixed-spin thermal curvature and variational SCF tests."""
from importlib.util import find_spec
import json

import numpy as np
import pytest
from scipy.optimize import brentq

from benchmarks import gfn_stability as bench
from benchmarks.gfn_alpb import molecule
from electrolites import gfn_data

DATA = json.loads(bench.ARCHIVE.read_text())


@pytest.fixture
def gfn():
    for pkg in ('torch', 'dxtb', 'tad_mctc', 'tad_dftd4', 'dftd3'):
        if find_spec(pkg) is None:
            pytest.skip('install electrolites[gfn]')
    from electrolites.gfn import GFN
    return GFN


def optional():
    if not gfn_data.archive_path().is_file():
        pytest.skip('use python -m electrolites.gfn_data --download')


def test_thermal_archive():
    assert set(DATA) == dict(bench.cases()).keys()
    assert len(DATA) == 272
    assert sum(v['converged'] for v in DATA.values()) == 245
    for name, r in DATA.items():
        if not r['converged']:
            assert 'energy' not in r and r['cycles'] in (599, 600)
            continue
        assert np.isfinite(r['energy'])
        assert len(r['occ']) == len(r['eps'])
        if name.startswith('kdiis_h'):
            assert abs(r['energy']-DATA['cuh2_300_0_kdiis_auto']['energy']) < 1.e-7
    a, b = [DATA[f'cuh2_300_0_{mode}_auto'] for mode in ('normal', 'kdiis')]
    assert abs((a['energy']-b['energy'])-4.67302e-4) < 1.e-9
    assert b['energy'] == DATA['cuh2_m0_deg45']['energy']
    for i, step in enumerate(bench.cu.STEPS):
        e1, e2 = [DATA[f'kdiis_h{6+2*i+j}']['energy'] for j in (0, 1)]
        diff = (e1-e2)*bench.gf.BOHR/(2*step)
        assert abs(diff-b['gradient'][1][2]) < (3.e-6 if step < 5.e-7 else 3.e-7)
    assert DATA['o_432_long75']['energy'] < DATA['o_432_long0']['energy']
    assert DATA['o_433_long75']['energy'] > DATA['o_433_long0']['energy']


def test_independent_oxygen_shell(gfn):
    k = bench.kappa()
    ts = bench.critical_temperatures(k)
    assert abs(k-.00603477986003) < 1.e-13
    assert ts == pytest.approx(dict(oh=476.408186, oxygen_equal=423.473943,
                                    oxygen_crossing=432.914334, oxygen_split=434.064159),
                               abs=2.e-6, rel=0)
    for n, x1, x2, ref, equal in [
            (2, .51, .999, 'oh_300_1_normal_auto', 'oh_300_0_normal_auto'),
            (3, .001, .32, 'o_300_1_normal_auto', 'o_300_0_normal_auto'),
            (3, .51, .999, 'o_m0_deg45', 'o_300_0_normal_auto')]:
        x = brentq(lambda x: bench.temperature(x, n, k)-300, x1, x2)
        f = [x]+[(1-x)/(n-1)]*(n-1)
        delta = bench.difference(x, n, 300, k)
        assert abs(DATA[ref]['energy']-DATA[equal]['energy']-delta) < 3.e-9
        occ = DATA[ref]['occ'][1:4] if n == 3 else DATA[ref]['occ'][2:4]
        np.testing.assert_allclose(np.sort(occ), 1+np.sort(f), atol=6.e-5)
    for t in bench.NEAR_O:
        block = DATA[f'o_{t}_long75']
        if t < ts['oxygen_split']:
            x = brentq(lambda x: bench.temperature(x, 3, k)-t, .472, .95)
            assert abs(block['occ'][1]-(1+x)) < 6.e-5
            delta = bench.difference(x, 3, t, k)
            assert abs(block['energy']-DATA[f'o_{t}_long0']['energy']-delta) < 3.e-9
        else:
            assert block['energy'] == DATA[f'o_{t}_long0']['energy']


def test_two_equal_high_occupations_are_unstable(gfn):
    # Reconstruct the 300 K XTBMixer branch without using ORCA orbitals.
    # A transfer between the two high p levels has a negative curvature.
    k = bench.kappa()
    x = brentq(lambda r: bench.temperature(r, 3, k)-300, .001, .32)
    y = (1-x)/2
    m = molecule('startup', 'o')
    equal = gfn(m, 2, resolve_degeneracy=False).run()
    c = equal.mo_coeff
    dm = (c*np.array([2., 1+y, 1+y, 1+x]))@c.T
    a = gfn(m, 2, resolve_degeneracy=False).run(dm)
    assert abs(a.e_tot-DATA['o_300_1_normal_auto']['energy']) < 4.e-9
    st = a.stability(3)
    assert not st.stable
    np.testing.assert_allclose(st.eigenvalues[:2], 1-k*y*(1-y)/(300*bench._KB), atol=1.e-9)
    assert abs(a.minimum().mf.e_tot-DATA['o_m0_deg45']['energy']) < 4.e-9


@pytest.mark.parametrize('name,spin,solvent', [
    ('o', False, None), ('oh', True, None), ('cuh2', False, None),
    ('water', True, 'water'), ('water', False, None)])
def test_curvature(gfn, name, spin, solvent):
    if spin or solvent:
        optional()
    m = molecule('solv' if name == 'water' else 'startup', name)
    a = gfn(m, 2, solvent=solvent, spin_polarized=spin, resolve_degeneracy=False,
            conv_tol=3.e-12).run()
    st = a.stability(3, method='dense')
    assert st.stable == (name == 'water')
    assert len(st.eigenvalues) == 3 and max(st.residuals) < 1.e-10
    np.testing.assert_allclose(np.einsum('xsij,ij->xs', st.directions, a.get_ovlp()),
                               0., atol=2.e-12)
    other = a.stability(3, method='iterative')
    np.testing.assert_allclose(other.eigenvalues, st.eigenvalues, atol=2.e-9)
    # Independent central differences of the free energy on the curved
    # trace-preserving path, including occupation and orbital relaxation.
    h = 3.e-4
    for j in range(3):
        v = [st.trial(step*h, root=j) for step in (-2, -1, 1, 2)]
        for trial in v:
            np.testing.assert_allclose(trial.occupations.sum(-1), a.nelec, atol=2.e-12, rtol=0)
        d2 = np.array([x.energy-a.e_tot for x in v])@[-1, 16, 16, -1]/(12*h*h)
        assert abs(d2-st.eigenvalues[j]) < 1.2e-6
        grad = (v[0].density-8*v[1].density+8*v[2].density-v[3].density)/(12*h)
        tangent = st.directions[j] if spin else st.directions[j].sum(0)
        np.testing.assert_allclose(grad, tangent, atol=3.e-6, rtol=2.e-7)


@pytest.mark.parametrize('i,spin,name', [(1, False, 'water'), (1, True, 'oh'),
                                          (2, False, 'cuh2'), (2, True, 'oh')])
def test_auxiliary_gradient(gfn, i, spin, name):
    from electrolites.gfn_stability import _Functional
    optional()
    m = molecule('solv' if name == 'water' else 'startup', name)
    a = gfn(m, i, spin_polarized=spin, temperature=3800, solvent='dmso')
    fn = _Functional(a, None)
    x = fn.start.ravel()
    rng = np.random.default_rng(592)
    x = x+.003*rng.standard_normal(x.shape)
    v = rng.standard_normal(x.shape)
    v /= np.linalg.norm(v)
    e, g = fn(x)
    assert np.isfinite(e)
    h = 1.e-5
    values = [fn(x+s*h*v)[0] for s in [-2, -1, 1, 2]]
    assert abs(np.dot(values, [1, -8, 8, -1])/(12*h)-g@v) < 3.e-9


@pytest.mark.parametrize('name,key', [('oh', 'oh_300_1_normal_auto'), ('o', 'o_m0_deg45'),
                                      ('cuh2', 'cuh2_300_0_kdiis_auto')])
def test_follow_negative_modes(gfn, name, key):
    a = gfn(molecule('startup', name), 2, resolve_degeneracy=False).run()
    original = a.e_tot
    assert not a.stability().stable
    with pytest.raises(RuntimeError, match='max_follow'):
        a.minimum(max_follow=0)
    result = a.minimum()
    b = result.mf
    assert a.e_tot == original and b is not a and b.converged
    assert result.stability.stable and b.e_tot < original-2.e-4
    assert np.all(np.diff(result.energies) < 0.)
    assert {np.sign(s.step) for s in result.searches} == {-1, 1}
    assert abs(b.e_tot-DATA[key]['energy']) < 4.e-9
    np.testing.assert_allclose(b.gradient(), DATA[key]['gradient'], atol=4.e-9)
    np.testing.assert_allclose(b.mo_occ, DATA[key]['occ'], atol=6.e-5)


@pytest.mark.parametrize('temp', [300, 425, 475, 500])
def test_direct_cuh2(gfn, temp):
    mol = molecule('startup', 'cuh2')
    mf = gfn(mol, 2, temperature=temp)
    result = mf.minimum()
    assert not mf.converged and result.mf.converged
    assert result.searches[0].source == 'initial'
    assert result.stability.eigenvalues[0] > .01
    if temp == 475:
        assert abs(result.mf.e_tot+4.926111135785) < 2.e-9
    else:
        key = f'cuh2_{temp}_0_kdiis_auto' if temp < 500 else 'cuh2_500_1_normal_auto'
        assert abs(result.mf.e_tot-DATA[key]['energy']) < 4.e-9
    if temp == 300:
        # Remain on the same branch in displaced SCFs.
        start = result.mf.make_rdm1()
        pos = mol.atom_coords()
        step = 5.e-5
        def e(sign):
            x = pos.copy()
            x[1, 2] += sign*step
            other = mol.set_geom_(x, unit='Bohr', symmetry=False, inplace=False)
            return gfn(other, 2).run(start).e_tot
        assert abs((e(1)-e(-1))/(2*step)-result.mf.gradient()[1, 2]) < 5.e-9


@pytest.mark.parametrize('temp', [420, 424, 430, 432, 433, 435])
def test_distinct_oxygen_stability_limits(gfn, temp):
    m = molecule('startup', 'o')
    equal = gfn(m, 2, temperature=temp, resolve_degeneracy=False).run()
    local = equal.stability(6)
    assert local.stable == (temp >= 424)
    expected = 1-423.47394314735/temp
    np.testing.assert_allclose(local.eigenvalues[:5], expected, atol=1.e-9)
    selected = gfn(m, 2, temperature=temp).run()
    assert (selected.initial_energy is not None) == (temp <= 432)
    assert selected.stability().stable
    assert abs(selected.e_tot-min(DATA[f'o_{temp}_long{angle}']['energy']
                                  for angle in (0, 75))) < 5.e-9
    if temp == 430:
        # Positive local curvatures coexist with a lower finite transfer.
        assert equal.e_tot-selected.e_tot > 1.3e-6
        result = gfn(m, 2, temperature=temp).minimum()
        assert abs(result.mf.e_tot-selected.e_tot) < 1.e-11


@pytest.mark.parametrize('temp', [300, 475, 476, 477, 500])
def test_oh_stability_limit(gfn, temp):
    m = molecule('startup', 'oh')
    a = gfn(m, 2, temperature=temp, resolve_degeneracy=False).run()
    s = a.stability(2)
    np.testing.assert_allclose(s.eigenvalues, 1-476.40818604/temp, atol=2.e-9)
    assert s.stable == (temp >= 477)


def test_guards(gfn):
    a = gfn(molecule('solv', 'water'), 2)
    with pytest.raises(RuntimeError, match='converged'):
        a.stability()
    a.run()
    for opts in (dict(nroots=0), dict(tol=-1), dict(threshold=np.nan),
                 dict(cutoff=True), dict(max_cycle=0), dict(method='unknown')):
        with pytest.raises(ValueError):
            a.stability(**opts)
    st = a.stability()
    for step in (np.nan, np.inf, True):
        with pytest.raises(ValueError):
            st.trial(step)
    with pytest.raises(ValueError, match='root'):
        st.trial(.01, 1)
    a.run()
    with pytest.raises(RuntimeError, match='stale'):
        st.trial(.01)
    a.temperature += 100
    with pytest.raises(RuntimeError, match='model changed'):
        a.minimum()


def test_empty_response(gfn):
    a = gfn(molecule('startup', 'na1'), 2).run()
    s = a.stability()
    assert s.dimension == 0 and s.eigenvalues.size == 0 and s.stable
    with pytest.raises(ValueError, match='no active'):
        s.trial(.001)


def test_cuda(gfn):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    optional()
    a = molecule('startup', 'oh')
    cpu, gpu = [gfn(a, 2, spin_polarized=True, device=d,
                    solvent='water', resolve_degeneracy=False).run() for d in ('cpu', 'cuda')]
    np.testing.assert_allclose(cpu.stability(3).eigenvalues,
                               gpu.stability(3).eigenvalues, atol=1.e-8)
    c = cpu.minimum()
    g = gpu.minimum()
    assert g.mf._spin_dm.is_cuda and g.stability.stable
    assert abs(c.mf.e_tot-g.mf.e_tot) < 1.e-10
    np.testing.assert_allclose(c.mf.gradient(), g.mf.gradient(), atol=1.e-8)
