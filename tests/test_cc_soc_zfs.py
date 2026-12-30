"""CCSD zero-field splitting against multiplet perturbation theory and fields."""
from functools import lru_cache

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks._cc_soc_multiplet import CM, Multiplet, explicit_integrals, field_hessians
from benchmarks.cc_soc_zfs import reference
from electrolites import cc_magnetic, cc_soc_zfs

COMPLETE = ('h3', 'h3p', 'heh', 'holes')


@lru_cache(None)
def state(name, orbitals='relaxed', device='cpu'):
    return cc_magnetic.solve(reference(name), orbitals=orbitals, device=device, tol=1.e-10)


@pytest.fixture(scope='module', autouse=True)
def release_states():
    yield
    state.cache_clear()


def full_matrix(result):
    return result.effective_cm+result.soc_centroid_cm*np.eye(len(result.effective_cm))


@pytest.mark.parametrize('name', COMPLETE)
@pytest.mark.parametrize('op', ('1e', 'exact'))
def test_entire_triplet(name, op):
    st = state(name)
    f = Multiplet(st.mf)
    dm = None if op == '1e' else st.mf.make_rdm1().sum(0)
    z = explicit_integrals(st.mf.mol, dm)
    q = cc_soc_zfs.zfs(st, soc=op)
    ref = f.effective(z)
    assert q.model == 'complete' and q.spin == 1.
    assert abs(st.e_tot-f.energy) < 1.e-10 and f.gap > .01
    assert q.diagnostics['partner_defect'] < 1.e-8
    np.testing.assert_allclose(full_matrix(q), ref, rtol=0., atol=1.e-11)
    np.testing.assert_allclose(q.levels_cm+q.soc_centroid_cm, np.linalg.eigvalsh(ref),
                               rtol=0., atol=1.e-11)
    filtered, _ = f.spin_resolved(z)
    np.testing.assert_allclose(q.tensor_cm, filtered, rtol=0., atol=1.e-11)
    if op == '1e':
        a, p = f.fields(z, 25.)
        b, t = f.fields(z, 12.5)
        assert min(p, t) > .9999
        np.testing.assert_allclose((4*b-a)/3, ref, rtol=0., atol=2.e-11)


def test_arbitrary_antisymmetric_operator_and_spin_resolution():
    st = state('h3p', 'unrelaxed')
    n = st.mf.mol.nao
    a = 1.e-4*np.random.default_rng(1391).normal(size=(3, n, n))
    z = a-a.transpose(0, 2, 1)
    q = cc_soc_zfs.zfs(st, soc=z)
    f = Multiplet(st.mf)
    ref = f.effective(z)
    assert np.max(abs(ref.imag)) > .01 and q.operator == 'supplied'
    np.testing.assert_allclose(full_matrix(q), ref, rtol=0., atol=3.e-8)
    filtered, raw = f.spin_resolved(z)
    np.testing.assert_allclose(q.tensor_cm, filtered, rtol=0., atol=3.e-8)
    assert np.max(abs(raw-filtered)) > .01
    relaxed = cc_soc_zfs.zfs(state('h3p'), soc=-2.*z)
    np.testing.assert_allclose(full_matrix(relaxed), 4*ref, rtol=0., atol=1.e-7)


@pytest.mark.parametrize('orbitals', ('relaxed', 'unrelaxed'))
def test_stationary_constrained_cc_against_fields(orbitals):
    st = state('h4', orbitals)
    q = cc_soc_zfs.zfs(st, model='constrained')
    assert q.diagnostics['cc_constrained_min'] > .02
    assert q.diagnostics['cc_min_singular'] < .0002
    z = explicit_integrals(st.mf.mol)
    target = np.stack([q.chi_parallel, q.chi_transverse])
    a, b = [field_hessians(st.mf, z, h, orbitals == 'relaxed') for h in (50., 25.)]
    for _, info in (a, b):
        assert info['hf'] < 1.e-11 and info['cc'] < 1.e-13
        assert info['overlap'] > .999 and info['jump'] < .01
    np.testing.assert_allclose(CM*(4*b[0]-a[0])/3, CM*target, atol=2.e-11, rtol=0.)
    # Longitudinal CCSD is exact here. The transverse sector contains triples.
    f = Multiplet(st.mf)
    assert abs(st.e_tot-f.energy) < 1.e-10
    assert np.max(abs(full_matrix(q)-f.effective(z))) > 5.e-7


def test_rotation_translation_trace_and_additivity():
    st = state('ch2')
    q = cc_soc_zfs.zfs(st, model='constrained')
    rot = np.linalg.qr(np.random.default_rng(321).normal(size=(3, 3)))[0]
    coords = st.mf.mol.atom_coords() @ rot+np.array([.2, -.3, .41])
    moved = cc_magnetic.solve(reference('ch2', coords=coords), tol=1.e-10)
    r = cc_soc_zfs.zfs(moved, model='constrained')
    np.testing.assert_allclose(rot.T @ q.tensor_cm @ rot, r.tensor_cm, rtol=0., atol=2.e-8)
    assert abs(np.trace(q.tensor_cm)) < 1.e-14 and np.linalg.det(q.axes) > .999999
    assert np.max(abs(q.tensor_cm-np.diag(np.diag(q.tensor_cm)))) > .001
    total = cc_soc_zfs.zfs(st, model='constrained', spin_spin=True)
    direct = cc_magnetic.zfs_spin_spin(st)
    np.testing.assert_allclose(total.tensor_cm, q.tensor_cm+direct.tensor_cm,
                               rtol=0., atol=1.e-10)
    np.testing.assert_allclose(total.contributions['spin_spin'], direct.contributions['spin_spin'])
    assert abs(total.soc_centroid_cm-q.soc_centroid_cm) < 1.e-11


def test_quartet_axial_symmetry_and_kramers_pairs():
    st = state('ch')
    q = cc_soc_zfs.zfs(st, model='constrained')
    assert q.spin == 1.5 and abs(q.E_cm) < 1.e-9
    axis = st.mf.mol.atom_coords()[1]-st.mf.mol.atom_coords()[0]
    assert abs(q.axes[:, 2] @ axis)/np.linalg.norm(axis) > .999999
    np.testing.assert_allclose(q.levels_cm, abs(q.D_cm)*np.array([-1., -1., 1., 1.]),
                               rtol=0., atol=1.e-9)
    # Check the small but genuine truncation error vs the selected quartet.
    f = Multiplet(st.mf)
    ref = f.effective(explicit_integrals(st.mf.mol))
    assert .003 < np.max(abs(ref-full_matrix(q))) < .01


def test_fixed_correlated_somf():
    st = state('h3p')
    q = cc_soc_zfs.zfs(st, soc='exact', mean_field='correlated')
    z = explicit_integrals(st.mf.mol, st.dm.sum(0))
    np.testing.assert_allclose(full_matrix(q), Multiplet(st.mf).effective(z),
                               rtol=0., atol=1.e-11)
    assert q.operator == 'somf_correlated'
    assert abs(q.D_cm-cc_soc_zfs.zfs(st, soc='exact').D_cm) > 1.e-10
    zero = cc_soc_zfs.zfs(st, soc=np.zeros_like(z))
    np.testing.assert_array_equal(zero.tensor_cm, np.zeros((3, 3)))


def test_empty_same_spin_sector_with_nonzero_transverse_soc():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.5', unit='bohr', spin=2, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-13)
    z = 1.e-4*np.arange(1., 4.)[:, None, None]*np.array([[0., 1.], [-1., 0.]])
    q = cc_soc_zfs.zfs(cc_magnetic.solve(mf), soc=z)
    np.testing.assert_array_equal(q.chi_parallel, np.zeros((3, 3)))
    assert abs(q.D_cm) > .001
    np.testing.assert_allclose(full_matrix(q), Multiplet(mf).effective(z), atol=1.e-11, rtol=0.)


def test_guards_and_additional_degeneracy():
    q = cc_soc_zfs.zfs
    st = state('holes')
    z = np.zeros((3, 3, 3))
    with pytest.raises(TypeError, match='CCSD state'):
        q(st.mf)
    for bad in (None, 'spin-resolved', 1, np.ones_like(z), z[:2], z.astype(complex), z+np.nan):
        with pytest.raises(ValueError):
            q(st, soc=bad)
    for opts in (dict(model='wrong'), dict(model='constrained'), dict(pole_tol=-1.),
                 dict(check_tol=True), dict(spin_spin=1), dict(mean_field='correlated')):
        with pytest.raises(ValueError):
            q(st, **opts)
    with pytest.raises(ValueError, match='truncated'):
        q(state('h4'))
    with pytest.raises(MemoryError):
        q(st, max_memory=.001)
    with pytest.raises(ValueError, match='isolated'):
        q(st, pole_tol=1.)
    frozen = cc_magnetic.solve(state('nh').mf, frozen=1)
    with pytest.raises(NotImplementedError, match='frozen'):
        q(frozen, model='constrained')
    # Atomic oxygen has orbital degeneracy beyond the spin partners.
    mol = gto.M(atom='O 0 0 0', basis='sto-3g', spin=2, verbose=0)
    oxygen = cc_magnetic.solve(scf.UHF(mol).run(conv_tol=1.e-13))
    with pytest.raises(ValueError, match='isolated|degeneracy'):
        q(oxygen)


def _gpu():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')


@pytest.mark.parametrize('name', ('h3p', 'holes', 'h4', 'ch', 'ch2'))
def test_gpu_response(name):
    _gpu()
    model = 'complete' if name in COMPLETE else 'constrained'
    kwargs = dict(model=model, soc='exact' if name in ('holes', 'ch2') else '1e',
                  spin_spin=name == 'ch2')
    cpu = cc_soc_zfs.zfs(state(name), **kwargs)
    gpu = cc_soc_zfs.zfs(state(name, device='gpu'), **kwargs)
    assert gpu.backend == 'gpu' and gpu.residual < 1.e-7
    np.testing.assert_allclose(full_matrix(gpu), full_matrix(cpu), rtol=0., atol=2.e-8)
    for k, v in cpu.contributions.items():
        np.testing.assert_allclose(gpu.contributions[k], v, rtol=0., atol=2.e-8)


def test_fresh_gpu_scf_input():
    _gpu()
    pytest.importorskip('gpu4pyscf')
    st = state('nh')
    mf = scf.UHF(st.mf.mol).to_gpu().run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    assert mf.converged
    sg = cc_magnetic.solve(mf, device='gpu', tol=1.e-10)
    assert abs(sg.e_tot-st.e_tot) < 1.e-9
    kwargs = dict(model='constrained', soc='exact', mean_field='correlated')
    q = cc_soc_zfs.zfs(st, **kwargs)
    r = cc_soc_zfs.zfs(sg, **kwargs)
    np.testing.assert_allclose(full_matrix(r), full_matrix(q), atol=1.e-7, rtol=0.)
