"""Single-CSF second-order energies against independent determinant and molecular limits."""
from itertools import product

import numpy as np
import pytest
from pyscf import fci, gto, mcscf, mrpt, scf

from electrolites import csf_rohf as cr
from electrolites import csf_ropt2 as pt
from electrolites import mrpt2_ref as dense


CLASSES = ('Vi', 'Vij', 'Va', 'Via', 'Vija', 'Vab', 'Viab', 'Vijab')


@pytest.fixture(scope='module')
def oh():
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31g', spin=1, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-12)
    return mf, cr.scf(mf, '+', conv_tol_grad=1.e-8)


def test_one_open_orbital(oh):
    # Each class at fixed inactive indices has just one Dyall energy,
    # including Via. Strong and full contraction then agree.
    mf, r = oh
    mc = mcscf.CASCI(mf, 1, 1)
    mc.kernel(r['mo_coeff'])
    corr = mrpt.NEVPT(mc).kernel()
    res = pt.kernel(mf, r)
    assert res['e_cisd'] == 0
    assert res['e_corr'] == pytest.approx(corr, abs=1.e-11)
    assert res['e_tot'] == pytest.approx(r['e_tot']+corr, abs=1.e-11)
    assert res['dimensions']['Vij'] == res['dimensions']['Vab'] == 0
    assert res['min_gap'] > 0.


def test_one_electron():
    mf = scf.ROHF(gto.M(atom='H 0 0 0', spin=1, basis='6-31g', verbose=0)).run()
    r = cr.scf(mf, '+')
    for aux in (None, 'def2-svp-ri'):
        result = pt.kernel(mf, r, auxbasis=aux)
        assert abs(result['e_corr']) < 1.e-18


def small_reference(pattern, num_atoms):
    # Deliberately nonstationary orbitals keep single-excitation terms visible.
    n = len(pattern)
    atom = [('H', (.09*i, .85*i, .21*(i % 2))) for i in range(num_atoms)]
    mf = scf.ROHF(gto.M(atom=atom, spin=n, basis='sto3g', verbose=0))
    c = mf.eig(mf.get_hcore(), mf.get_ovlp())[1]
    c = c @ np.linalg.qr(np.random.default_rng(7).normal(size=c.shape))[0]
    ci = cr.ci_vector(pattern)
    nelec = pattern.count('+'), pattern.count('-')
    nd = (mf.mol.nelectron-n)//2
    ref = dense.Reference(mf.mol, c, ci, nd, n, nelec)
    return mf, dict(mo_coeff=c, csf=pattern, e_tot=ref.energy_ref())


@pytest.mark.parametrize('pattern,atoms,nfrozen,cisd', [
    ('+', 5, 1, False), ('++', 6, 0, False), ('+-', 6, 0, False),
    ('++-', 5, 0, True), ('+-+', 5, 0, False), ('++--', 6, 0, True),
    ('+-+-', 6, 1, False), ('+-+', 3, 0, False)])
def test_full_determinant_space(pattern, atoms, nfrozen, cisd):
    mf, r = small_reference(pattern, atoms)
    result = pt.kernel(mf, r, cisd_thresh=0., nfrozen=nfrozen, cisd_density=cisd,
                       stationarity_tol=100., batch_size=3)
    # Build H |0>, all E E |0> and the Dyall matrix in the determinant
    # space of the whole molecule, including all virtuals and correlated
    # core orbitals. Orthogonalize and solve once per complete class.
    n = len(pattern)
    nc = (mf.mol.nelectron-n)//2-nfrozen
    ne = pattern.count('+'), pattern.count('-')
    ci = result['cisd_ci'] if cisd else cr.ci_vector(pattern)
    ref = dense.Reference(mf.mol, result['mo_coeff'], ci, nc, n, ne,
                          nfrozen=nfrozen, fock_dm1=np.eye(n))
    classes = [k for k, v in ref.vectors().items() if len(v)]
    s, b, v = ref.build('dyall', classes=classes)
    _, energies = dense.solve(s, b, v, classes=classes, coupled=False, scaled=False)
    for k, name in zip(dense.CLASSES, CLASSES):
        assert result['e_class'][name] == pytest.approx(energies.get(k, 0.), abs=2.e-10)
        if k in s:
            assert result['dimensions'][name] == np.linalg.matrix_rank(s[k], tol=1.e-10)
    spin = .5*(ne[0]-ne[1])
    assert fci.spin_op.spin_square0(result['cisd_ci'], n, ne)[0] == pytest.approx(
        spin*(spin+1), abs=1.e-11)


def test_active_only_fci():
    # Three open orbitals span eight doublet CSFs. Compare with the
    # full M_S = 1/2 eigensystem, which also contains a quartet.
    for pattern in ('++-', '+-+'):
        mf, r = small_reference(pattern, 3)
        result = pt.kernel(mf, r, cisd_thresh=0., stationarity_tol=100.)
        assert result['e_ext'] == 0.
        assert result['cisd_dimension'] == 8
        assert np.isinf(result['min_gap'])
        mc = mcscf.CASCI(mf, 3, (2, 1))
        mc.fcisolver.nroots = 9
        energy, _, roots = mc.kernel(r['mo_coeff'])[:3]
        weights = [abs(np.vdot(cr.ci_vector(pattern), root))**2 for root in roots]
        assert result['e_tot'] == pytest.approx(energy[np.argmax(weights)], abs=1.e-11)
        assert result['cisd_weight'] == pytest.approx(max(weights), abs=1.e-10)


def test_internal_degeneracy():
    z = np.zeros((3, 3))
    active = pt._Active(z, np.zeros((3,)*4), '++-')
    e, w, root, ci, failed = active.internal(1.e-10, .9, 'error')
    assert not failed and root == 0 and np.count_nonzero(w) == 1
    assert w[0] == pytest.approx(1.)
    assert np.all(e == 0)
    np.testing.assert_allclose(ci, active.ci, atol=1.e-13)


def test_inactive_rotation_and_frozen_core(oh):
    mf, r = oh
    c = r['mo_coeff'].copy()
    rng = np.random.default_rng(22)
    nd = mf.mol.nelectron//2
    for block in (c[:, :nd], c[:, nd+1:]):
        block[:] = block @ np.linalg.qr(rng.normal(size=(block.shape[1],)*2))[0]
    for frozen, aux in product((0, 1), (None, 'def2-svp-ri')):
        ref = pt.kernel(mf, r, nfrozen=frozen, auxbasis=aux)
        rotated = pt.kernel(mf, dict(r, mo_coeff=c), nfrozen=frozen, auxbasis=aux, batch_size=1)
        assert rotated['e_class'] == pytest.approx(ref['e_class'], abs=1.e-11)
        assert rotated['e_tot'] == pytest.approx(ref['e_tot'], abs=1.e-11)


def test_validation(oh, monkeypatch):
    mf, r = oh
    for name, value in [('nfrozen', -1), ('nfrozen', True), ('nfrozen', 5),
                        ('batch_size', 0), ('metric_thresh', 0.), ('cisd_thresh', 1.1),
                        ('cisd_density', 1), ('cisd_fallback', 'other'), ('gap_tol', np.nan),
                        ('stationarity_tol', -1.)]:
        with pytest.raises(ValueError):
            pt.kernel(mf, r, **{name: value})
    with pytest.raises(ValueError, match='weight'):
        a, b = small_reference('++-', 3)
        pt.kernel(a, b, cisd_thresh=.999, stationarity_tol=100.)
    with pytest.raises(ValueError, match='nonstationary'):
        pt.kernel(a, b)
    with pytest.raises(ValueError, match='singular'):
        pt.kernel(mf, r, gap_tol=100.)
    with pytest.raises(ValueError, match='nonorthonormal'):
        pt.kernel(mf, dict(r, mo_coeff=2*r['mo_coeff']))
    with pytest.raises(ValueError, match='energy'):
        pt.kernel(mf, dict(r, e_tot=1.))
    with pytest.raises(NotImplementedError, match='real'):
        pt.kernel(mf, dict(r, mo_coeff=r['mo_coeff'].astype(complex)))
    with pytest.raises(NotImplementedError, match='exact'):
        pt.kernel(mf.density_fit(), r)
    with pytest.raises(NotImplementedError, match='Hartree-Fock'):
        pt.kernel(mf.mol.ROKS(), r)
    monkeypatch.setattr(mf, 'max_memory', .0001)
    with pytest.raises(MemoryError):
        pt.kernel(mf, r)


def test_gpu():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    from gpu4pyscf import scf as gscf
    atom = 'O 0 0 0; N 0 0 2.3; H 0 1 2.3'
    mf = scf.ROHF(gto.M(atom=atom, spin=4, basis='def2-svp', verbose=0)).run()
    gpu = gscf.ROHF(mf.mol)
    guess = cr.fragment_orbitals(mf, [(0, 2), (1, 2)])
    a = cr.scf(mf, '++--', mo_coeff=guess, conv_tol_grad=1.e-7)
    b = cr.scf(gpu, '++--', mo_coeff=cp.asarray(guess), conv_tol_grad=1.e-7)
    for aux in (None, 'def2-svp-ri'):
        opts = dict(nfrozen=2, auxbasis=aux, cisd_density=True, batch_size=29)
        cpu_result = pt.kernel(mf, a, **opts)
        gpu_result = pt.kernel(gpu, b, **opts)
        assert isinstance(gpu_result['mo_coeff'], cp.ndarray)
        assert gpu_result['e_class'] == pytest.approx(cpu_result['e_class'], abs=1.e-9)
        assert gpu_result['e_tot'] == pytest.approx(cpu_result['e_tot'], abs=1.e-9)


@pytest.fixture(scope='module')
def orca():
    import json
    from benchmarks.csf_ropt2 import DATA
    return json.loads(DATA.read_text())


@pytest.mark.parametrize('name', [
    'ch2s_ri', 'ch_exact', 'hnos_exact', 'hnos_ri_fc_cisd', 'n2loc_exact', 'n2loc_cisd'])
def test_orca_classes(orca, name):
    from benchmarks.csf_ropt2 import reference
    mf, r, opts = reference(orca, name)
    out = pt.kernel(mf, r, **opts)
    ref = orca['cases'][name]
    for k in CLASSES:
        tol = 2.e-8 if k == 'Va' and name == 'n2loc_cisd' else 1.e-9
        assert abs(out['e_class'][k]-ref['e_class'][k]) < tol
    assert abs(out['e_cisd']-ref['e_internal']) < 1.e-9
    if name == 'ch2s_ri':
        assert abs(out['cisd_offset']) > 1.e-6
        assert abs(out['cisd_energies'][out['cisd_root']]) < 1.e-12
    if name == 'ch_exact':
        assert out['cisd_root'] == 2
    if name == 'n2loc_cisd':
        alt = pt.kernel(mf, r, **opts, metric_thresh=1.e-6)
        assert alt['dimensions']['Va'] < out['dimensions']['Va']
        assert abs(alt['e_class']['Va']-ref['e_class']['Va']) < 1.e-9


def test_selection_and_explicit_fallback(orca):
    from benchmarks.csf_ropt2 import reference
    mf, r, opts = reference(orca, 'ch_thr95')
    with pytest.raises(ValueError, match='weight'):
        pt.kernel(mf, r, cisd_thresh=.95)
    with pytest.warns(RuntimeWarning, match='lowest root'):
        fallback = pt.kernel(mf, r, **opts)
    assert fallback['cisd_fallback_used'] and fallback['cisd_root'] == 0
    assert fallback['cisd_weight'] < 1.e-12
    assert abs(fallback['e_tot']-orca['cases']['ch_thr95']['e_tot']) < 1.e-9


def test_multiple_roots_above_threshold(orca):
    # Independent full M_S = 1 CASCI includes every triplet and one quintet.
    from benchmarks.csf_ropt2 import reference
    mf, r, opts = reference(orca, 'hcn_thr40')
    mc = mcscf.CASCI(mf, 4, (3, 1))
    mc.fcisolver.nroots = 16
    energies, _, states = mc.kernel(r['mo_coeff'])[:3]
    weights = np.array([abs(np.vdot(cr.ci_vector(r['csf']), c))**2 for c in states])
    i, j = np.argsort(-weights)[:2]
    assert .45 < weights[j] < .46 < weights[i]
    a = pt.kernel(mf, r, **opts)
    assert abs(a['e_ref']+a['e_cisd']-energies[i]) < 1.e-10
    assert abs(a['cisd_weight']-weights[i]) < 1.e-9
    for name, root in [('hcn_thr40', j), ('hcn_thr45', j), ('hcn_thr46', i)]:
        ref = orca['cases'][name]
        assert abs(ref['e_ref']+ref['e_internal']-energies[root]) < 1.e-9
