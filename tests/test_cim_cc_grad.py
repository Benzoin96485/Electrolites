"""CCSD center weights, integral adjoints and complete-domain limits."""
import numpy as np
import pytest
from pyscf import cc, gto

from benchmarks.cim_cc_grad import _cphf
from benchmarks.cim_grad import CHAIN, RADICAL, WATER, _scf, _selection
from electrolites import _cim_cc_grad as cg
from electrolites.cim import CIM
from electrolites.dlpno import reverse as ad
from electrolites.ucim import UCIM


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.fixture(scope='module')
def water():
    return _scf(gto.M(atom=WATER, basis='6-31g', verbose=0), False)


@pytest.fixture(scope='module')
def chain():
    return _scf(gto.M(atom=CHAIN, basis='cc-pvdz', verbose=0), False)


def _fd(model, kw, xyz=None, dh=None, step=2e-4):
    """Rebuild each SCF, graph, domain and CC solution from scratch."""
    selected = _selection(model, model)
    mf = model.mf

    def value(h):
        mol = mf.mol
        if xyz is not None:
            mol = mol.set_geom_(mol.atom_coords()+h*xyz, unit='bohr', inplace=False)
        move = _scf(mol, False, mf.make_rdm1(), None if dh is None else h*dh)
        other = type(model)(move, model.method, **kw)
        other.conv_tol = other.conv_tol_normt = 1e-12
        e = other.kernel().e_tot
        assert _selection(model, other) == selected
        return e

    return (value(step)-value(-step))/(2*step)


def _check(r, backend='numpy'):
    assert abs(r.diagnostics['replay_error']) < 2e-9
    for info in r.diagnostics['cc_clusters']:
        assert info['backend'] == backend
        assert info['primal_residual'] < 1e-8
        assert info['adjoint_residual'] < 1e-9
    assert np.max(abs(r.gradient().sum(axis=0))) < 1e-8
    assert np.max(abs((r.density*r.mf.get_ovlp()).sum(axis=(-2, -1)))) < 1e-9


@pytest.mark.parametrize('frozen', [0, 1])
def test_full_domain_ccsd(water, frozen):
    model = CIM(water, 'ccsd', threshold=0., integrals='exact', frozen=frozen)
    r = model.response()
    _check(r)
    cc0 = cc.CCSD(water, frozen=frozen).run(conv_tol=1e-12, conv_tol_normt=1e-10,
                                           diis=False, max_cycle=180)
    assert cc0.converged and abs(cc0.e_tot-r.result.e_tot) < 1e-9
    np.testing.assert_allclose(r.gradient(), cc0.nuc_grad_method().kernel(), atol=3e-7, rtol=0.)
    np.testing.assert_allclose(r.gradient([3, 0]), r.gradient()[[3, 0]], atol=1e-10)
    assert r.diagnostics['cd_rank'] < r.diagnostics['cd_pairs']
    assert (model.conv_tol, model.conv_tol_normt) == (1e-8, 1e-6)


@pytest.mark.parametrize('integrals', ['ri', 'exact'])
def test_average_and_cut_domains(chain, integrals):
    kw = dict(distance=1.95, virtual_threshold=.03, integrals=integrals)
    if integrals == 'ri':
        kw.update(ao_cut=.42, virtual_threshold=.075, auxbasis='cc-pvdz-ri')
    model = CIM(chain, 'ccsd', **kw)
    r = model.response()
    _check(r)
    assert r.diagnostics['boys_0']['lambda_solves'] == 1
    assert abs(r.result.parts['average']) > 1e-7
    assert any(len(x.central) < len(x.orbitals) for x in model.clusters)
    assert len(r.diagnostics['cc_clusters']) == len(model.clusters) > 1
    assert min(a[0] for a in r.diagnostics['virtual_ranks']) < chain.mol.nao-model.nocc
    if integrals == 'ri':
        assert min(len(x.ao_atoms) for x in model.jobs()) < chain.mol.natm
    xyz = np.random.default_rng(733).normal(size=(4, 3))
    xyz /= np.linalg.norm(xyz)
    analytic = (r.gradient()*xyz).sum()
    for h in (2e-4, 1e-4):
        assert abs(_fd(model, kw, xyz=xyz, step=h)-analytic) < 1e-7


def test_dipole_tail_and_relaxed_density(water):
    kw = dict(doi_threshold=.013, virtual_threshold=.03, distant='dipole', auxbasis='cc-pvdz-ri')
    model = CIM(water, 'ccsd', **kw)
    r = model.response()
    _check(r)
    assert abs(r.result.parts['dipole']) > 1e-9
    dm = r.make_rdm1()
    a = np.random.default_rng(71).normal(size=dm.shape)
    np.fill_diagonal(a, 0.)
    off = .05*(a+a.T)
    assert abs(_fd(model, kw, dh=off, step=4e-5)-(off*dm).sum()) < 1e-7
    nuc = water.mol.atom_charges() @ water.mol.atom_coords()
    field = _fd(model, kw, dh=water.mol.intor('int1e_r')[1], step=2e-5)
    assert abs(nuc[1]-field-r.dip_moment(unit='AU')[1]) < 1e-7


def test_environment_multiplicity():
    atom = [('He', (1.8, 0, 0)), ('He', (-1.8, 0, 0)), ('He', (0, 1.2, 0)),
            ('He', (0, -1.2, 0)), ('He', (0, 0, 1.3)), ('He', (0, 0, 3.))]
    mf = _scf(gto.M(atom=atom, basis='6-31g', verbose=0), False)
    kw = dict(distance=2.55, integrals='exact')
    model = CIM(mf, 'ccsd', **kw)
    r = model.response()
    separate = CIM(mf, 'ccsd', **kw, merge=False).response()
    assert len(r.result.clusters) < len(separate.result.clusters)
    assert any(n == 3 for _, n in r.result.outside_pairs.values())
    np.testing.assert_allclose(r.gradient(), separate.gradient(), atol=1e-9, rtol=0.)
    np.testing.assert_allclose(r.make_rdm1(), separate.make_rdm1(), atol=1e-9, rtol=0.)
    xyz = np.random.default_rng(581).normal(size=(6, 3))
    assert abs(_fd(model, kw, xyz=xyz, step=1e-4)-(r.gradient()*xyz).sum()) < 1e-7


@pytest.mark.parametrize('size', [1, 1 << 20])
def test_ladder_sources(monkeypatch, size):
    """Unequal dimensions, nonsymmetric factors, cached and tiled."""
    monkeypatch.setattr(cg, '_LADDER_BYTES', size)
    rng = np.random.default_rng(9)
    arrays = [rng.normal(size=shape) for shape in [(3, 2, 4, 5), (4, 4, 7), (5, 5, 7)]]
    t, a, b = xs = list(map(ad.Variable, arrays))
    y = cg._ladder(np, t, a, b)
    ref = np.einsum('ijef,aeP,bfP->ijab', *arrays)
    np.testing.assert_allclose(y.v, ref, atol=1e-12, rtol=0.)
    g = rng.normal(size=ref.shape)
    bars = ad.gradients((g*y).sum(), xs)
    for i, bar in enumerate(bars):
        copy = arrays.copy()
        delta = copy[i] = rng.normal(size=bar.shape)
        expected = np.einsum('ijab,ijef,aeP,bfP->', g, *copy)
        assert abs(expected-(delta*bar).sum()) < 1e-10


def test_driver_clears_failure(water):
    m = CIM(water, 'ccsd', threshold=0., integrals='exact')
    g = m.nuc_grad_method()
    g.kernel()
    m.max_cycle = 1
    with pytest.raises(RuntimeError, match='did not converge'):
        g.kernel()
    assert g.de is None and g.response is None


@pytest.mark.skipif(not _gpu(), reason='requires a CUDA device')
@pytest.mark.parametrize('integrals', ['ri', 'exact'])
def test_cc_device(chain, integrals):
    kw = dict(distance=1.95, virtual_threshold=.03, integrals=integrals)
    cpu = CIM(chain, 'ccsd', **kw).response()
    gpu = CIM(chain.to_gpu(), 'ccsd', **kw).response()
    _check(gpu, backend='cupy')
    np.testing.assert_allclose(gpu.gradient(), cpu.gradient(), atol=4e-9, rtol=0.)
    np.testing.assert_allclose(gpu.make_rdm1(), cpu.make_rdm1(), atol=4e-9, rtol=0.)


@pytest.fixture(scope='module')
def radical():
    return _scf(gto.M(atom=RADICAL, spin=1, basis='6-31g', verbose=0), False)


@pytest.fixture(scope='module')
def uchain():
    atom = 'He 0 .2 0; H 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2'
    return _scf(gto.M(atom=atom, spin=1, basis='6-31g', verbose=0), False)


def test_unrestricted_full_domain(radical):
    r = UCIM(radical, 'uccsd', threshold=0., integrals='exact', frozen=1).response()
    _check(r)
    ref = cc.CCSD(radical, frozen=1).run(conv_tol=1e-13, conv_tol_normt=1e-11,
                                         diis=False, max_cycle=180)
    assert ref.converged and abs(r.result.e_tot-ref.e_tot) < 2e-9
    dense = _cphf(ref, r.gradient())['cphf'][-1]
    assert dense['residual'] < 1e-12
    assert dense['gradient_difference'] < 1e-8


@pytest.mark.skipif(not _gpu(), reason='requires a CUDA device')
@pytest.mark.parametrize('integrals', ['ri', 'exact'])
def test_unrestricted_device(uchain, integrals):
    kw = dict(distance=1.95, integrals=integrals, virtual_threshold=.075)
    cpu = UCIM(uchain, 'uccsd', **kw).response()
    gpu = UCIM(uchain.to_gpu(), 'uccsd', **kw).response()
    _check(gpu, backend='cupy')
    np.testing.assert_allclose(gpu.gradient(), cpu.gradient(), atol=4e-9, rtol=0.)
    np.testing.assert_allclose(gpu.make_rdm1(), cpu.make_rdm1(), atol=4e-9, rtol=0.)


def test_unrestricted_weighted_gradient_and_unequal_spin_spaces(uchain):
    kw = dict(distance=1.95, virtual_threshold=.075, distant='average', integrals='exact')
    model = UCIM(uchain, 'uccsd', **kw)
    r = model.response()
    _check(r)
    for name in ['boys_0', 'boys_1', 'uhf']:
        assert r.diagnostics[name]['lambda_solves'] == 1
    assert abs(r.result.parts['average']) > 1e-7
    assert any(a != b for a, b in r.diagnostics['virtual_ranks'])
    xyz = np.random.default_rng(200).normal(size=(4, 3))*.23
    for h in (2e-4, 1e-4):
        assert abs(_fd(model, kw, xyz=xyz, step=h)-(r.gradient()*xyz).sum()) < 1e-7


def test_unrestricted_charge_and_spin(radical):
    kw = dict(distance=1.95, virtual_threshold=.03, distant='dipole', dipole_min_distance=.55,
              auxbasis='cc-pvdz-ri')
    model = UCIM(radical, 'uccsd', **kw)
    r = model.response()
    assert model.ncore == (1, 1) and abs(r.result.parts['dipole']) > 1e-8
    dm = r.make_rdm1()
    np.testing.assert_allclose((dm*radical.get_ovlp()).sum(axis=(1, 2)), radical.nelec, atol=1e-10)
    x = radical.mol.intor('int1e_r')[1]
    dh = np.stack((x, -x))
    assert abs(_fd(model, kw, dh=dh, step=2e-5)-(dm*dh).sum()) < 2e-7
    ao = np.random.default_rng(321).normal(size=dm.shape)
    dh = .045*(ao+ao.transpose(0, 2, 1))
    assert abs(_fd(model, kw, dh=dh, step=4e-5)-(dm*dh).sum()) < 2e-7


def test_unrestricted_closed_shell_limit(water):
    kw = dict(doi_threshold=.013, virtual_threshold=.03, distant='dipole', integrals='exact')
    rhf = CIM(water, 'ccsd', **kw).response()
    uhf = UCIM(water.to_uhf(), 'uccsd', **kw).response()
    np.testing.assert_allclose(rhf.gradient(), uhf.gradient(), atol=3e-9, rtol=0.)
    for d in uhf.make_rdm1():
        np.testing.assert_allclose(.5*rhf.make_rdm1(), d, atol=3e-9, rtol=0.)


def test_unrestricted_one_spin_and_no_pairs():
    atom = 'H 0 0 0; H .1 .1 1.4; H 1.8 .1 .3'
    mf = _scf(gto.M(atom=atom, basis='6-31g', spin=3, verbose=0), False)
    kw = dict(distance=1.95, distant='dipole', integrals='exact')
    model = UCIM(mf, 'uccsd', **kw)
    r = model.response()
    xyz = np.random.default_rng(301).normal(size=(3, 3))*.14
    assert abs(_fd(model, kw, xyz=xyz, step=2e-4)-(r.gradient()*xyz).sum()) < 1e-7
    np.testing.assert_array_equal(r.make_rdm1()[1], 0.)
    empty = UCIM(mf, 'uccsd', distance=0., distant='none').response()
    assert empty.result.e_corr == 0.
    assert all(q['variables'] == 0 for q in empty.diagnostics['cc_clusters'])
    np.testing.assert_allclose(empty.gradient(), mf.nuc_grad_method().kernel(), atol=1e-10)
    for method in ('dlpno-ump2', 'pno-uccsd', 'pno-uccsd(t)'):
        with pytest.raises(NotImplementedError, match='canonical'):
            UCIM(mf, method).response()
