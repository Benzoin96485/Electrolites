"""Independent dense checks of the determinant-tiled AC0/AC0D/NEVPTS path."""
import numpy as np
import pytest
from pyscf import fci, gto, mcscf, scf

from electrolites import ac0
from electrolites._ac0_active import CIBlocks
from electrolites._population import host


def _backend(name):
    if name == 'cpu':
        return np
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA device')
    return cp


def _rotated_reference(n, nelec):
    # A nonstationary vector makes the operator ordering check sensitive
    # to both commutator corrections and the one-body trace term.
    rng = np.random.default_rng(562)
    shape = tuple(fci.cistring.num_strings(n, k) for k in nelec)
    ci, target = rng.normal(size=(2, *shape))
    ci /= np.linalg.norm(ci)
    target /= np.linalg.norm(target)
    u = np.linalg.qr(rng.normal(size=(n, n)))[0]
    h = rng.normal(size=(n, n))
    h += h.T
    g = rng.normal(size=(2*n+3, n, n, n))
    g += g.swapaxes(2, 3)
    a = g[:n] + g[:n].swapaxes(0, 1)
    a += a.transpose(2, 3, 0, 1)
    core, virtual = g[n:n+2], g[n+2:]
    d1, d2 = fci.direct_spin1.make_rdm12(ci, n, nelec)
    p3 = fci.rdm.make_dm123('FCI3pdm_kern_sf', ci, ci, n, nelec)[2]
    p3 = np.einsum('abcdef,ap,bq,cr,ds,et,fu->pqrstu', p3, *([u]*6), optimize=True)
    d2n = np.einsum('abcd,ap,bq,cr,ds->pqrs', d2, *([u]*4), optimize=True)
    return ci, target, u, h, a, core, virtual, d1, d2, d2n, p3


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
@pytest.mark.parametrize('n,nelec', [(3, (2, 0)), (4, (1, 2)), (4, (4, 2)), (5, (3, 3))])
def test_direct_products(backend, n, nelec):
    xp = _backend(backend)
    ci, target, u, h, g, core, virtual, d1, d2, d2n, p3 = _rotated_reference(n, nelec)
    blocks = CIBlocks(xp, ci, n, nelec, workspace_mb=.0001)
    r1, r2 = blocks.rdm12()
    np.testing.assert_allclose(r1, d1, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(r2, d2, atol=1.e-13, rtol=0.)
    t1 = fci.direct_spin1.trans_rdm1(ci, target, n, nelec).T
    np.testing.assert_allclose(blocks.transitions([target, ci]), [t1, d1], atol=1.e-13, rtol=0.)
    prod = blocks.contracted3(u, g, core, virtual)
    assert blocks.peak_columns == max(ci.shape)
    assert isinstance(prod.active, xp.ndarray)
    a = np.einsum('pvrs,utpwrs->tuvw', g, p3) - np.einsum('wqrs,utvqrs->tuvw', g, p3)
    np.testing.assert_allclose(host(prod.active), a, atol=2.e-12, rtol=0.)
    args = h, g, u.T @ d1 @ u, d2n
    dense = ac0.ActiveSpace(*args, p3, negative='keep')
    direct = ac0.ActiveSpace(*args, prod, negative='keep', xp=xp)
    np.testing.assert_allclose(dense.w, direct.w, atol=1.e-9, rtol=1.e-10)
    for integral, routine in [(core, ac0._couple_vi), (virtual, ac0._couple_vii)]:
        f = np.random.default_rng(802).normal(size=integral.shape[:2])
        q = routine(direct, xp, xp.asarray(f), xp.asarray(integral), None)
        ref = routine(dense, np, f, integral, None)
        np.testing.assert_allclose(host(q), ref, atol=2.e-12, rtol=0.)


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom='O 0 0 0; H .05 .76 .60; H 0 -.81 .56', basis='6-31g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(conv_tol=1.e-11), 5, 6)
    mc.fcisolver.nroots = 3
    mc.kernel()
    assert np.all(mc.converged)
    return mc


def _compare(x, y, tol=2.e-8):
    assert x['active_algorithm'] == 'direct' and y['active_algorithm'] == 'dense'
    for key in ('components', 'classes'):
        assert x[key] == pytest.approx(y[key], abs=tol, rel=0.)
    assert x['total'] == pytest.approx(y['total'], abs=tol, rel=0.)
    assert x['min_abs_denominator'] == pytest.approx(y['min_abs_denominator'], abs=tol)
    assert x['brillouin'] == pytest.approx(y['brillouin'], abs=tol)
    assert x['unstable_excitations'] == y['unstable_excitations']
    for a, b in zip(x.get('transitions', ()), y.get('transitions', ()), strict=True):
        assert a['root'] == b['root']
        assert a['components'] == pytest.approx(b['components'], abs=tol, rel=0.)
        assert a['weight'] == pytest.approx(b['weight'], abs=tol)


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
@pytest.mark.parametrize('density_fit', [False, True])
def test_nine_terms(water, backend, density_fit):
    _backend(backend)
    options = dict(density_fit=density_fit, auxbasis='weigend' if density_fit else None)
    for method in ('AC0', 'NEVPTS'):
        for root, negative in ((0, 'drop'), (1, 'keep')):
            opts = dict(options, root=root, negative=negative, nfrozen=root)
            dense = ac0.analyze(water, method, active_algorithm='dense', **opts)
            blocked = ac0.analyze(water, method, active_algorithm='direct', workspace_mb=.007,
                                  backend=backend, **opts)
            assert blocked['active_tile_columns'] == 10
            _compare(blocked, dense)


@pytest.mark.parametrize('backend,assign', [('cpu', 'order'), ('gpu', 'overlap')])
def test_one_density_pass_per_state(water, monkeypatch, backend, assign):
    _backend(backend)
    dense = [ac0.analyze(water, 'AC0D', root=k, assign=assign, active_algorithm='dense')
             for k in range(3)]
    count = []
    original = CIBlocks.rdm12

    def counted(self):
        count.append(self.ci.shape)
        return original(self)

    monkeypatch.setattr(CIBlocks, 'rdm12', counted)
    roots = [2, 0, 1]
    result = ac0.spectrum(water, 'AC0D', roots=roots, active_algorithm='direct', backend=backend,
                          assign=assign, workspace_mb=.03)
    assert len(count) == 3
    for x, k in zip(result['states'], roots, strict=True):
        assert x['root'] == k
        _compare(x, dense[k])
    assert any(x['weight'] > .01 for x in result['states'][0]['transitions'])
    assert result['excitation'][1] == pytest.approx(dense[0]['total']-dense[2]['total'])


def test_auto_avoids_three_density_and_full_excitation_array(monkeypatch):
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='cc-pvdz', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(), 10, 2).run()
    assert ac0.analyze(mc, 'AC0', backend='cpu')['active_algorithm'] == 'dense'
    dense = ac0.analyze(mc, 'NEVPTS', active_algorithm='dense')

    def forbidden(*args, **kwargs):
        raise AssertionError('direct path called a dense RDM routine')

    monkeypatch.setattr(fci.rdm, 'make_dm123', forbidden)
    monkeypatch.setattr(fci.direct_spin1, 'make_rdm12', forbidden)
    direct = ac0.analyze(mc, 'NEVPTS', workspace_mb=.05)
    assert direct['active_tile_columns'] < mc.ci.size
    _compare(direct, dense)


def test_workspace_guards(water):
    for bad in (0, -1, True, 'auto', np.nan, np.inf):
        with pytest.raises(ValueError, match='workspace_mb'):
            ac0.analyze(water, workspace_mb=bad)
    with pytest.raises(ValueError, match='active_algorithm'):
        ac0.analyze(water, active_algorithm='approximate')
    with pytest.raises(ValueError, match='at least one root'):
        ac0.spectrum(water, roots=[])


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
@pytest.mark.parametrize('atom,spin,n,ne,frozen', [
    ('Li 0 0 0', 1, 3, 1, 1),                           # no correlated core
    ('O 0 0 0', 2, 4, 6, 0),                            # no virtual orbitals
    ('H 0 0 0; H 0 0 .8', 2, 2, 2, 0),                # neither, no active mode
])
def test_empty_blocks(backend, atom, spin, n, ne, frozen):
    _backend(backend)
    mol = gto.M(atom=atom, basis='sto-3g', spin=spin, verbose=0)
    mc = mcscf.CASCI(scf.ROHF(mol).run(), n, ne).run()
    for name in ('AC0', 'NEVPTS'):
        dense = ac0.analyze(mc, name, nfrozen=frozen, active_algorithm='dense')
        blocked = ac0.analyze(mc, name, nfrozen=frozen, active_algorithm='direct',
                              backend=backend, workspace_mb=.01)
        _compare(blocked, dense)


@pytest.mark.parametrize('backend', ['cpu', 'gpu'])
def test_orca_classes(backend):
    from benchmarks.ac0 import compare, load
    _backend(backend)
    cases = load()['cases']
    for name in ('h2o_cas44', 'h2o_triplet_cas44', 'ch2_triplet_cas32',
                 'h2o_hf_orbitals', 'ch2_two_roots'):
        for row in compare(cases[name], backend=backend, active_algorithm='direct',
                           workspace_mb=.01):
            assert row['max_difference'] < 2.e-8, (name, row)


@pytest.mark.parametrize('fit', [False, True])
def test_gpu_reference_above_eight_active_orbitals(fit):
    _backend('gpu')
    from electrolites import casscf_gpu
    mol = gto.M(atom='O 0 0 0; H .05 .06 .97', basis='cc-pvdz', spin=1, verbose=0)
    mf = scf.ROHF(mol).run()
    gpu = casscf_gpu.CASCI(mf, 10, 7, density_fit=fit, auxbasis='weigend')
    gpu.canonicalization = False
    gpu.run()
    assert gpu.converged
    # Compare on exactly the same reference, also avoiding GPU J/K on the host.
    cpu = mcscf.CASCI(mf, 10, 7)
    cpu.mo_coeff, cpu.ci = gpu.mo_coeff, gpu.ci
    cpu.e_tot, cpu.converged = gpu.e_tot, gpu.converged
    for method in ('AC0', 'NEVPTS'):
        blocked = ac0.analyze(gpu, method, workspace_mb=3)
        assert blocked['backend'] == 'gpu' and blocked['density_fit'] == fit
        assert blocked['active_tile_columns'] < cpu.ci.size
        dense = ac0.analyze(cpu, method, active_algorithm='dense',
                            density_fit=fit, auxbasis='weigend')
        _compare(blocked, dense)
