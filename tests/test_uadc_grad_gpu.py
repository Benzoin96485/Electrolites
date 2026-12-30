"""Device derivatives of spin-resolved UHF ADC(2) states."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import radc_grad as rb
from benchmarks.uadc_grad import ORIGIN, directional, probes, radical, reference, solver
from electrolites import radc_grad, uadc_grad, uadc_population

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def mf():
    return reference(radical())[0]


@pytest.mark.parametrize('kind,core', [('ip', None), ('ea', None), ('ee', None),
                                       ('ip', ((0,), (0,)))])
@pytest.mark.parametrize('fit', [False, True])
def test_asymmetric_frozen(mf, kind, core, fit):
    """Different frozen counts, with a beta virtual and three alpha occupied."""
    frozen = ((1, 2, 3), (6,))
    settings = dict(kind=kind, core=core, frozen=frozen, fit=fit)
    a, b = [solver(mf, gpu=gpu, **settings) for gpu in (False, True)]
    x, y = [uadc_grad.kernel(q, root_tol=1.e-8) for q in (a, b)]
    assert y.backend == 'gpu' and y.sector == x.sector
    for key in ('energy', 'omega', 'dm1', 'dipole', 'gradient', 'reference_dm1',
                'reference_gradient', 'relative_gradient', 'relative_dipole', 'delta_occupations'):
        assert_allclose(getattr(y, key), getattr(x, key), atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('jk,fit', [(False, False), (False, True), (True, False), (True, True)])
def test_explicit_spin_cores(jk, fit):
    """Spin-select different core indices while a deeper alpha shell stays active."""
    mol = radical()
    mf = reference(mol, jk=jk)[0]
    base = dict(core=((1,), (0,)), frozen=((2, 3), (1, 2)), fit=fit)
    systems = [dict(kind='ip', **base)]
    for corr in (False, True):
        for both in (False, True):
            systems.append(dict(kind='ee', correlate_core=corr, include_double_core=both, **base))
    _, motion, op = probes(mol)
    gd = directional(mol, systems, jk=jk, motion=motion)
    dd = directional(mol, systems, jk=jk, potential=op)
    for opt, g, d in zip(systems, gd, dd, strict=True):
        a = solver(mf, gpu=True, **opt)
        r = uadc_grad.kernel(a, root_tol=1.e-8, origin=ORIGIN)
        assert r.reference_fitted == jk and r.correlation_fitted == fit
        assert_allclose([np.vdot(r.gradient, motion), np.vdot(r.reference_gradient, motion)],
                        g, atol=2.e-7, rtol=0.)
        assert_allclose([np.vdot(r.dm1, op), np.vdot(r.reference_dm1, op)],
                        d, atol=2.e-7, rtol=0.)
        assert_allclose(r.gradient.sum(0), 0., atol=1.e-8)
        assert_allclose(np.cross(mol.atom_coords(), r.gradient).sum(0), 0., atol=2.e-8)
        assert max(r.z_residual, r.orbital_residual, r.density_error) < 1.e-8
        if opt.get('correlate_core') is False:
            full = uadc_grad.kernel(a, reference='all-active', origin=ORIGIN)
            assert full.omega == r.omega
            assert abs(full.energy-r.energy) > 1.e-7
            assert_allclose(full.relative_gradient, r.relative_gradient, atol=1.e-8)
            assert_allclose(full.difference_dm1, r.difference_dm1, atol=1.e-8)
            base_ref = uadc_grad.kernel(solver(mf, 'ip', gpu=True, fit=fit,
                                               frozen=base['frozen']))
            assert_allclose(full.reference_dm1, base_ref.reference_dm1, atol=1.e-8)
            assert_allclose(full.reference_gradient, base_ref.reference_gradient, atol=1.e-8)


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
def test_ri_device(mf, monkeypatch, kind):
    from electrolites import _charged_host, dfmp2_grad, uadc_gpu
    flags = []

    def forbid(*args, **kwargs):
        raise AssertionError('unexpected host or conventional path')

    def checked(fn, i):
        def run(*args, **kwargs):
            assert isinstance(args[i], cp.ndarray)
            flags.append(fn.__name__)
            return fn(*args, **kwargs)
        return run

    monkeypatch.setattr(_charged_host, '_derivative', forbid)
    monkeypatch.setattr(uadc_gpu, '_device_transform', forbid)
    monkeypatch.setattr(dfmp2_grad, 'nonsep_grad', checked(dfmp2_grad.nonsep_grad, 4))
    monkeypatch.setattr(dfmp2_grad, '_pcg', checked(dfmp2_grad._pcg, 1))
    a = solver(mf, kind, gpu=True, fit=True, properties=True)
    t = [x.copy() for x in a.t2[0]]
    r = uadc_grad.kernel(a, index=1)
    assert flags.count('nonsep_grad') == 4 and flags.count('_pcg') == 2
    flags.clear()
    q = uadc_grad.kernel(a, index=1, gradient=False)
    assert flags == ['_pcg', '_pcg']
    assert_allclose(q.dm1, r.dm1, atol=1.e-10)
    assert_allclose(q.dipole, r.dipole, atol=1.e-10)
    assert all(bool(cp.array_equal(x, y)) for x, y in zip(t, a.t2[0]))


@pytest.mark.parametrize('kind', ['ip', 'ea', 'ee'])
def test_packed_axis(kind):
    # At three beta occupied and two alpha virtual orbitals PySCF
    # mistakes the leading axis of OVvv (3,4,3) for a compressed pair.
    mol = radical('CH2')
    mf = reference(mol)[0]
    systems = [dict(kind=kind, fit=fit) for fit in (False, True)]
    _, motion, _ = probes(mol)
    gd = directional(mol, systems, motion=motion)
    for opt, g in zip(systems, gd, strict=True):
        a = solver(mf, gpu=True, **opt)
        assert a._nocc[1] == 3 and a._nvir[0] == 2
        r = uadc_grad.kernel(a)
        assert_allclose([np.vdot(x, motion) for x in (r.gradient, r.reference_gradient)], g,
                        atol=2.e-7, rtol=0.)


@pytest.mark.parametrize('fit', [False, True])
@pytest.mark.parametrize('kind', ['ip', 'ee'])
def test_closed_shell_cvs_limits(kind, fit):
    mean = rb.reference(rb.water())[0]
    opts = dict(fit=fit, gpu=True, correlate_core=kind == 'ip', include_double_core=kind == 'ip')
    restricted = rb.solver(mean, kind, core=(0,), **opts)
    x = radc_grad.kernel(restricted)
    a = solver(mean.to_uhf(), kind, core=((0,), (0,)), nroots=8, **opts)
    index = int(abs(a.E-x.omega).argmin())
    y = uadc_grad.kernel(a, index, group_degenerate=True)
    assert_allclose(y.omega, x.omega, atol=1.e-9, rtol=0.)
    assert_allclose(y.total_dm1, x.dm1, atol=1.e-8, rtol=0.)
    assert_allclose(y.spin_dm1, 0., atol=1.e-8)
    assert_allclose(y.gradient, x.gradient, atol=1.e-8, rtol=0.)


def test_gpu_mutations(mf):
    a = solver(mf, 'ee', gpu=True, core=((0,), (0,)))
    a.conv[0] = False
    with pytest.raises(RuntimeError, match='unconverged'):
        uadc_grad.kernel(a)
    a.conv[0] = True
    a._adc_es.U[3, 0] += .1
    a.U[3, 0] += .1
    with pytest.raises(ValueError, match='outside'):
        uadc_grad.kernel(a)


@pytest.mark.parametrize('kind', ['ip', 'ee'])
def test_cvs_population(mf, kind):
    a = solver(mf, kind, gpu=True, fit=True, core=((0,), (0,)), properties=True)
    fixed, = uadc_population.solve(a)
    state, = uadc_population.solve(a, relaxed=True)
    assert isinstance(state.ground, cp.ndarray) and isinstance(state.fixed_ground, cp.ndarray)
    host = state.to_cpu()
    assert isinstance(host.excited, np.ndarray) and isinstance(host.fixed_excited, np.ndarray)
    r = uadc_grad.kernel(a, gradient=False)
    assert_allclose(host.excited, r.dm1, atol=1.e-9)
    assert_allclose(host.fixed_excited, fixed.to_cpu().excited, atol=1.e-10)
    assert_allclose(state.analyze()['lowdin']['spin'], r.analyze()['lowdin']['spin'],
                    atol=1.e-9)
    assert_allclose(state.analyze(relaxed=False)['mulliken']['charges'],
                    fixed.analyze()['mulliken']['charges'], atol=1.e-10)


@pytest.mark.parametrize('occ,vir', [((3, 2), (3, 4)), ((1, 1), (1, 1))])
def test_arbitrary_device_vectors(occ, vir):
    """All block adjoints for arbitrary vectors, including empty same-spin pairs."""
    from types import SimpleNamespace
    from electrolites import _uadc_response as spin, uadc_gpu
    from electrolites._population import host

    rng = np.random.default_rng(1568)
    eps = [np.r_[-np.arange(1., o+1), np.arange(1., v+1)] for o, v in zip(occ, vir)]
    eri = {}
    for (s, u), tag in zip(spin._PAIRS, ('ovvo', 'ovVO', 'OVVO')):
        w = rng.normal(size=(occ[s], vir[s], vir[u], occ[u]))
        eri[tag] = w+w.transpose(3, 2, 1, 0) if s == u else w

    for kind in ('ip', 'ea', 'ee'):
        vectors = rng.normal(size=(sum(uadc_gpu._blocks(kind, occ, vir)), 2))
        results = []
        for xp in (np, cp):
            blocks = {}
            eris = SimpleNamespace(**{k: xp.asarray(a) for k, a in eri.items()})
            excluded = ((), ())
            t, g, den = spin.amplitudes(eris, list(map(xp.asarray, eps)), occ, excluded, xp)

            def add(s, p, u, q, x, start=0):
                assert isinstance(x, xp.ndarray)
                id_ = (s, p, u, q, start)
                blocks[id_] = blocks.get(id_, 0.)+host(x)

            h, p = spin.densities(t, g, den, excluded, kind, xp.asarray(vectors), add, xp)
            for idx, a in enumerate(h+p):
                blocks[idx] = host(a)
            results.append(blocks)
        assert results[0].keys() == results[1].keys()
        for key, value in results[0].items():
            assert_allclose(results[1][key], value, atol=1.e-11, rtol=0.)


def test_cartesian_exact_gradient():
    """Cartesian d shell and a genuine open-shell reference."""
    from benchmarks.uadc import NH2
    from benchmarks.radc_grad import central
    from pyscf import gto

    mol = gto.M(atom=NH2, basis='6-31g*', spin=1, cart=True, verbose=0)
    mean = reference(mol)[0]
    a = solver(mean, 'ip', gpu=True)
    r = uadc_grad.kernel(a)
    _, motion, _ = probes(mol)

    def energy(h):
        geom = mol.set_geom_(mol.atom_coords()+h*motion, unit='Bohr', inplace=False)
        ref = solver(reference(geom)[0], 'ip')
        return ref.scf_energy+ref.e_corr+ref._adc_es.E[0]

    assert_allclose(np.vdot(motion, r.gradient), central(energy, 5.e-4), atol=2.e-7, rtol=0.)


def test_no_valence_pairs(mf):
    """Unequal core counts, no valence pairs, no retained double excitation."""
    opt = dict(kind='ee', core=((0, 2), (0,)), frozen=((1, 3, 4), (1, 2, 3)), fit=True)
    a = solver(mf, gpu=True, **opt)
    r = uadc_grad.kernel(a, root_tol=1.e-8)
    assert len(a.configuration_indices) == 7
    assert_allclose(r.reference_energy, mf.e_tot, atol=1.e-11, rtol=0.)
    assert_allclose(r.reference_dm1, mf.make_rdm1(), atol=1.e-9)
    assert_allclose(r.reference_gradient, mf.nuc_grad_method().kernel(), atol=1.e-8)
    _, motion, _ = probes(mf.mol)
    g = directional(mf.mol, [opt], motion=motion)
    assert_allclose(np.vdot(motion, r.gradient), g[0, 0], atol=2.e-7, rtol=0.)


def test_formyl_second_core():
    """HCO, oxygen 1s frozen, carbon 1s selected. Native PySCF prefix after freezing."""
    from pyscf import gto, scf
    from benchmarks.adc_df import ao_fit, fitted_reference
    from benchmarks.radc_grad import central

    mol = gto.M(atom='C 0 0 0; O 0 0 1.17; H 1.02 .08 -.49', spin=1, basis='6-31g', verbose=0)
    opt = dict(kind='ip', core=((1,), (1,)), frozen=((0,), (0,)))
    _, motion, op = probes(mol)

    def uhf(geom, potential=None):
        mf = scf.UHF(geom)
        if potential is not None:
            h = mf.get_hcore()+potential
            mf.get_hcore = lambda *args, **kwargs: h
        mf.run(diis_space=16, direct_scf=False, conv_tol=1.e-12, conv_tol_grad=2.e-9,
               max_cycle=160)
        assert mf.converged
        return mf

    def energy(geom, potential=None):
        mf = uhf(geom, potential)
        a = solver(fitted_reference(mf, ao_fit(geom)), **opt)
        return mf.e_tot+a.e_corr+a._adc_es.E[0]

    r = uadc_grad.kernel(solver(uhf(mol), gpu=True, fit=True, **opt))
    assert_allclose(r.energy, energy(mol), atol=1.e-9, rtol=0.)

    def moved(h):
        return energy(mol.set_geom_(mol.atom_coords()+h*motion, unit='Bohr', inplace=False))

    assert_allclose(np.vdot(motion, r.gradient), central(moved, 1.e-3), atol=3.e-7, rtol=0.)
    assert_allclose(np.vdot(op, r.dm1), central(lambda h: energy(mol, h*op), 1.e-3),
                    atol=3.e-7, rtol=0.)
