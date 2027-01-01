"""Independent checks of the variational Coulomb fit and incremental ESP."""
import numpy as np
from pyscf import df, gto, scf
import pytest

from benchmarks import moist_ri_orca as ref
from electrolites import moist, moist_hessian, moist_ri, pressure


def system(name='cpcm'):
    mf = ref.reference(ref.CASES[name])
    mf.kernel()
    assert mf.converged
    return mf.mol, np.asarray(mf.make_rdm1())


def solvent(mol, name='cpcm', **kw):
    cfg = ref.settings(ref.CASES[name])
    cfg.update(esp='ri', ri_auxbasis=ref.AUX)
    cfg.update(kw)
    return moist.Continuum(mol, **cfg)


def shifted(mol, t):
    return mol.set_geom_(mol.atom_coords()+t*ref.iso._direction(), unit='Bohr', inplace=False)


def test_full_density_unpacked_map():
    """No triangular packing, Cholesky or fitted transpose in the oracle."""
    mol, dm = system()
    s = solvent(mol, 'iefpcm')
    energy, fock = s.kernel(dm)
    aux = df.addons.make_auxmol(mol, ref.AUX)
    assert aux.nao == 71
    x = s.surface['grid_coords']
    b = df.incore.aux_e2(mol, aux, intor='int3c2e', aosym='s1')
    g = gto.intor_cross('int2c2e', aux, gto.fakemol_for_charges(x, expnt=1.e16))
    c = np.einsum('ijp,pg->ijg', b, np.linalg.solve(aux.intor('int2c2e'), g))
    nuclear = (mol.atom_charges() / np.linalg.norm(
        x[:, None]-mol.atom_coords(), axis=2)).sum(axis=1)
    v = nuclear-np.einsum('ijg,ij->g', c, dm)
    q = s._matrix @ v
    assert abs(energy-.5*v@q) < 1.e-12
    np.testing.assert_allclose(fock, -np.einsum('ijg,g->ij', c, q), rtol=0., atol=1.e-12)
    assert abs(q-s.charges(dm)).max() > 1.e-8
    assert abs(moist_ri._exact(s)._solute(dm)[0]-v).max() > 1.e-3
    # Arbitrary real density perturbations exercise both triangles.
    batch = np.random.default_rng(217).normal(size=(3, *dm.shape))
    v1 = -np.einsum('ijg,bij->bg', c, batch)
    expected = -np.einsum('ijg,gb->bij', c, s._matrix @ v1.T)
    np.testing.assert_allclose(s._B_dot_x(batch), expected, atol=2.e-11, rtol=0.)


@pytest.mark.parametrize('name', ['cpcm', 'cosmo', 'ssvpe', 'iefpcm', 'lpb',
                                  'cpcm-iswig', 'iefpcm-iswig'])
def test_nuclear_and_density_derivatives(name):
    mol, dm = system()
    s = solvent(mol, name)
    _, f = s.kernel(dm)
    d = np.random.default_rng(669).normal(size=dm.shape)
    d = .01*(d+d.T)
    h = .00005
    e1, f1 = s.kernel(dm+h*d)
    e2, f2 = s.kernel(dm-h*d)
    assert abs((e1-e2)/(2*h)-(f*d).sum()) < 1.e-9
    np.testing.assert_allclose((f1-f2)/(2*h), s._B_dot_x(d), atol=1.e-9, rtol=0.)
    g = s.grad(dm)
    assert abs(g.sum(axis=0)).max() < 1.e-10
    pred = (g*ref.iso._direction()).sum()
    energies = [solvent(shifted(mol, t), name).kernel(dm)[0] for t in (h, -h)]
    assert abs((energies[0]-energies[1])/(2*h)-pred) < 3.e-8
    # Force multiple shell blocks and grid blocks at the same fixed field.
    s.max_memory = .05
    np.testing.assert_allclose(s.grad(dm), g, atol=1.e-12, rtol=0.)


def test_matrix_free_and_rebuild():
    mol, dm = system()
    s = solvent(mol, 'iefpcm-iswig', lebedev_order=7, solver='iterative',
                storage='matrix_free', solver_tol=1.e-12, solver_block_size=20)
    for t in (0., .04):
        m = shifted(mol, t)
        s.reset(m)
        assert s._ri_fit is s.model is None
        baseline = solvent(m, 'iefpcm-iswig', lebedev_order=7)
        e, f = s.kernel(dm)
        e0, f0 = baseline.kernel(dm)
        assert abs(e-e0) < 1.e-10
        np.testing.assert_allclose(f, f0, rtol=0., atol=1.e-10)
        np.testing.assert_allclose(s.grad(dm), baseline.grad(dm), rtol=0., atol=1.e-10)
        assert s.solver_info['transpose_solves'] > 0
        assert moist.Continuum(m, **s.settings()).settings() == s.settings()


def relaxed(name, t=0., gpu=False, load=False):
    case = ref.CASES[name]
    mf = ref.reference(case, gpu)
    if t:
        mf.reset(shifted(mf.mol, t))
    mf = moist.attach(mf, esp='ri', **ref.settings(case))
    if load:
        mf = pressure.attach(mf, pv=2.)
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize('name,load', [('cpcm', False), ('nh2', False), ('iefpcm', True)])
def test_relaxed_gradient(name, load):
    mf = relaxed(name, load=load)
    g = mf.nuc_grad_method().kernel()
    assert abs(g.sum(axis=0)).max() < 1.e-9
    h = .0001
    e1, e2 = [relaxed(name, t, load=load).e_tot for t in (h, -h)]
    assert abs((e1-e2)/(2*h)-(g*ref.iso._direction()).sum()) < 2.e-8
    assert mf.with_solvent.ri_auxbasis == mf.with_df.auxbasis
    if name == 'cpcm':
        assert abs(mf.e_tot+75.9712780325) < 1.e-8


def test_incremental_linear_term_and_reference():
    mol, d0 = system()
    s = solvent(mol, 'iefpcm')
    seq = moist_ri._Incremental(s, 20)
    e0, f0 = seq.evaluate(s, d0)
    e1, f1 = seq.exact.kernel(d0)
    assert abs(e0-e1) < 1.e-13
    np.testing.assert_allclose(f0, f1, atol=1.e-12, rtol=0.)
    d = d0+.001*np.eye(mol.nao)
    _, f = seq.evaluate(s, d)
    missing = f0-s._fock(seq.q0[None])[0]
    direction = missing/np.linalg.norm(missing)
    h = 1.e-5
    a, b = [seq.evaluate(s, d+x*direction, advance=False)[0] for x in (h, -h)]
    delta = float((f*direction).sum())-(a-b)/(2*h)
    assert delta > 1.e-5
    assert abs(delta-(missing*direction).sum()) < 1.e-9
    assert seq.rebuilds == [1] and seq.updates == 2


def test_rebuild_history():
    mf = ref.reference(ref.CASES['cpcm'])
    dm = system()[1]
    keep = dm.copy()
    out = moist_ri.orca_report(mf, dm, gradient=False, **ref.settings(ref.CASES['cpcm']))
    assert out['reset_frequency'] == 20 and out['updates'] > 1
    assert out['rebuilds'] == tuple(range(1, out['updates']+1, 20))
    assert 'reported_gradient' not in out
    np.testing.assert_array_equal(dm, keep)
    assert not hasattr(mf, 'with_solvent') and mf.mo_coeff is None


@pytest.mark.parametrize('kw', [
    dict(method='DPCM'), dict(method='DPCM-ORIGINAL'),
    dict(method='SLIC', slic=moist.SLIC_WATER),
    dict(method='NLE', eps_inf=1.7, correlation_length=11.),
    dict(cavity='ISODENSITY'), dict(radii=lambda m: None)])
def test_excluded_models(kw):
    mol = ref.iso._geometry('cpcm')
    with pytest.raises(NotImplementedError, match='fixed-radius'):
        moist.Continuum(mol, esp='ri', ri_auxbasis=ref.AUX, **kw)


def test_fitting_contract():
    mf = ref.reference(ref.CASES['cpcm'])
    mol = mf.mol
    with pytest.raises(ValueError, match='ESP ri requires'):
        moist.Continuum(mol, esp='ri')
    with pytest.raises(ValueError, match='esp accepts'):
        moist.Continuum(mol, esp='approx')
    with pytest.raises(ValueError, match='belongs to'):
        moist.Continuum(mol, ri_auxbasis=ref.AUX)
    with pytest.raises(ValueError, match='share'):
        moist.attach(mf, esp='ri', ri_auxbasis='weigend')
    with pytest.raises(ValueError, match='specify'):
        empty = scf.RHF(mol).density_fit(only_dfj=True)
        empty.with_df.auxbasis = None
        moist.attach(empty, esp='ri')
    for gas in (scf.RHF(mol), scf.RHF(mol).density_fit(auxbasis=ref.AUX)):
        with pytest.raises(ValueError, match='only_dfj=True'):
            moist.attach(gas, esp='ri')
    rohf = scf.ROHF(ref.iso._geometry('nh2')).density_fit(auxbasis=ref.AUX, only_dfj=True)
    with pytest.raises(NotImplementedError, match='restricted'):
        moist.attach(rohf, esp='ri')
    wet = moist.attach(mf, esp='ri', cavity='ISWIG', lebedev_order=7)
    with pytest.raises(NotImplementedError, match='GOSTSHYP'):
        pressure.attach(wet, gostshyp=1.)
    with pytest.raises(NotImplementedError, match='Hessians'):
        moist_hessian.fixed_derivatives(np.eye(mol.nao), solvent=wet.with_solvent)
    wet.with_solvent.max_memory = .1
    with pytest.raises(MemoryError, match='in-core fit'):
        wet.with_solvent.build()


@pytest.mark.parametrize('frequency', [True, 1., 0, -1, np.bool_(False)])
def test_invalid_reset(frequency):
    with pytest.raises(ValueError, match='positive integer'):
        moist_ri.orca_report(None, None, reset_frequency=frequency)


def test_report_guards():
    mf = ref.reference(ref.CASES['cpcm'])
    d = np.eye(mf.mol.nao)
    with pytest.raises(ValueError, match='gradient'):
        moist_ri.orca_report(mf, d, gradient=1)
    with pytest.raises(ValueError, match='determines'):
        moist_ri.orca_report(mf, d, esp='ri')
    with pytest.raises(ValueError, match='explicit'):
        moist_ri.orca_report(mf, None)
    with pytest.raises(ValueError, match='dimensions'):
        moist_ri.orca_report(mf, np.stack((d, d)))
    with pytest.raises(NotImplementedError, match='real'):
        moist_ri.orca_report(mf, d.astype(complex))
    with pytest.raises(ValueError, match='finite'):
        moist_ri.orca_report(mf, d*np.nan)
    with pytest.raises(ValueError, match='symmetric'):
        moist_ri.orca_report(mf, d+np.eye(len(d), k=1))
    mf.direct_scf = False
    with pytest.raises(ValueError, match='direct SCF'):
        moist_ri.orca_report(mf, d)
    mf.direct_scf = True
    mf.max_cycle = 0
    with pytest.raises(ValueError, match='iterative'):
        moist_ri.orca_report(mf, d)
    mf.max_cycle = 1
    with pytest.raises(RuntimeError, match='SCF did not converge'):
        moist_ri.orca_report(mf, d, cavity='ISWIG', lebedev_order=7)


def kohn_sham(name, t=0., gpu=False):
    from pyscf import dft
    mol = shifted(ref.iso._geometry(name), t)
    mf = dft.UKS(mol) if mol.spin else dft.RKS(mol)
    if gpu:
        mf = mf.to_gpu()
    mf = mf.density_fit(auxbasis=ref.AUX, only_dfj=True)
    mf.xc = 'PBE0'
    mf.grids.atom_grid = (35, 110)
    mf.grids.prune = None
    mf.conv_tol = 1.e-12
    mf.conv_tol_grad = 1.e-8
    mf = moist.attach(mf, 'IEF-PCM', esp='ri', cavity='ISWIG', lebedev_order=11)
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize('name', ['cpcm', 'nh2'])
def test_hybrid_with_grid_response(name):
    mf = kohn_sham(name)
    driver = mf.nuc_grad_method()
    driver.grid_response = True
    g = driver.kernel()
    h = 1.e-4
    a, b = [kohn_sham(name, t).e_tot for t in (h, -h)]
    assert abs((a-b)/(2*h)-(g*ref.iso._direction()).sum()) < 2.e-7


def test_cartesian_fit():
    mol = ref.iso._geometry('cpcm')
    mol.cart = True
    dm = scf.RHF(mol).run().make_rdm1()
    s = solvent(mol, 'cpcm-iswig')
    g = s.grad(dm)
    h = 5.e-5
    a, b = [solvent(shifted(mol, t), 'cpcm-iswig').kernel(dm)[0] for t in (h, -h)]
    assert abs((a-b)/(2*h)-(g*ref.iso._direction()).sum()) < 3.e-8


def test_reset_during_final_orbital_check():
    """Force a final check to encounter an exact rebuild on call five."""
    mf = ref.reference(ref.CASES['cpcm'])
    start = system()[1]
    calls = []

    def convergence(env):
        calls.append(env['cycle'])
        if len(calls) < 5:
            return len(calls) == 3
        return (abs(env['e_tot']-env['last_hf_e']) < 1.e-11
                and env['norm_gorb'] < 1.e-7)

    mf.check_convergence = convergence
    mf.max_cycle = 90
    out = moist_ri.orca_report(mf, start, reset_frequency=4, gradient=False,
                               **ref.settings(ref.CASES['cpcm']))
    assert calls[:5] == [0, 1, 2, 2, 0]
    assert 4 < out['updates'] < 90
    assert out['rebuilds'] == tuple(range(1, out['updates']+1, 4))
    assert mf.max_cycle == 90


def test_geometry_scanner_keeps_parent_fit():
    wet = relaxed('cpcm')
    parent = wet.with_solvent._ri_fit
    scanner = wet.nuc_grad_method().as_scanner()
    energy, grad = scanner(shifted(wet.mol, .007))
    reference = relaxed('cpcm', .007)
    assert abs(energy-reference.e_tot) < 1.e-9
    np.testing.assert_allclose(grad, reference.nuc_grad_method().kernel(), atol=2.e-8, rtol=0.)
    assert scanner.base.with_df is not wet.with_df
    assert wet.with_df.mol is wet.mol
    assert wet.with_solvent._ri_fit is parent
    np.testing.assert_allclose(parent.aux.atom_coords(), wet.mol.atom_coords(), atol=1.e-12)


def test_gsolv_uses_separate_gas_and_solution_fits():
    case = ref.CASES['cpcm']
    source = ref.reference(case)
    report = moist.gsolv(source, esp='ri', **ref.settings(case))
    gas, wet = report['gas'], report['solution']
    assert len({id(obj.with_df) for obj in (source, gas, wet)}) == 3
    assert abs(report['e_solution']+75.9712780325) < 1.e-8
    assert abs(report['dgsolv']-report['polarization']-report['model']) < 1.e-12
    wet.reset(shifted(wet.mol, .02))
    assert gas.with_df.mol is source.with_df.mol is source.mol
    assert wet.with_df.mol is wet.mol
