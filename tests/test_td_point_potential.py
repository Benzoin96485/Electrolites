"""Point solute potentials on an unchanged Gaussian C-PCM surface."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import dft, scf, tdscf
from pyscf.solvent import pcm
from pyscf.solvent.grad import pcm as grad

from benchmarks import td_cpcm as restricted, td_cpcm_orca, utd_cpcm as unrestricted
from benchmarks.triplet_cpcm import solve
from electrolites import excited_population, td_cpcm, tda_hessian, triplet_grad
from electrolites import td_point_potential as point


def water():
    return unrestricted.molecule('water')


def converged(mf):
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    assert mf.converged
    return mf


def roots(td):
    td.run(nstates=3, conv_tol=1.e-8, lindep=1.e-16, max_cycle=150)
    assert np.all(td.converged)
    return td


@pytest.mark.parametrize('surface', ['ISWIG', 'SWIG'])
def test_independent_coulomb_and_surface_derivatives(surface):
    mol = water()
    mf = scf.RHF(mol)
    obj = point.attach(mf, lebedev_order=11, surface_discretization_method=surface).with_solvent
    native = pcm.PCM(mol).set(lebedev_order=11, eps=obj.eps, surface_discretization_method=surface)
    derivatives = []
    for model in (obj, native):
        model.build()
        df, _ = grad.get_dF_dA(model.surface, surface)
        derivatives.append(grad.get_dD_dS(model.surface, df)[1:])
    for key in ('charge_exp', 'grid_coords', 'switch_fun'):
        np.testing.assert_array_equal(obj.surface[key], native.surface[key])
    for key in ('S', 'K', 'R', 'A'):
        np.testing.assert_array_equal(obj._intermediates[key], native._intermediates[key])
    for a, b in zip(*derivatives):
        np.testing.assert_array_equal(a, b)

    # Integrate each 1/r operator separately, without the batched grid routine.
    grid = obj.surface['grid_coords']
    ref = []
    for site in grid:
        with mol.with_rinv_origin(site):
            ref.append(mol.intor_symmetric('int1e_rinv'))
    r = np.linalg.norm(mol.atom_coords()[:, None]-grid, axis=-1)
    np.testing.assert_allclose(obj.v_grids_n, mol.atom_charges() @ (1/r), atol=2.e-13, rtol=0)
    rng = np.random.default_rng(193)
    d = rng.normal(size=(3, mol.nao, mol.nao))
    q = rng.normal(size=(3, len(grid)))
    v = np.einsum('gij,kij->kg', ref, d)
    f = 1.-1./obj.eps
    qs = np.linalg.solve(native._intermediates['K'], f*v.T).T
    # Exercise the multi-block implementation with a small integral budget.
    obj.max_memory = .05
    np.testing.assert_allclose(obj._get_v(d), v, atol=2.e-13, rtol=0)
    np.testing.assert_allclose(obj._get_vmat(q), -np.einsum('gij,kg->kij', ref, q),
                               atol=2.e-13, rtol=0)
    np.testing.assert_allclose(obj._B_dot_x(d), -np.einsum('gij,kg->kij', ref, qs),
                               atol=2.e-12, rtol=0)
    assert np.max(abs(obj._get_v(d)-native._get_v(d))) > 1.e-6
    obj.max_memory = 1.e-5
    with pytest.raises(MemoryError, match='AO point'):
        obj._get_v(d)


def test_interleaved_scf_td_and_gaussian(tmp_path):
    gas = scf.RHF(water())
    gas.chkfile = str(tmp_path/'gas.chk')
    converged(gas)
    snapshot = Path(gas.chkfile).read_bytes()
    e_gas, coeff = gas.e_tot, gas.mo_coeff.copy()
    native = scf.RHF(gas.mol).PCM()
    native.with_solvent.set(lebedev_order=11, eps=80.151, surface_discretization_method="ISWIG")
    converged(native)
    reference = native.with_solvent._intermediates['q'].copy()
    methods = pcm.PCM._get_v, pcm.PCM._get_vmat, pcm.PCM.build
    first = point.attach(gas, lebedev_order=11)
    second = point.attach(gas, lebedev_order=11, eps=5.)
    assert first.chkfile is None and not first.converged and first.mo_coeff is None
    converged(first)
    a = roots(first.TDHF())
    e = a.e.copy()
    g = td_cpcm.kernel(a)
    q = first.with_solvent._intermediates['q'].copy()
    converged(second)
    b = roots(second.TDA(equilibrium_solvation=True))
    s = roots(first.TDA(equilibrium_solvation=True))
    assert b.equilibrium_solvation
    assert b.with_solvent is not second.with_solvent
    assert first.with_solvent is not second.with_solvent
    assert abs(b.e[0]-s.e[0]) > 1.e-6
    assert abs(first.e_tot-native.e_tot) > 1.e-8
    clone = a.copy()
    assert clone._scf is not first and clone.with_solvent is not a.with_solvent
    clone.with_solvent.eps = 2.3
    clone.with_solvent.build()
    with pytest.raises(ValueError, match='recompute'):
        excited_population.densities(clone)
    roots(clone)
    assert abs(clone.e[0]-e[0]) > 1.e-6
    assert a.with_solvent.eps == 1.78 and first.with_solvent.eps == 80.151
    np.testing.assert_array_equal(e, a.e)
    np.testing.assert_allclose(g, td_cpcm.kernel(a), atol=1.e-12, rtol=0)
    np.testing.assert_allclose(q, first.with_solvent._intermediates['q'], atol=1.e-14, rtol=0)
    np.testing.assert_array_equal(reference, native.with_solvent._intermediates['q'])
    np.testing.assert_array_equal(gas.mo_coeff, coeff)
    assert gas.e_tot == e_gas and Path(gas.chkfile).read_bytes() == snapshot
    assert methods == (pcm.PCM._get_v, pcm.PCM._get_vmat, pcm.PCM.build)
    assert td_cpcm.analyze(roots(native.TDHF()))['cpcm']['solute_potential'] == 'gaussian'


def test_reset_copy_and_static_revision():
    mf = converged(point.attach(scf.RHF(water()), lebedev_order=11))
    td = roots(mf.TDA())
    other = td.copy()
    action = td.gen_response(singlet=True)
    ref = td_cpcm.kernel(td)
    new = water()
    xyz = new.atom_coords()
    xyz[1, 0] += .035
    new.set_geom_(xyz, unit='Bohr')
    mf.reset(new)
    assert not mf.converged and mf.mo_coeff is None
    assert mf.with_solvent.surface is None and mf.with_solvent.v_grids_n is None
    assert mf.with_solvent.v is None and mf.with_solvent._intermediates is None
    with pytest.raises(ValueError, match='solve'):
        mf.TDA()
    converged(mf)
    with pytest.raises(ValueError, match='stale'):
        action(np.eye(new.nao))
    for evaluate in (td_cpcm.kernel, excited_population.densities, lambda t: t.gen_response()):
        with pytest.raises(ValueError, match='stale'):
            evaluate(td)
    np.testing.assert_allclose(td_cpcm.kernel(other), ref, atol=1.e-12, rtol=0)
    fresh = converged(point.attach(scf.RHF(new), lebedev_order=11))
    np.testing.assert_allclose(point.scf_gradient(mf), point.scf_gradient(fresh),
                               atol=1.e-10, rtol=0)
    td = roots(mf.TDA())
    np.testing.assert_allclose(td_cpcm.kernel(td), td_cpcm.kernel(roots(fresh.TDA())),
                               atol=1.e-10, rtol=0)
    assert np.max(abs(ref-td_cpcm.kernel(td))) > 1.e-5
    mf.with_solvent.eps = 3.
    with pytest.raises(ValueError, match='stale'):
        mf.kernel()
    mf.with_solvent.build()
    with pytest.raises(ValueError, match='solve'):
        point.scf_gradient(mf)
    with pytest.raises(ValueError, match='solve'):
        td_cpcm.kernel(td)
    converged(mf)
    assert roots(mf.TDHF(True)).with_solvent.eps == 3.


def test_method_guards_and_mixed_drivers():
    td = solve(water(), method='pbe0', tda=True, level=0, point=True)
    mf = td._scf
    other = solve(mf.mol, tda=True)
    np.testing.assert_allclose(triplet_grad.kernel(td), td_cpcm.kernel(td), atol=2.e-10)
    np.testing.assert_allclose(tda_hessian.gradient(td), td_cpcm.kernel(td), atol=2.e-10)
    with pytest.raises(NotImplementedError, match='Tamm-Dancoff'):
        tda_hessian.analyze(solve(mf.mol, point=True))
    with pytest.raises(ValueError, match='without a solvent'):
        point.attach(mf)
    with pytest.raises(ValueError, match='converged point'):
        point.scf_gradient(other._scf)
    for obj in (mf, td, mf.with_solvent, td.with_solvent):
        for call in (obj.to_cpu, obj.to_gpu, obj.nuc_grad_method, obj.Hessian):
            with pytest.raises(NotImplementedError, match='point-potential'):
                call()
    for call in (mf.as_scanner, mf.density_fit, mf.TDHF, mf.to_uhf, td.reset, td.get_ab,
                 td.with_solvent.grad, td.as_scanner, mf.PCM, mf.SMD, mf.gen_response,
                 mf.TDDFTNoHybrid, mf.dRPA):
        with pytest.raises(NotImplementedError):
            call()
    with pytest.raises(ValueError, match='boolean'):
        mf.TDA('false')
    mf.xc = 'pbe'
    with pytest.raises(ValueError, match='solve'):
        mf.TDA()
    mf.xc = 'pbe0'
    td.singlet = True
    with pytest.raises(ValueError, match='recompute'):
        excited_population.densities(td)
    td.singlet = False
    td.equilibrium_solvation = True
    with pytest.raises(ValueError, match='static dielectric'):
        td.gen_response()
    td.equilibrium_solvation = False
    td.with_solvent = other.with_solvent
    with pytest.raises(ValueError, match='mismatched'):
        td.equilibrium_solvation = True
    assert not other.equilibrium_solvation
    with pytest.raises(ValueError, match='same point'):
        td_cpcm.kernel(td)
    with pytest.raises(ValueError, match='mismatched'):
        td.copy()
    other.with_solvent = mf.with_solvent
    with pytest.raises(ValueError, match='matched point'):
        td_cpcm.kernel(other)
    with pytest.raises(ValueError, match='matched point'):
        excited_population.densities(other)
    mf.with_solvent = other._scf.with_solvent
    with pytest.raises(ValueError, match='mismatched'):
        mf.reset()
    assert other._scf.with_solvent.surface is not None
    with pytest.raises(ValueError, match='original model'):
        mf.kernel()


def test_pyscf_td_factories():
    from electrolites import solvent_corr
    mf = converged(point.attach(scf.RHF(water()), lebedev_order=11))
    for driver in (tdscf.TDA, tdscf.TDHF):
        td = roots(driver(mf))
        assert not td.equilibrium_solvation
        assert td_cpcm.analyze(td)['cpcm']['transition_eps'] == 1.78
    with pytest.raises(NotImplementedError, match='point-potential'):
        tdscf.rhf.TDHF(mf).gen_response()
    with pytest.raises(NotImplementedError, match='solvent model'):
        solvent_corr.Field(mf)
    ks = dft.RKS(water(), xc='pbe0')
    ks.grids.level = 0
    td = tdscf.TDDFT(converged(point.attach(ks, lebedev_order=11)))
    assert not td.equilibrium_solvation and td.with_solvent.eps == 1.78


def test_configuration_and_memory():
    mf = scf.RHF(water())
    for kwargs in (dict(eps=.9), dict(eps=np.nan), dict(lebedev_order=2),
                   dict(lebedev_order=True)):
        with pytest.raises(ValueError):
            point.attach(mf, **kwargs)
    with pytest.raises(NotImplementedError):
        point.attach(dft.RKS(mf.mol, xc='wb97x-v'))
    with pytest.raises(NotImplementedError):
        point.attach(mf.density_fit())
    with pytest.raises(NotImplementedError):
        point.attach(mf.x2c())
    with pytest.raises(NotImplementedError, match='conventional'):
        point.attach(mf.set(with_x2c=object()))
    mf.with_x2c = None
    with pytest.raises(NotImplementedError):
        point.attach(mf, surface_discretization_method='unknown')
    gas = dft.RKS(mf.mol, xc='pbe')
    gas.grids.level = 0
    sol = point.attach(gas)
    assert sol.grids is not gas.grids and sol._numint is not gas._numint
    sol.grids.level = 1
    assert gas.grids.level == 0
    sol.with_solvent.frozen = True
    with pytest.raises(NotImplementedError, match='unfrozen'):
        sol.kernel()
    sol.with_solvent.set(frozen=False, method='IEF-PCM')
    with pytest.raises(NotImplementedError, match='unfrozen'):
        sol.kernel()
    model = point.attach(mf, lebedev_order=11)
    model.with_x2c = object()
    with pytest.raises(NotImplementedError, match='conventional'):
        model.kernel()
    model.with_x2c = None
    model.max_memory = 1.
    with pytest.raises(MemoryError, match='unscreened'):
        model.kernel()
    converged(model.set(max_memory=100.))
    model.max_memory = .01
    with pytest.raises(MemoryError, match='workspace'):
        point.scf_gradient(model)


@pytest.mark.parametrize('case,options', [
    ('water-hf-s1-opt', dict(optical=True, partitions=True)),
    ('water-pbe0-s1-eq', dict(tda=True, surface='SWIG')),
    ('water-cam-s1-opt', dict(optical=True)),
    ('nh2-uhf-rpa-opt-1', dict(fields='all')),
    ('ch2-pbe0-tda-eq-2', dict(surface='SWIG')),
])
def test_two_steps_ground_excited_and_density(case, options):
    common = dict(point=True, fd='direction', level=0, basis='sto-3g', **options)
    if case.startswith('water'):
        result = restricted.benchmark(case, field=True, **common)
    else:
        result = unrestricted.benchmark(case, **common)
    assert result['cpcm']['solute_potential'] == 'point'
    rows = result['checks']
    assert len(rows) >= 2
    assert min(row['min_overlap'] for row in rows) > .999
    assert max(abs(row['error']) for row in rows) < 2.e-8
    ground, = [row['ground'] for row in rows if 'ground' in row]
    assert abs(ground['error']) < 2.e-8
    assert len(ground['slopes']) == 2 and len(ground['energies']) == 4


def test_water_orca_archive():
    name = 'hf-s1-opt'
    data = json.loads(td_cpcm_orca.ARCHIVE.read_text())['cases'][name]
    row = td_cpcm_orca.compare(name, data, point=True)
    for key in ('energy', 'excitation', 'dipole', 'gradient', 'relaxed_mulliken'):
        assert abs(row[key]) < 1.e-6
