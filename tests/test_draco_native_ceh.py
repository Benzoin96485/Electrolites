"""Native CEH-v2 charges, orbital response and coupled DRACO derivatives."""
from io import BytesIO
import json
import os
import re
import tarfile

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data.elements import charge as nuclear_charge
from scipy.spatial.transform import Rotation

from benchmarks import draco_native_ceh as controls
from benchmarks import draco_compare, draco_native_orca, draco_open_ceh
from benchmarks.draco_hessian import EXAMPLE, RADICAL, WATER, _values
from electrolites import ceh, draco, draco_data, draco_hessian, gfn_data, moist, moist_electric


@pytest.fixture(scope='module')
def table():
    archive = gfn_data.archive_path()
    if not archive.is_file() and not os.getenv('ELECTROLITES_TBLITE_DATA'):
        pytest.skip('optional tblite 0.8.0 archive')
    return archive


@pytest.fixture(scope='module')
def upstream(table):
    """Read numerical GP3 controls from the verified upstream test suite."""
    with tarfile.open(fileobj=BytesIO(gfn_data._verified(table.read_bytes())), mode='r:gz') as tar:
        return [tar.extractfile(gfn_data._ROOT+name).read().decode() for name in
                ('subprojects/mstore/src/mstore/mb16_43.f90', 'test/unit/test_ceh.f90')]


@pytest.mark.parametrize('label', ['H2', 'LiH', 'SiH4', 'mb01', 'mb02', 'mb03', 'mb04'])
def test_upstream(upstream, label):
    xyz, tests = upstream
    block = xyz.split('subroutine '+label.replace('mb', 'mindless')+'(self)')[1].split(
        'end subroutine')[0]
    z = [nuclear_charge(sym) for sym in re.findall(r'"([A-Za-z]+)"', block)]
    x = gfn_data._numbers(block).reshape(len(z), 3)
    ref = tests.split('subroutine test_q_'+label.lower()+'(error)')[1].split('end subroutine')[0]
    q = ceh.charges(z, x, spin=sum(z) % 2)[0]
    np.testing.assert_allclose(q, gfn_data._numbers(ref), atol=1.5e-6, rtol=0.)


def test_reference_inputs():
    data = json.loads(controls.REFERENCE.read_text())
    assert len(data['cases']) == 100
    for name, z, x, q, spin in controls.cases():
        row = data['cases'][name]
        np.testing.assert_array_equal(z, row['z'])
        np.testing.assert_allclose(x, row['x'], atol=1.e-10, rtol=0.)
        assert row['spin'] == spin and row['charge'] == q
        points = np.asarray(row['q'])
        assert points.shape == (len(controls.OFFSETS), len(z))
        np.testing.assert_allclose(points.sum(1), q, atol=1.e-10, rtol=0.)


def test_reference_charges_and_stencils(table):
    for name, row in controls.replay().items():
        assert row['charges'] < 5.e-9, (name, row)
        for key in ('spin', 'adjoint', 'symmetry', 'total', 'translation'):
            assert row[key] < 2.e-10, (name, row)
        assert row['slope1'] < 5.e-8, (name, row)
        assert row['curvature1'] < 1.e-5, (name, row)
        assert row['slope2'] < 5.e-8, (name, row)
        assert row['curvature2'] < 5.e-6, (name, row)


@pytest.mark.parametrize('name', ['nh2', 'nh24', 'waterion', 'ch3iminus', 'no', 'o2minus',
                                  'cnminus', 'socl', 'fecl2', 'z59', 'z74'])
def test_independent_adjoint_and_rotation(table, name):
    _, z, x, q, spin = next(row for row in controls.cases() if row[0] == name)
    n = len(z)
    charge, jac, hess = ceh.derivatives(z, x, q, spin=spin)
    u = np.random.default_rng(2027).normal(size=x.shape)
    u /= np.linalg.norm(u)

    def adjoints(t):
        pullback = ceh.charges(z, x+t*u, q, spin=spin)[1]
        return np.array([pullback(v).ravel() for v in np.eye(n)])

    h = .0002
    fd = (adjoints(-2*h)-8*adjoints(-h)+8*adjoints(h)-adjoints(2*h))/(12*h)
    np.testing.assert_allclose(fd, hess@u.ravel(), atol=2.e-8, rtol=0.)
    rot = Rotation.from_rotvec([-.3, 1.2, -.54]).as_matrix()
    q1, j1, h1 = ceh.derivatives(z, x@rot.T+[.1, 2., -4.1], q, spin=spin)
    r = np.kron(np.eye(n), rot)
    np.testing.assert_allclose(q1, charge, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(j1, jac@r.T, atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(h1, r@hess@r.T, atol=2.e-9, rtol=0.)


def test_guards_and_missing_data(tmp_path, monkeypatch):
    x = [[0., 0., 0.]]
    with pytest.raises(ValueError, match='1 to 86'):
        ceh.charges([87], x, spin=1)
    with pytest.raises(ValueError, match='integer'):
        ceh.charges([6], x, charge=.5)
    with pytest.raises(ValueError, match='even'):
        ceh.charges([1], x)
    with pytest.raises(NotImplementedError, match='f-in-core'):
        ceh.charges([58], x, spin=2)
    with pytest.raises(ValueError, match='executable'):
        draco.Draco.from_archive('water', 'cpcm', charges='native-ceh', xtb='xtb')
    monkeypatch.setenv('ELECTROLITES_TBLITE_DATA', str(tmp_path/'absent.tar.gz'))
    with pytest.raises(FileNotFoundError, match='CEH'):
        ceh.charges([1], x, spin=1)


@pytest.mark.parametrize('charge', [-1, 0, 1])
def test_atomic_limits(table, charge):
    x = [[0., 0., 0.]]
    spin = int(charge == 0)
    q, jac, hess = ceh.derivatives([1], x, charge, spin=spin)
    np.testing.assert_allclose(q, [charge], atol=2.e-15, rtol=0.)
    assert not jac.any() and not hess.any()
    pull = ceh.charges([1], x, charge, spin=spin)[1]
    with pytest.raises(ValueError, match='one finite'):
        pull([np.nan])


def _build(mol, gpu=False):
    mf = scf.HF(mol)
    if gpu:
        mf = mf.to_gpu()
    radii = draco.Draco(EXAMPLE, acidity=.1, charges=ceh.charges)
    model = 'COSMO' if mol.spin else 'C-PCM'
    mf = moist.attach(mf, model, radii=radii, cavity='ISWIG', lebedev_order=11,
                      point_potential=not mol.spin)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=300)
    assert mf.converged
    return mf


@pytest.mark.parametrize('spin', [0, 1])
def test_nuclear_and_raman(table, spin):
    mol = gto.M(atom=RADICAL if spin else WATER, basis='sto-3g', spin=spin, verbose=0)
    mf = _build(mol)
    result = draco_hessian.vibrational(mf)
    raman = moist_electric.raman_response(mf)
    assert result['stencil_evaluations'] == raman['stencil_evaluations'] == 0
    assert result['response_residual'] < 1.e-8 and result['electrostatic_check'] < 1.e-9
    assert abs(raman['radius_response']).max() > 1.e-4
    np.testing.assert_allclose(result['hessian'], mf.Hessian().kernel(), atol=2.e-8, rtol=0.)
    u = np.random.default_rng(72).normal(size=(mol.natm, 3))
    u /= np.linalg.norm(u)
    step = .002

    def value(k):
        other = mol.set_geom_(mol.atom_coords()+k*step*u, unit='Bohr', inplace=False)
        wet = _build(other)
        return np.r_[_values(wet), moist_electric.polarizability(wet).ravel()]

    p, m, pp, mm = (value(k) for k in (1, -1, 2, -2))
    fd = (8*(p-m)-pp+mm)/(12*step)
    hv = np.einsum('abxy,by->ax', result['hessian'], u)
    curvature = (16*(p[0]+m[0])-pp[0]-mm[0]-30*float(mf.energy_tot()))/(12*step**2)
    assert abs(curvature-(u*hv).sum()) < 2.e-6
    predicted = np.r_[(result['gradient']*u).sum(), hv.ravel(),
                      np.einsum('ax,axy->y', u, result['dipole_derivative']),
                      np.einsum('ax,axij->ij', u, raman['derivative']).ravel()]
    np.testing.assert_allclose(fd, predicted, atol=2.e-6, rtol=0.)


@pytest.mark.parametrize('spin', [0, 1])
def test_gpu(table, spin):
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs a GPU')
    mol = gto.M(atom=RADICAL if spin else WATER, basis='sto-3g', spin=spin, verbose=0)
    cpu, gpu = (_build(mol, use_gpu) for use_gpu in (False, True))
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    for compute, keys in [(draco_hessian.analyze, ('gradient', 'hessian', 'dipole_derivative')),
                          (moist_electric.raman_response, ('derivative', 'radius_jacobian',
                                                           'radius_response', 'polarizability'))]:
        reference, tested = compute(cpu), compute(gpu)
        assert tested['stencil_evaluations'] == 0
        if compute is moist_electric.raman_response:
            assert tested['backend'] == 'gpu'
        for key in keys:
            np.testing.assert_allclose(tested[key], reference[key], atol=2.e-6, rtol=0.)


@pytest.fixture(scope='module')
def orca():
    return json.loads(draco_native_orca.REFERENCE.read_text())


@pytest.fixture(scope='module')
def fitted(table):
    path = draco_data.archive_path()
    if not path.is_file() and not os.getenv('ELECTROLITES_DRACO_DATA'):
        pytest.skip('optional DRACO v1.0.0 data')
    return path


def test_orca_inputs(orca):
    assert orca['program'] == 'ORCA 7.0.0'
    assert len(orca['cases']) == 22
    for name, spec in draco_open_ceh.cases():
        case = orca['cases'][name]
        assert all(case[k] == v for k, v in spec.items())
        if spec['name'] in draco_native_orca.STENCIL:
            assert {int(k) for k in case['stencil']} == {-4, -2, -1, 1, 2, 4}
            assert min(state['overlap'] for state in case['stencil'].values()) > .99
            np.testing.assert_allclose(np.linalg.norm(case['direction']), 1., atol=1.e-14)


def test_fitted_orca_charges_radii(orca, fitted):
    """All 22 central and 48 displaced ORCA charge files and cavities."""
    for case in orca['cases'].values():
        mol = draco_compare.molecule(case)
        z = np.array([nuclear_charge(e) for e in mol.elements])
        provider = draco.Draco.from_archive(case['solvent'], case['model'], data=fitted,
                                            charges='native-ceh')
        assert provider.charges is ceh.charges
        for index, row in {'0': case, **case.get('stencil', {})}.items():
            delta = int(index)*orca['step']*np.array(case.get('direction', 0.))
            x = mol.atom_coords()+delta
            q = ceh.charges(z, x, mol.charge, spin=mol.spin)[0]
            r = provider.evaluate(z, x, mol.charge, spin=mol.spin)[0]
            np.testing.assert_allclose(q, row['ceh'], atol=5.5e-9, rtol=0.)
            np.testing.assert_allclose(r, row['radii'], atol=4.e-8, rtol=0.)


@pytest.mark.parametrize('name', draco_native_orca.STENCIL)
@pytest.mark.parametrize('folder', ['orca', 'orca_smd'])
def test_fitted_orca_derivatives(orca, fitted, name, folder):
    case = orca['cases'][folder+'/'+name]
    row = draco_native_orca.check(case, orca['step'])
    assert row['points'] == 0 and row['overlap'] > .999
    assert abs(row['energy']) < 3.e-8 and abs(row['dielectric']) < 3.e-8
    assert abs(row['cds']) < 2.e-9
    assert row['check'] < 1.e-9 and row['residual'] < 1.e-8
    assert row['evaluations'] == (36 if case['model'] == 'smd' else 0)
    # The small O radius in the water cation amplifies the rounding
    # of both the CEH and the printed cavity data in the ORCA energies.
    if name == 'waterion':
        assert abs(row['gradient1']) < 5.e-7 and abs(row['gradient2']) < 3.e-6
        assert abs(row['curvature1']) < 7.e-4 and abs(row['curvature2']) < 1.5e-3
    else:
        assert abs(row['gradient1']) < 4.e-8 and abs(row['gradient2']) < 4.e-8
        assert abs(row['curvature1']) < 3.e-5 and abs(row['curvature2']) < 1.e-5


@pytest.mark.parametrize('gap', [0., 1.e-10, 1.e-8, 1.e-7, 1.e-5])
def test_coalescing_orbitals(gap):
    """Independent high precision limit of a Fermi second divided difference."""
    from decimal import Decimal, localcontext
    from scipy.special import expit
    from electrolites._ceh_response import _second_divided

    e = .11+np.array([0., gap, 3*gap])
    f = expit((.1-e)/ceh._KT)
    first = ceh._loewner(e, f, -f*(1-f)/ceh._KT)
    second = _second_divided(e, f, first)
    with localcontext() as ctx:
        ctx.prec = 64
        kt = Decimal(ceh._KT)
        x = [Decimal(v) for v in e]
        w = [1/(1+((v-Decimal(.1))/kt).exp()) for v in x]
        if gap:
            a = (w[0]-w[1])/(x[0]-x[1])
            b = (w[1]-w[2])/(x[1]-x[2])
            expected = (a-b)/(x[0]-x[2])
        else:
            expected = w[0]*(1-w[0])*(1-2*w[0])/(2*kt**2)
    assert abs(second[0, 1, 2]-float(expected)) < 1.e-7
