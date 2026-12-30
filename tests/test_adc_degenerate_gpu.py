"""A100 derivative matrices, state frame alignment and CVS-EE controls."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.adc_degenerate import Model, ORIGIN, first_group, molecule, probe
from benchmarks.adc_df import ao_fit
from electrolites import adc_degenerate as deg, radc_grad, uadc_grad
from electrolites._population import host

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.mark.parametrize('name', ['NH3', 'CH3'])
@pytest.mark.parametrize('sector', ['ip', 'ea', 'ee', 'cvs-ip'])
@pytest.mark.parametrize('fit', [False, True])
def test_matrices(name, sector, fit):
    model = Model(name, sector, fit, frozen=(1,) if sector == 'cvs-ip' else (0, 1))
    mol = molecule(name)
    mf = model.reference(mol)[0]
    cpu = model.solve(mf)
    ids = first_group(cpu._adc_es.E)
    x = deg.kernel(cpu, ids, origin=ORIGIN)
    a = model.solve(mf, gpu=True)
    saved = host(a._adc_es.U).copy()
    y = deg.kernel(a, ids, origin=ORIGIN)
    assert y.centroid.backend == 'gpu' and y.centroid.correlation_fitted == fit
    assert_allclose(x.energy, y.energy, atol=1.e-9, rtol=0.)
    # Compare all off-diagonals in the same physical root frame.
    q = x.left @ y.right.T
    assert_allclose(q.T @ q, np.eye(len(ids)), atol=1.e-9)
    for key in ('gradient_matrix', 'relative_gradient_matrix', 'dipole_matrix',
                'relative_dipole_matrix', 'dm1_matrix', 'difference_dm1_matrix'):
        rotated = np.einsum('ia,ij...,jb->ab...', q, getattr(x, key), q)
        assert_allclose(getattr(y, key), rotated, atol=2.e-8, rtol=0.)
    d, f, v = probe(mol)
    assert_allclose(x.slopes(d, field=f, potential=v), y.slopes(d, field=f, potential=v),
                    atol=2.e-8, rtol=0.)
    assert np.array_equal(host(a._adc_es.U), saved)


@pytest.mark.parametrize('name', ['NH3', 'CH3'])
@pytest.mark.parametrize('fit', [False, True])
def test_cvs_ee(name, fit):
    model = Model(name, 'cvs-ee', fit, frozen=(1,))
    mol = molecule(name)
    mf = model.reference(mol)[0]
    energy, roots = model.independent(mf, ao_fit(mol) if fit else None)
    ids = first_group(roots)
    a = model.solve(mf, gpu=True)
    r = deg.kernel(a, ids, origin=ORIGIN)
    assert_allclose(r.energy, energy+roots[list(ids)], atol=1.e-9, rtol=0.)
    d, f, v = probe(mol)
    target = model.derivative(mf, r, d, f, v, step=3.e-4)
    assert_allclose(r.directional_matrix(d, field=f, potential=v), target[0],
                    atol=3.e-8, rtol=0.)
    assert_allclose(r.slopes(d, field=f, potential=v), target[2].diagonal(),
                    atol=3.e-8, rtol=0.)
    other = deg.kernel(a, ids, reference='all-active', origin=ORIGIN)
    assert abs(other.energy-r.energy) > 1.e-6 and other.omega == r.omega
    for key in ('relative_gradient_matrix', 'relative_dipole_matrix', 'difference_dm1_matrix'):
        assert_allclose(getattr(r, key), getattr(other, key), atol=5.e-9, rtol=0.)
    grad = uadc_grad if model.uhf else radc_grad
    mean = grad.kernel(a, ids[0], group_degenerate=True, reference='all-active', origin=ORIGIN)
    assert_allclose(other.mean_gradient, mean.gradient, atol=5.e-9, rtol=0.)
    assert_allclose(other.mean_dm1, mean.dm1, atol=5.e-9, rtol=0.)


@pytest.mark.parametrize('name', ['NH3', 'CH3'])
def test_fit_path(name, monkeypatch):
    from electrolites import _charged_host, dfmp2_grad
    model = Model(name, 'ip', True, (0, 1))
    mf = model.reference(molecule(name))[0]
    a = model.solve(mf, gpu=True)
    ids = first_group(host(a._adc_es.E))
    assert len(ids) == 2
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected host ERI derivative')

    def check(fn, arg):
        def run(*args, **kwargs):
            assert isinstance(args[arg], cp.ndarray)
            calls.append(fn.__name__)
            return fn(*args, **kwargs)
        return run

    monkeypatch.setattr(_charged_host, '_derivative', forbidden)
    monkeypatch.setattr(dfmp2_grad, '_pcg', check(dfmp2_grad._pcg, 1))
    monkeypatch.setattr(dfmp2_grad, 'nonsep_grad', check(dfmp2_grad.nonsep_grad, 4))
    x = deg.kernel(a, ids)
    # MP2 reference, two basis vectors and one normalized sum.
    assert calls.count('_pcg') == 4
    assert calls.count('nonsep_grad') == (8 if model.uhf else 4)
    calls.clear()
    q = np.array([[.6, .8], [-.8, .6]])
    y = deg.kernel(a, ids, gradient=False, basis=q)
    assert calls == ['_pcg']*4
    assert_allclose(y.dm1_matrix, np.einsum('ia,ij...,jb->ab...', q, x.dm1_matrix, q),
                    atol=4.e-9, rtol=0.)
    with pytest.raises(RuntimeError, match='converge'):
        if model.uhf:
            a.conv[ids[0]] = False
        else:
            a._adc_es.conv[ids[0]] = False
        deg.kernel(a, ids)


@pytest.mark.parametrize('name', ['NH3', 'CH3'])
@pytest.mark.parametrize('fit', [False, True])
def test_separate_jk_fit(name, fit):
    """Use a JK fit in every SCF, with either choice of post-SCF ERIs."""
    from benchmarks.radc_grad import central

    model = Model(name, 'ip', fit, (0, 1))
    mol = molecule(name)
    mf = model.reference(mol, jk=True)[0]
    a = model.solve(mf, gpu=True, nroots=6)
    ids = (1, 2)
    result = deg.kernel(a, ids, origin=ORIGIN)
    assert result.centroid.reference_fitted and result.centroid.correlation_fitted == fit
    d, f, op = probe(mol)

    def displaced(h):
        geom = mol.set_geom_(mol.atom_coords()+h*d, unit='Bohr', inplace=False)
        ref, shift = model.reference(geom, field=h*f, potential=h*op, jk=True)
        base, roots = model.independent(ref, ao_fit(geom) if fit else None, nroots=4)
        w = roots[list(ids if h > 0 else ids[::-1])]
        assert np.ptp(w) > 1.e-6
        return np.stack([base+shift+w, w])

    target = central(displaced, 3.e-4)
    for block, relative in zip(target, (False, True)):
        pred = result.slopes(d, field=f, potential=op, relative=relative)
        assert_allclose(pred, block, atol=5.e-8, rtol=0.)
