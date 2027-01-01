"""Iterative primal and adjoint boundary equations with and without stored layers."""
import numpy as np
from pyscf import gto, scf
import pytest

from electrolites import moist
from benchmarks.isodensity_hessian import WATER

MODELS = [
    ('C-PCM', {}), ('COSMO', {}), ('DPCM', {}), ('DPCM-ORIGINAL', {}),
    ('IEF-PCM', {}), ('SS(V)PE', {}), ('LPB', {'kappa': .27}),
    ('NLE', {'correlation_length': 11., 'eps_inf': 1.9}),
    ('NLE', {'correlation_length': 11., 'eps_inf': 1.9, 'nle_source': 'mixed'}),
    ('SLIC', {'slic': moist.SLIC_WATER}),
]


def system():
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    dm = scf.RHF(mol).run(conv_tol=1.e-12).make_rdm1()
    return mol, dm


def props(s, dm, *, batch=True):
    """Exercise both density directions and the surface and AO gradients."""
    xp = s._xp
    d = xp.asarray(dm)
    e, v = s.kernel(d)
    q = s.charges(d)
    g = s.grad(d)
    from electrolites._population import host
    out = [float(e), host(v), q, g]
    if batch:
        u = np.random.default_rng(771).normal(size=(2,)+dm.shape)
        x = xp.asarray(.05*(u+u.transpose(0, 2, 1)))
        dv = s._B_dot_x(x)
        assert isinstance(dv, xp.ndarray)
        assert abs(float((dv[0]*x[1]-dv[1]*x[0]).sum())) < 2.e-10
        out.append(host(dv))
    return out


@pytest.mark.parametrize('model,kw', MODELS)
@pytest.mark.parametrize('storage', ['dense', 'matrix_free'])
def test_charge_and_response(model, kw, storage, monkeypatch):
    mol, dm = system()
    options = dict(cavity='ISWIG', lebedev_order=7, **kw)
    ref = moist.Continuum(mol, model, **options)
    target = props(ref, dm)

    def forbid(*args, **kwargs):
        pytest.fail('iterative solvent took the direct factorization or full layer path')

    monkeypatch.setattr(moist, '_lu', forbid)
    if storage == 'matrix_free':
        monkeypatch.setattr(moist, 'operators', forbid)
    s = moist.Continuum(mol, model, solver='iterative', storage=storage,
                        solver_block_size=11, solver_restart=12, solver_tol=1.e-11, **options)
    assert moist.Continuum(mol, **s.settings()).settings() == s.settings()
    for actual, expected in zip(props(s, dm), target):
        np.testing.assert_allclose(actual, expected, atol=3.e-9, rtol=0.)
    stats = s.solver_info
    assert stats['solves'] > 0 and stats['iterations'] > 0
    assert stats['max_relative_residual'] <= s.solver_tol
    if model not in ('C-PCM', 'COSMO'):
        assert stats['transpose_solves'] > 0
    assert not isinstance(s._matrix, np.ndarray)
    if model != 'SLIC':
        n = len(s.surface['area'])
        b = np.random.default_rng(103).normal(size=(n, 2))
        for trans in (0, 1):
            x = s.model.solve(b, trans)
            expected = ref.model.solve(b, trans)
            np.testing.assert_allclose(x, expected, atol=2.e-8, rtol=1.e-9)
    s.reset()
    assert s.model is None and s.solver_info is None


@pytest.mark.parametrize('model', ['DPCM-ORIGINAL', 'NLE', 'SLIC'])
def test_differentiated(model):
    from benchmarks.isodensity_hessian import RADICAL
    mol = gto.M(atom=RADICAL, spin=1, basis='sto-3g', verbose=0)
    dm = scf.UHF(mol).run(conv_tol=1.e-12).make_rdm1()
    opts = next(opt for m, opt in MODELS if m == model)
    opts = dict(opts, solver='iterative', solver_tol=1.e-12, lebedev_order=7)
    s = moist.Continuum(mol, model, **opts)
    s.kernel(dm)
    u = np.random.default_rng(185).normal(size=(mol.natm, 3))
    g = s.grad(dm)
    hess = s.hess(dm)
    h = 1.e-4

    def trial(k):
        other = mol.set_geom_(mol.atom_coords()+k*h*u, unit='Bohr', inplace=False)
        t = moist.Continuum(other, model, **dict(opts, storage='matrix_free'))
        return np.r_[t.kernel(dm)[0], t.grad(dm).ravel()]

    target = np.r_[(g*u).sum(), np.einsum('abxy,by->ax', hess, u).ravel()]
    np.testing.assert_allclose((trial(1)-trial(-1))/(2*h), target, rtol=0., atol=1.e-6)


def test_residual_and_restarts():
    mol, dm = system()
    s = moist.Continuum(mol, solver='gmres', solver_restart=4, solver_block_size=8,
                        solver_tol=1.e-10, cavity='ISWIG', lebedev_order=7)
    s.kernel(dm)
    assert s.solver_info['restarts'] > 0
    n = len(s.surface['area'])
    assert not np.any(s.model.solve(np.zeros(n)))
    with pytest.raises(FloatingPointError, match='nonfinite'):
        s.model.solve(np.full(n, np.inf))
    s = moist.Continuum(mol, solver='iterative', solver_restart=1, solver_maxiter=1,
                        solver_block_size=1, cavity='ISWIG', lebedev_order=7)
    with pytest.raises(RuntimeError, match='relative residual'):
        s.kernel(dm)


@pytest.mark.parametrize('kw', [dict(solver='direct'), dict(storage='matrix_free'),
                                dict(storage='none'), dict(solver_tol=0.), dict(solver_tol=np.nan),
                                dict(solver_restart=0), dict(solver_maxiter=1.5),
                                dict(solver_block_size=False)])
def test_bad_settings(kw):
    with pytest.raises(ValueError):
        moist.Continuum(gto.M(atom='He 0 0 0', verbose=0), **kw)


@pytest.mark.parametrize('model,kw', [
    ('DPCM-ORIGINAL', {}), ('SLIC', {'slic': moist.SLIC_WATER}),
    ('NLE', {'correlation_length': 11., 'eps_inf': 1.9, 'nle_source': 'mixed'}),
])
def test_matrix_free_electric(model, kw):
    from electrolites import moist_electric

    mol = gto.M(atom='H 0 0 0; He .1 .02 1.3', charge=1, basis='sto-3g', verbose=0)

    def solve(**settings):
        mf = moist.attach(scf.RHF(mol), model, cavity='ISWIG', lebedev_order=7, **settings, **kw)
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
        assert mf.converged
        return moist_electric.analyze(mf)

    direct = solve()
    iterative = solve(solver='iterative', storage='matrix_free', solver_tol=1.e-12)
    for key in ('dipole', 'polarizability', 'hyperpolarizability'):
        np.testing.assert_allclose(iterative[key], direct[key], atol=2.e-8, rtol=0.)
