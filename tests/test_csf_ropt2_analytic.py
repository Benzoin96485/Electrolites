"""Analytical derivatives of spin-coupled Dyall perturbation energies."""
import json
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import block_diag, expm
import pytest

from benchmarks.csf_ropt2 import reference
from benchmarks.csf_ropt2_gradient import DATA, torque
from benchmarks.csf_ropt2_roots import DATA as ROOTS, fourth_order
from electrolites import _csf_gradient as deriv
from electrolites import _csf_response as response
from electrolites import csf_rohf as cr
from electrolites import csf_ropt2 as pt

FINE = json.loads(DATA.read_text())['runs']['gradientfine']


def polished(name, archive=FINE, tol=1.e-11):
    mf, ref, kw = reference(archive, name)
    result = cr.scf(mf, ref['csf'], mo_coeff=ref['mo_coeff'], conv_tol_grad=tol, max_cycle=500)
    return mf, result, kw


@pytest.mark.parametrize('shape', [(9, 6), (6, 9)])
def test_singular_projector_derivative(shape):
    # Repeated retained singular values, truncated nonzero singular values,
    # a true null space and a rectangular operator in both orientations.
    rng = np.random.default_rng(442)
    left, right = [np.linalg.qr(rng.normal(size=(k, k)))[0][:, :6] for k in shape]
    raw = (left*np.array([2., 2., 1.4, .8, .17, 0.])) @ right.T
    direction = rng.normal(size=shape)
    w = rng.normal(size=(shape[0], shape[0]))
    u, s, _ = np.linalg.svd(raw, full_matrices=False)
    keep = s > 1.
    source = (w+w.T) @ u[:, keep]
    adjoint = deriv._column_adjoint(raw, u, s*s, keep, np.eye(3), source)

    def value(delta):
        v, t, _ = np.linalg.svd(raw+delta*direction, full_matrices=False)
        q = v[:, t > 1.]
        return np.trace(q.T @ w @ q)

    step = 1.e-5
    fd = (value(step)-value(-step))/(2*step)
    assert abs(fd-np.sum(adjoint*direction)) < 2.e-8


@pytest.mark.parametrize('split', [0., 8.e-8])
def test_coincident_closed_and_virtual_pairs(split):
    """Rotate a two-by-two Fock block exactly, then difference each class."""
    rng = np.random.default_rng(661)
    n = 3
    h = rng.normal(size=(7, 7))*.05
    h += h.T
    factors = rng.normal(size=(7, 7, 4))*.05
    x = factors+factors.swapaxes(0, 1)
    g = np.einsum('pqa,rsa->pqrs', x, x)
    h, g = response.subset(h, g, 2, n, 0)
    active = pt._Active(h[:n, :n], g[:n, :n, :n, :n], '++-')
    active.internal(1.e-10, 0., 'error')
    ec, ev = np.array([-2., -2.+split]), np.array([1., 1.+split])
    orb = SimpleNamespace(ec=ec, ev=ev, nd=2, n=n)
    inactive = response.Inactive(orb, 0, 1.e-6)
    assert len(inactive.pairs) == 2
    f1 = np.zeros((7, 7))
    f1[0, 1] = f1[1, 0] = .42
    f1[5, 6] = f1[6, 5] = -.67

    def energies(delta):
        holes, a = np.linalg.eigh(np.diag(ec)+delta*f1[:2, :2])
        particles, b = np.linalg.eigh(np.diag(ev)+delta*f1[5:, 5:])
        p, q = block_diag(np.eye(n), b), block_diag(np.eye(n), a)
        eri = np.einsum('pqrs,pi,qj,rk,sl->ijkl', g, p, q, p, q, optimize=True)
        return pt._external(active, active.ci, p.T @ h @ q, eri,
                            holes, particles, 1.e-10, 1.e-10, 13)

    e, _, dimensions, *_ = energies(0.)
    center = dict(internal='cisd', cisd_ci=active.ci, e_class=e, dimensions=dimensions)
    model = deriv._Perturbation('++-', center, inactive, h, g, ec, ev, {})
    _, analytic = model.derivative(0*h, 0*g, 0*ec, 0*ev, f1, 0., 0.)
    step = 3.e-5
    plus, minus = [energies(sign*step)[0] for sign in (1, -1)]
    assert max(abs(v) for v in analytic.values()) > 1.e-5
    for label, value in analytic.items():
        assert abs(value-(plus[label]-minus[label])/(2*step)) < 1.e-10, label


@pytest.mark.parametrize('name,expected', [('n2loc_exact', .54108116), ('ch2s_exact', -.03785042)])
def test_orbital_hessian_actions_and_curvature(name, expected):
    from benchmarks.csf_ropt2 import DATA as ENERGY
    from electrolites import trah

    archive = json.loads(ENERGY.read_text()) if name.startswith('n2') else FINE
    mf, ref, _ = polished(name, archive)
    c = ref['mo_coeff']
    orbitals = response.Orbitals(mf, c, ref['csf'], 1.e-7)
    model = cr._ShellModel(mf, c, ref)
    point = trah._Point(model, [c])
    trial = np.random.default_rng(10).normal(size=(5, len(orbitals.p)))
    assert_allclose(2*point.product(trial), trial @ orbitals.hessian, atol=2.e-10, rtol=0)
    assert abs(orbitals.curvatures[0]-expected) < 1.e-7
    x = np.zeros_like(c)
    x[orbitals.p, orbitals.q] = orbitals.rotation[:, 0]
    x -= x.T

    def energy(step):
        return trah._Point(model, [c @ expm(step*x)]).energy-ref['e_tot']

    step = .003
    curvature = (16*(energy(step)+energy(-step))-energy(2*step)-energy(-2*step))/(12*step**2)
    assert abs(curvature-expected) < 6.e-7


@pytest.mark.parametrize('name', ['ch_exact', 'oh_exact'])
def test_diatomic_azimuth_is_a_true_symmetry(name, monkeypatch):
    mf, ref, kw = polished(name)
    c = ref['mo_coeff']
    origin, end = mf.mol.atom_coords()
    with mf.mol.with_common_orig(origin):
        generators = mf.mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    axis = (end-origin)/np.linalg.norm(end-origin)
    turn = c.T @ np.einsum('x,xij->ij', axis, generators) @ c
    out = pt.gradient(mf, ref, return_info=True, **kw)
    assert out['axial_residual'] < 1.e-8
    assert out['response_residual'] < 1.e-9
    for theta in (.15, .55, 1.05):
        rotated = dict(ref, mo_coeff=c @ expm(theta*turn))
        other = pt.kernel(mf, rotated, **kw)
        assert abs(other['e_tot']-out['center']['e_tot']) < 1.e-10
        for name, value in other['e_class'].items():
            assert abs(value-out['center']['e_class'][name]) < 1.e-10
    assert_allclose(out['gradient'], pt.gradient(mf, rotated, **kw), atol=2.e-9, rtol=0)
    monkeypatch.setattr(response.Orbitals, '_axis_symmetry', lambda self: False)
    with pytest.raises(ValueError, match='near-singular CSF orbital'):
        pt.gradient(mf, ref, **kw)


@pytest.mark.parametrize('name,method', [('ch2s_exact', 'cisd'), ('ch2t_ri', 'cisd'),
                                        ('hnos_ri_fc_cisd', 'cisd'), ('lih', 'cepa0')])
def test_fixed_state_partials_and_complete_classes(name, method):
    mf, ref, kw = polished(name)
    if method == 'cepa0':
        kw.update(internal=method, auxbasis='def2-svp-ri')
    c = ref['mo_coeff'].copy()
    coords = mf.mol.atom_coords().copy()
    analytic = pt.gradient(mf, ref, return_info=True, projector='sparse', **kw)
    assert_allclose(analytic['reference_gradient'], cr.gradient(mf, ref), atol=1.e-9, rtol=0)
    assert_allclose(analytic['gradient'].sum(axis=0), 0., atol=1.e-9)
    assert torque(mf.mol, analytic['gradient']) < 1.e-8
    assert analytic['response_residual'] < 1.e-9
    assert bool(analytic['ri_condition']) == (kw['auxbasis'] is not None)
    if name == 'lih':
        assert analytic['divided_differences'] == 3
    assert_allclose(pt.gradient(mf, ref, atmlst=[1, 0], **kw), analytic['gradient'][[1, 0]],
                    atol=1.e-9, rtol=0)
    # Rebuild all MOs, CI and external amplitudes at every displaced point.
    fd = pt.numerical_gradient(mf, ref, atmlst=[1], conv_tol_grad=1.e-11, step=.003,
                               max_cycle=1000, return_info=True, **kw)
    for key in ('gradient', 'internal_gradient', 'reference_gradient', 'external_gradient'):
        assert_allclose(fd[key][0], analytic[key][1], atol=4.e-8, rtol=0)
    assert len(analytic['class_gradients']) == 8
    for key, g in analytic['class_gradients'].items():
        assert_allclose(fd['class_gradients'][key][0], g[1], atol=2.e-8, rtol=0)
    np.testing.assert_array_equal(ref['mo_coeff'], c)
    np.testing.assert_array_equal(mf.mol.atom_coords(), coords)


def test_fixed_triplet_roots():
    data = json.loads(ROOTS.read_text())
    mf, ref, kw = polished('t400', data)
    independent = fourth_order(data)[1][-1]
    for index, root in enumerate((0, 4)):
        out = pt.gradient(mf, ref, cisd_root=root, atmlst=[1], return_info=True, **kw)
        assert out['center']['cisd_fixed']
        assert out['center']['cisd_root'] == root
        assert abs(out['gradient'][0, 2]-independent[index]) < 1.e-8


def test_gradient_guards():
    mf, ref, kw = polished('ch2s_exact')
    for atoms in ([], [0, 0], [-1], [True], [mf.mol.natm]):
        with pytest.raises(ValueError, match='atmlst'):
            pt.gradient(mf, ref, atmlst=atoms)
    for opts in (dict(root_gap_tol=0.), dict(curvature_tol=np.inf)):
        with pytest.raises(ValueError, match='invalid root_gap_tol or curvature_tol'):
            pt.gradient(mf, ref, **opts)
    with pytest.raises(ValueError, match='near-singular CSF orbital'):
        pt.gradient(mf, ref, curvature_tol=.05)
    with pytest.raises(NotImplementedError, match='complete orbital space'):
        pt.gradient(mf, dict(ref, mo_coeff=ref['mo_coeff'][:, :-1]))
    center = pt.kernel(mf, ref, **kw)
    with pytest.raises(ValueError, match='weight selection'):
        pt.gradient(mf, ref, cisd_thresh=center['cisd_weight'])
    with pytest.raises(NotImplementedError, match='plain PySCF'):
        pt.gradient(mf.density_fit(), ref)
    mf.max_memory = 14.
    with pytest.raises(MemoryError, match='max_memory'):
        pt.gradient(mf, ref)


def test_correlated_metric_boundary():
    # Place a nonzero eigenvalue of the Via metric at the rank cutoff.
    mf, ref, kw = polished('hnos_cisd')
    center = pt.kernel(mf, ref, **kw)
    args = pt._terms(4, pt._channels('Via', False))
    raw, _ = deriv.projection.raw_columns(center['cisd_ci'], 4, (2, 2), *args[:3])
    vals = np.linalg.svd(raw, compute_uv=False)**2
    threshold = vals[(vals > 1.e-7) & (vals < .99)][-1]
    with pytest.raises(ValueError, match='projection rank change'):
        pt.gradient(mf, ref, metric_thresh=threshold*(1.+1.e-4), **kw)


def test_one_electron_and_empty_response():
    from pyscf import gto, scf

    for xyz, charge in [('H .1 .2 .3', 0), ('H 0 0 0; H 0 .12 .73', 1)]:
        mol = gto.M(atom=xyz, basis='sto-3g', charge=charge, spin=1, verbose=0)
        mf = scf.ROHF(mol).run()
        ref = cr.scf(mf, '+', conv_tol_grad=1.e-10)
        grad = pt.gradient(mf, ref, return_info=True)
        assert_allclose(grad['gradient'], cr.gradient(mf, ref), atol=1.e-10)
        assert_allclose(grad['external_gradient'], 0., atol=1.e-10)
        assert grad['orbital_curvatures'].size == mol.natm-1
