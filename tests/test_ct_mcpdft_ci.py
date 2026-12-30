"""Full-space CI-ct response, including the moving reference potential."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.fci.addons import transform_ci_for_orbital_rotation
from scipy.linalg import block_diag

from benchmarks import ct_mcpdft_ci as bench, ct_mcpdft_ci_orca as orca
from benchmarks.ct_mcpdft_ci_kernel import compare
from benchmarks.ct_mcpdft_gradient import integral_controls, quadrature
from electrolites import ct_mcpdft
from electrolites._ct_hvp import kernel
from electrolites.ct_mcpdft_grad import ci_gradient, ci_response, response


def test_scalar_hessian():
    pytest.importorskip('mpmath')
    for kind, ratio, err in compare():
        assert err[:5].max() < 5.e-12
        assert err[5:].max() < (5.e-10 if kind == 'PBE' and ratio < 1.e-16 else 5.e-12)


def test_reciprocity_and_nodal_guards():
    q = np.array([[.3, .5, .8], [.07, 0., .4], [.01, .0625, .6]])
    a, b = np.random.default_rng(74).normal(size=(2, 3, 3))

    def apply(d):
        _, de, v, dv = kernel(q, d, 'PBE', .75, 1.)
        assert_allclose((v*d).sum(axis=0), de, atol=1.e-13, rtol=1.e-13)
        return dv

    assert_allclose((b*apply(a)).sum(axis=0), (a*apply(b)).sum(axis=0), atol=1.e-11)
    q[2, 0] = 0.
    with pytest.raises(ValueError, match='positive on-top'):
        apply(a)
    with pytest.raises(ValueError, match='fully polarized'):
        kernel(q, a, 'PBE', polar=True)


@pytest.mark.parametrize('case,model,state,fit,cut', [
    ('sa', 'lda', 0, False, None), ('sa', 'pbe', 1, False, None),
    ('sa', 'pbe', 2, False, None), ('unequal', 'pbe0', 1, True, .01),
    ('beh', 'sf', 0, True, None), ('h4', 'lda', 0, False, None),
])
def test_resolved_gradient_and_dipole(case, model, state, fit, cut):
    spec = dict(bench.CASES[case], auxbasis='weigend' if fit else None, metric_cutoff=cut)
    r, g, de, dg, dm, match = bench.scan(spec, bench.MODELS[model], state)
    assert abs(de) < 1.e-9
    assert abs(dg[0, -1]) < 3.e-8 and abs(dm[-1]) < 5.e-7
    assert match > .999
    assert_allclose(g.sum(axis=0), 0., atol=1.e-10, rtol=0.)
    assert_allclose(r.gradient([1, 0]), g[[1, 0]], atol=1.e-10, rtol=0.)
    shift = np.array([.1, -.4, .7])
    assert_allclose(r.dipole(shift)-r.dipole(), -r.mol.charge*shift, atol=1.e-10, rtol=0.)
    assert_allclose(np.trace(r.one), r.mol.nelectron, atol=1.e-10, rtol=0.)
    assert abs(r.ci_energies[state]-r.e_tot) < 1.e-10
    assert abs(np.linalg.norm(r.ci_vector)-1.) < 1.e-12
    info = r.diagnostics
    assert info['linearization_error'] < 1.e-10 and info['linearized_gap'] > .05
    assert info['implicit_ci_norm'] > .001 and info['fraction_complex'] > .05
    assert info['rotation_residual'] < 1.e-7
    if fit:
        assert info['auxiliary_size']-info['auxiliary_rank'] == int(cut is not None)
        assert info['df_contraction_residual'] < 1.e-10
    if case == 'h4':
        assert info['orbital_z_norm'] == 0.
    else:
        assert info['orbital_z_norm'] > 1.e-3


def test_independent_integral_and_quadrature_variations():
    case = bench.CASES['sa']
    kw = dict(functional='ctPBE', state=1)
    parts, errors = integral_controls(case, kw, linear=True)
    assert abs(parts).min() > .01 and abs(errors[:, -1]).max() < 3.e-8
    parts, errors = quadrature(case, kw, linear=True)
    assert abs(parts).min() > .01 and abs(errors[-1]).max() < 1.e-9


def test_average_basis_and_orbital_invariance():
    mc = bench.reference(**bench.CASES['sa'])
    g = bench.mesh(mc.mol, 1, build=True)
    r = ci_response(mc, state=1, grids=g)
    # Equal-weight reference states may be mixed even though their individual
    # CI energies differ. The linearized target lives in the whole CAS.
    outside = 1.-sum(np.vdot(r.ci_vector, v)**2 for v in mc.ci)
    assert outside > .001
    x, y = mc.ci
    mixed = [.6*x-.8*y, -.8*x-.6*y]
    rng = np.random.default_rng(374)
    nc, na = mc.ncore, mc.ncas
    rotations = [np.linalg.qr(rng.normal(size=(k, k)))[0]
                 for k in (nc, na, mc.mol.nao-nc-na)]
    mc.mo_coeff = mc.mo_coeff @ block_diag(*rotations)

    def rotate(c):
        return transform_ci_for_orbital_rotation(c, na, mc.nelecas, rotations[1])

    mc.ci = [rotate(c) for c in mixed]
    q = ci_response(mc, state=1, grids=g, block_size=513)
    assert_allclose(r.ci_energies, q.ci_energies, atol=1.e-11, rtol=0.)
    assert abs(np.vdot(rotate(r.ci_vector), q.ci_vector)) > 1.-1.e-12
    assert_allclose(r.gradient(), q.gradient(), atol=1.e-10, rtol=0.)
    assert_allclose(r.make_rdm1(True), q.make_rdm1(True), atol=1.e-10, rtol=0.)
    assert_allclose(ci_gradient(mc, state=1, grids=g, atmlst=[1]),
                    r.gradient([1]), atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('tag,model', [('triplet', 'sf'), ('ion', 'pbe'), ('h2', 'pbe0')])
def test_one_dimensional_limit(tag, model):
    mc = bench.reference(**bench.CASES[tag])
    kw = dict(bench.MODELS[model], grids=bench.mesh(mc.mol, 1))
    r, q = ci_response(mc, **kw), response(mc, **kw)
    assert q.ci_vector is q.ci_energies is None
    assert r.diagnostics['implicit_ci_norm'] == 0.
    assert abs(q.e_tot-r.e_tot) < 1.e-12
    assert_allclose(q.gradient(), r.gradient(), atol=1.e-11, rtol=0.)
    assert_allclose(q.dipole(), r.dipole(), atol=1.e-11, rtol=0.)


def test_spectrum_and_guard_conditions():
    mc = bench.reference(**bench.CASES['unequal'])
    g = bench.mesh(mc.mol, 1, build=True)
    e = ct_mcpdft.ci_energies(mc, grids=g)[0]
    first = ct_mcpdft.ci_energies(mc, grids=g, nroots=1)[0]
    assert len(e) == 2 and len(first) == 1 and abs(first[0]-e[0]) < 1.e-10
    for k in (-1, 0, 1., True):
        with pytest.raises(ValueError, match='nroots'):
            ct_mcpdft.ci_energies(mc, grids=g, nroots=k)
    for k in (-1, 3, 1., True):
        with pytest.raises(ValueError, match='CI-ct root'):
            ci_response(mc, grids=g, state=k)
    with pytest.raises(ValueError, match='spin free'):
        ci_response(mc, 'ctPBE0', grids=g, hybrid='exchange')
    with pytest.raises(NotImplementedError, match='ctLDA'):
        ci_response(mc, 'tPBE', grids=g)
    with pytest.raises(ValueError, match='different state weights'):
        ci_response(mc, grids=g, gap_tol=.1)
    with pytest.raises(ValueError, match='non-isolated CI-ct'):
        ci_response(mc, grids=g, gap_tol=.085)
    a, b = mc.ci
    mc.ci = [.6*a+.8*b, .8*a-.6*b]
    with pytest.raises(ValueError, match='projector'):
        ci_response(mc, grids=g)
    # Equal weights on all three components make the bare projector
    # unambiguous. The target of the isotropic atom is still degenerate.
    oxygen = bench.reference('O 0 0 0', 'sto-3g', 3, 4, spin=2, nroots=3)
    with pytest.raises(ValueError, match='non-isolated CI-ct'):
        ci_response(oxygen, grids=bench.mesh(oxygen.mol, 1))


def test_ensemble_energy_and_orca_diagnostics():
    data = orca.load()
    mc = bench.reference(**bench.CASES['sa'])
    grids = bench.mesh(mc.mol, 4, build=True)
    for name, pts in data.items():
        assert abs(mc.e_tot-pts[2]['final']) < 1.e-10
        fn = name[3:]
        r = ci_response(mc, fn, 1, grids, hybrid='spinfree')
        de = r.ci_energies[:2]-pts[2]['roots']
        dg = r.gradient([1])[0, 2]-orca.differences(pts, 1, orca.STEP)[-1]
        if name == 'CI-ctLDA':
            assert abs(de).max() < 1.e-7 and abs(dg) < 3.e-7
            continue
        assert de[0] < -.002 and de[1] > .002 and dg < -.0003
        direct = orca.ensemble_spectrum(mc, grids, functional=fn)
        assert_allclose(direct, r.ci_energies, atol=1.e-7, rtol=0.)
        full = orca.control(mc, grids, functional=fn)
        assert_allclose(full, r.ci_energies[:2], atol=1.e-11, rtol=0.)
        for omit in ('two', 'pair'):
            err = orca.control(mc, grids, omit, functional=fn)-pts[2]['roots']
            assert abs(err).min() > .004
        err = orca.control(mc, grids, 'ratio', functional=fn)-pts[2]['roots']
        assert abs(err).max() < 5.e-6
        err = orca.control(mc, grids, 'ratio', functional=fn, printed=True)-pts[2]['roots']
        assert abs(err).max() < 1.e-7
