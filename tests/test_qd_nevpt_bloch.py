"""Bloch QD-NEVPT2 column orientation, dual eigenvectors and numerical limits."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.qd_nevpt_bloch import CASES, CONTROLS, archived, check, reference
from electrolites.mrpt2_multistate import QDNEVPT2
from electrolites.qd_nevpt_bloch import diagonalize


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _dual(out, tol=1.e-10):
    h, e, r, left = out.heff, out.e_tot, out.right, out.left
    assert_allclose(h @ r, r*e, atol=tol, rtol=0.)
    assert_allclose(h.T @ left, left*e.conj(), atol=tol, rtol=0.)
    assert_allclose(left.conj().T @ r, np.eye(len(h)), atol=tol, rtol=0.)
    assert_allclose((r*e) @ left.conj().T, h, atol=tol, rtol=0.)
    assert_allclose(np.linalg.norm(r, axis=0), 1., atol=tol, rtol=0.)
    assert max(out.right_residual, out.left_residual, out.biorthogonality_error) < tol
    assert out.condition_number >= 1.


@pytest.mark.parametrize('name', list(CONTROLS))
def test_orca_matrices(name):
    pt, out, errors, native = check(name, 'sc')
    _dual(out)
    assert max(errors) < 1.e-9, errors
    assert not out.has_complex_roots
    assert_allclose(pt.heff, .5*(out.heff+out.heff.T), rtol=0., atol=1.e-12)
    assert_allclose(out.heff, np.diag(pt.mc.e_tot)+pt.b, rtol=0., atol=1.e-12)
    assert_allclose(pt.e_single, np.diag(out.heff), rtol=0., atol=1.e-12)
    assert_allclose(pt.si.T @ pt.si, np.eye(len(out.e_tot)), atol=1.e-12, rtol=0.)
    assert_allclose(pt.heff @ pt.si, pt.si*pt.e_tot, atol=1.e-10, rtol=0.)
    assert native[0] < 2.e-10
    if CASES[name][3]:
        # Different frozen spaces. The discrepancy is already present
        # in the single-state energies, before the Bloch diagonalization.
        assert 1.e-8 < native[1] < 5.e-7
        assert max(native[-2:]) < 5.e-7
    else:
        assert max(native[2:4]) < 5.01e-7  # matrices printed to six decimals
        assert max(native[1], *native[-2:]) < 2.e-10
    if name == 'beh2':
        assert abs(pt.b[0, 2]) > 3.*abs(pt.b[2, 0])
        assert np.max(abs(pt.e_tot-out.e_tot)) > 8.e-5
        assert out.condition_number > 1.01
        assert np.max(abs(out.left-out.right)) > 1.e-3
        with pytest.raises(np.linalg.LinAlgError, match='condition'):
            pt.bloch(max_condition=1.001)
        out.heff[:] = 0.
        assert abs(pt.bloch().heff[0, 2]) > .01


@pytest.mark.parametrize('name, kind, fitted', [
    ('beh2', 'fic', False), ('water-fc', 'fic', True), ('ch2-alt', 'sc', True),
    ('h4', 'sc', True),
])
def test_streamed(name, kind, fitted):
    _, out, errors, _ = check(name, kind, fitted=fitted, blocks=True)
    assert max(errors) < 1.e-9, errors
    _dual(out)


@pytest.mark.parametrize('kind', ['sc', 'fic'])
def test_reorder_and_sign(kind):
    mc = reference('beh2', archived('beh2'))
    pt = QDNEVPT2(mc, backend='cpu', contraction=kind)
    with pytest.raises(ValueError, match='converge'):
        pt.bloch()
    pt.kernel()
    first = pt.bloch()
    idx = [2, 0, 1]
    mc.ci[2] *= -1.
    sign = np.array([-1., 1., 1.])
    pt.states = idx
    pt.kernel()
    second = pt.bloch()
    assert_allclose(first.heff[np.ix_(idx, idx)]*np.outer(sign, sign), second.heff,
                    atol=1.e-10, rtol=0.)
    assert_allclose(first.e_tot, second.e_tot, atol=1.e-10, rtol=0.)
    pt.states = [1]
    pt.kernel()
    _dual(pt.bloch())
    assert_allclose(pt.bloch().e_tot, pt.e_single, atol=1.e-12)
    pt.states = [1, 1]
    with pytest.raises(ValueError, match='duplicate'):
        pt.kernel()
    assert pt.heff_bloch is None
    with pytest.raises(ValueError, match='converge'):
        pt.bloch()


def test_complex_conjugate_pair():
    h = np.array([[-55., -2.], [.5, -55.]])
    with pytest.warns(RuntimeWarning, match='complex roots'):
        out = diagonalize(h)
    assert out.has_complex_roots
    assert_allclose(out.e_tot, [-55.-1j, -55.+1j], atol=1.e-14, rtol=0.)
    assert_allclose(out.condition_number, 2., atol=1.e-14, rtol=0.)
    _dual(out)


def test_defective_or_nearly_defective():
    for gap in (0., 1.e-18):
        with pytest.raises(np.linalg.LinAlgError, match='ill-conditioned'):
            diagonalize([[0., 1.], [gap, 0.]])
    # Repeated eigenvalues alone need not cause ill conditioning.
    out = diagonalize([[1., 0., 2.], [0., 1., 1.], [0., 0., 3.]])
    assert_allclose(out.e_tot, [1., 1., 3.], atol=1.e-14, rtol=0.)
    _dual(out)
    _dual(diagonalize(np.zeros((3, 3))))


def test_symmetrizing_changes_a_degenerate_splitting():
    # Two degenerate references, asymmetric second-order coupling.
    for strength in (1., .5, .05):
        b = strength**2*np.array([[0., 1.], [4., 0.]])
        vals = diagonalize(b).e_tot
        assert_allclose(vals, strength**2*np.array([-2., 2.]), atol=1.e-12)
        assert_allclose(np.linalg.eigvalsh(.5*(b+b.T)), strength**2*np.array([-2.5, 2.5]),
                        atol=1.e-12)


def test_invalid():
    for h in ([], [[1, 2]], [np.nan], [[np.inf]], [[1.+0.j]], np.zeros((0, 0))):
        with pytest.raises(ValueError, match='square'):
            diagonalize(h)
    for c in (True, None, .99, np.inf, np.nan):
        with pytest.raises(ValueError, match='max_condition'):
            diagonalize(np.eye(2), max_condition=c)


@pytest.mark.skipif(not _gpu(), reason='requires CuPy device')
@pytest.mark.parametrize('name, kind, fitted, blocks', [
    ('beh2', 'sc', False, False), ('water-fc', 'sc', True, True),
    ('ch2-alt', 'fic', False, True), ('h4', 'fic', True, False),
])
def test_gpu(name, kind, fitted, blocks):
    _, out, errors, _ = check(name, kind, fitted=fitted, blocks=blocks, backend='gpu')
    assert max(errors) < 1.e-9, errors
    _dual(out)
