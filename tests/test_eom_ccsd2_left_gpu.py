"""Both sides of real packed EOM-CCSD(2), including degenerate subspaces."""
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from electrolites import _eom_ccsd2_left as paired
from electrolites.eom_ccsd2 import EOMCCSD2, PairedRoots, Roots
from benchmarks.eom_ccsd2_h4 import SECTORS, AUX, explicit_h4, hydrogen, reference

cp = pytest.importorskip('cupy')
try:
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip('requires GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('requires CUDA', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


def check_roots(j, roots):
    assert isinstance(roots, PairedRoots)
    assert roots.right is roots.vectors
    w, vec = np.linalg.eig(j)
    idx = np.argsort(w.real)
    n = len(roots.energies)
    assert np.max(abs(w[idx[:n]].imag)) < 1e-9
    assert roots.converged.all()
    assert roots.left.shape == roots.right.shape == (n, len(j))
    assert_allclose(roots.energies, w[idx[:n]].real, rtol=0, atol=1e-8)
    assert_allclose(roots.left_energies, roots.energies, rtol=0, atol=1e-8)
    assert_allclose(roots.overlap, np.eye(n), rtol=0, atol=1e-10)
    for action, rows, norm in [(j, roots.left, roots.left_residual),
                               (j.T, roots.right, roots.right_residual)]:
        err = np.linalg.norm(rows @ action - roots.energies[:, None]*rows, axis=1)
        err /= np.linalg.norm(rows, axis=1)
        assert_allclose(err, norm, rtol=0, atol=2e-9)
        assert np.max(err) < 2e-8
    # Invariant under phase and nonsingular rotations within a tied group.
    inv = np.linalg.inv(vec)
    for group in roots.groups:
        block = list(group)
        target = vec[:, idx[block]] @ inv[idx[block]]
        assert_allclose(roots.right[block].T @ roots.left[block], target,
                        rtol=0, atol=2e-7)


@pytest.mark.parametrize('fitted', [False, True])
def test_explicit_jacobian_both_sides(fitted):
    mf = hydrogen()
    t2, ecorr, matrices, _, _ = explicit_h4(mf, fitted)
    with (patch('gpu4pyscf.cc.ccsd_incore.CCSD.kernel', side_effect=AssertionError),
          patch('electrolites.dfccsd.DFCCSD.ccsd', side_effect=AssertionError),
          patch('electrolites.ccsd_lambda_gpu.kernel', side_effect=AssertionError)):
        model = EOMCCSD2(mf.to_gpu(), density_fit=fitted, auxbasis=AUX if fitted else None)
        assert_allclose(model.e_corr, ecorr, rtol=0, atol=1e-9)
        assert_allclose(cp.asnumpy(model._cc.t2), t2, rtol=0, atol=1e-9)
        initial = model._cc.t2.copy()
        for sector, j in matrices.items():
            eye = cp.eye(len(j))
            _, right, make_left = paired._actions(model._cc, sector)
            assert_allclose(cp.asnumpy(right(eye)), j.T, atol=1e-9, rtol=0)
            assert_allclose(cp.asnumpy(make_left()(eye)), j, atol=1e-9, rtol=0)
            roots = model.solve(sector, nroots=3, left=True)
            check_roots(j, roots)
            only = model.solve(sector, nroots=3)
            assert type(only) is Roots and only.converged.all()
            assert_allclose(only.energies, roots.energies[:3], atol=1e-8, rtol=0)
            assert_allclose(only.vectors @ j.T, only.energies[:, None]*only.vectors,
                            atol=1e-8, rtol=0)
            # Artificially wide tolerance forces repeated growth up to
            # the last row. The individual eigenvalues must stay intact.
            full = model.solve(sector, nroots=1, left=True, degeneracy_tol=3.)
            assert full.groups == (tuple(range(len(j))),)
            check_roots(j, full)
        cp.testing.assert_array_equal(initial, model._cc.t2)
        assert not cp.count_nonzero(model._cc.t1)


@pytest.mark.parametrize('shift', [0., 2e-5])
def test_nh3_complete_group_and_preserve_splitting(shift, monkeypatch):
    atom = [('N', (0., 0., 0.))]
    for k in range(3):
        t = 2*np.pi*k/3
        atom.append(('H', (.94*np.cos(t) + shift*(k == 0), .94*np.sin(t), -.38)))
    mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    model = EOMCCSD2(mf, frozen=1)
    ref, eris = reference(mf, False, frozen=1)
    if shift:
        monkeypatch.setenv('EOM_DAVIDSON_HOST', '1')
    for sector, cls in SECTORS.items():
        eom = cls(ref)
        imds = eom.make_imds(eris)
        j = np.column_stack([eom.matvec(x, imds) for x in np.eye(eom.vector_size())])
        roots = model.solve(sector, nroots=2, left=True,
                            degeneracy_tol=1e-4 if shift else 1e-7)
        assert roots.nrequested == 2
        assert roots.groups == ((0,), (1, 2))
        check_roots(j, roots)
        delta = roots.energies[2] - roots.energies[1]
        if shift:
            assert 1e-6 < delta < 1e-4
        else:
            assert delta < 1e-8


def test_contract_and_noncontiguous_freeze():
    mol = gto.M(atom='O 0 0 0; H .01 .757 .587; H .02 -.759 .58', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    frozen = [1, 6]
    model = EOMCCSD2(mf, frozen=frozen)
    ref, eris = reference(mf, False, frozen=frozen)

    get_actions = paired._actions

    def no_adjoint(cc, kind):
        diag, right, _ = get_actions(cc, kind)

        def forbidden():
            raise AssertionError('right-only solve requested a transpose')

        return diag, right, forbidden

    for sector, cls in SECTORS.items():
        eom = cls(ref)
        imds = eom.make_imds(eris)
        j = np.column_stack([eom.matvec(x, imds) for x in np.eye(eom.vector_size())])
        with patch.object(paired, '_actions', side_effect=no_adjoint):
            only = model.solve(sector)
            early = model.solve(sector, nroots=2, max_cycle=1)
        assert type(only) is Roots and only.vectors.shape == (1, len(j))
        assert type(early) is Roots and early.vectors.shape == (2, len(j))
        assert early.converged.shape == (2,) and not early.converged.any()
        roots = model.solve(sector, left=True)
        assert roots.groups == ((0,),)
        check_roots(j, roots)
        assert_allclose(roots.energies, only.energies, rtol=0, atol=1e-7)
    for bad in (0., np.nan, '1', 1j, True):
        with pytest.raises(ValueError, match='degeneracy_tol'):
            model.solve('IP', left=True, degeneracy_tol=bad)
    with pytest.raises(ValueError, match='left'):
        model.solve('IP', left='yes')
    with pytest.raises(RuntimeError, match='converge'):
        model.solve('IP', left=True, max_cycle=1)


@pytest.mark.parametrize('threefold', [False, True])
def test_guard_reaches_end_or_widens_beyond_first_neighbor(threefold):
    if threefold:
        # Methane's first three spatial roots coincide in all sectors.
        atom = ('C 0 0 0; H .63 .63 .63; H .63 -.63 -.63; '
                'H -.63 .63 -.63; H -.63 -.63 .63')
        frozen = 1
    else:
        # H2 has only two dimensions in each of the three sectors.
        atom, frozen = 'H 0 0 0; H .72 0 0', None
    mf = scf.RHF(gto.M(atom=atom, basis='sto-3g', verbose=0)).run(
        conv_tol=1e-13, conv_tol_grad=1e-10)
    model = EOMCCSD2(mf, frozen=frozen)
    ref, eris = reference(mf, False, frozen=frozen)
    for sector, cls in SECTORS.items():
        eom = cls(ref)
        imds = eom.make_imds(eris)
        j = np.column_stack([eom.matvec(x, imds) for x in np.eye(eom.vector_size())])
        roots = model.solve(sector, nroots=1 if threefold else 2, left=True)
        assert roots.groups == (((0, 1, 2),) if threefold else ((0,), (1,)))
        check_roots(j, roots)


@pytest.mark.parametrize('fitted', [False, True])
@pytest.mark.parametrize('sector,bond,requests', [
    ('EA', 1.00, (3,)), ('EA', 1.05, (3,)),
    ('IP', 1.60, (4,)), ('EE', 1.80, (1, 2, 3)),
])
def test_nitrogen_dark_satellites(sector, bond, requests, fitted):
    """Validate rank, multiplicity and projectors even with vanishing 1p weight.

    Stretched N2 has an unstable RHF determinant. The long bonds only
    stress the eigensolver for a specified real, gapped reference.
    """
    mol = gto.M(atom=f'N 0 0 0; N 0 0 {bond}', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    ref, eris = reference(mf, fitted, frozen=2)
    eom = SECTORS[sector](ref)
    imds = eom.make_imds(eris)
    j = np.column_stack([eom.matvec(x, imds) for x in np.eye(eom.vector_size())])
    model = EOMCCSD2(mf, frozen=2, density_fit=fitted, auxbasis=AUX if fitted else None)
    for count in requests:
        roots = model.solve(sector, nroots=count, left=True)
        check_roots(j, roots)
        right = model.solve(sector, nroots=count)
        assert type(right) is Roots and right.converged.all()
        assert right.vectors.shape == (count, len(j))
        assert_allclose(right.energies, roots.energies[:count], rtol=0, atol=1e-8)
        if sector == 'EE':
            assert len(roots.energies) == (4 if count == 3 else count)
            assert np.linalg.norm(roots.right[0, :ref.t1.size])**2 < 1e-3
        else:
            assert roots.groups[-1] == (count-1, count)
            n = ref.t1.shape[1 if sector == 'EA' else 0]
            assert np.linalg.norm(roots.right[-2:, :n]) < 1e-6


@pytest.mark.parametrize('bond', [1.8, 1.9])
def test_stretched_nitrogen_rotated_orbitals(bond):
    """The dominant packed double changes under rotations of the pi pairs."""
    mol = gto.M(atom=f'N 0 0 0; N 0 0 {bond}', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    ref, eris = reference(mf, False, frozen=2)
    eom = SECTORS['EE'](ref)
    imds = eom.make_imds(eris)
    j = np.column_stack([eom.matvec(x, imds) for x in np.eye(eom.vector_size())])
    target = np.linalg.eigvals(j).real.min()
    pairs = np.flatnonzero(abs(np.diff(mf.mo_energy[2:])) < 1e-7) + 2
    assert len(pairs) == 2
    for theta in (0., .25*np.pi):
        rotated = mf.copy()
        rotated.mo_coeff = mf.mo_coeff.copy()
        for k, t in zip(pairs, (theta, -.5*theta)):
            rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
            rotated.mo_coeff[:, k:k+2] = mf.mo_coeff[:, k:k+2] @ rot
        roots = EOMCCSD2(rotated, frozen=2).solve('EE', nroots=1, left=True)
        assert_allclose(roots.energies, [target], atol=1e-8, rtol=0)
