"""Independent sums, reoptimized SCF, invariance and smooth-branch guards."""
from copy import copy

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data.nist import HARTREE2EV
from scipy.spatial.transform import Rotation

from electrolites import stda, stda_grad
from test_stda import ETA, _explicit

ATOM = 'O .02 .01 .1; H -.03 .86 -.52; H .04 -.71 -.64'
VECTOR = np.random.default_rng(7).normal(size=(3, 3))
VECTOR /= np.linalg.norm(VECTOR)


def _mf(spin=0, xc=None, *, displacement=None, transform=None, perturbation=None, gpu=False):
    mol = gto.M(atom=ATOM, charge=spin, spin=spin, basis='6-31g', verbose=0)
    if displacement is not None:
        mol.set_geom_(mol.atom_coords()+displacement, unit='Bohr')
    if transform is not None:
        mol.set_geom_(transform(mol.atom_coords()), unit='Bohr')
    if xc:
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = 1
        mf.small_rho_cutoff = 0.
    else:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    if perturbation is not None:
        h = mf.get_hcore()+perturbation
        mf.get_hcore = lambda *args: h
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-13, conv_tol_grad=7.e-9, max_cycle=100)
    assert mf.converged
    return mf


def _independent(mf, *, state, tda, ethresh, singlet=True, pthresh=1.e-4, pt_shift=True,
                 ptlimit=np.inf, mo_window=np.inf):
    """Double sums including off-diagonal K, then a nonsymmetric response eigensolve."""
    pairs, a, b = _explicit(mf, singlet, ETA)
    e, occ = np.atleast_2d(mf.mo_energy, mf.mo_occ)
    homo, lumo = e[occ > 0].max(), e[occ == 0].min()
    win = mo_window/HARTREE2EV
    keep = [e[m, i] >= lumo-win and e[m, j] <= homo+win for m, i, j in pairs]
    low = np.flatnonzero(keep & (a.diagonal() <= ethresh/HARTREE2EV))
    high = np.flatnonzero(keep & (a.diagonal() > ethresh/HARTREE2EV) & (a.diagonal() <= ptlimit/HARTREE2EV))
    secondary = []
    shift = np.zeros(len(low))
    for k in high:
        term = np.array([a[k, p]**2/(a[k, k]-a[p, p]) for p in low])
        if term.sum() > pthresh:
            secondary.append(k)
        elif pt_shift:
            shift -= term
    chosen = list(low)+secondary
    matrix = a[np.ix_(chosen, chosen)]
    matrix[np.diag_indices(len(low))] += shift
    if tda:
        energy = np.linalg.eigvalsh(matrix)
    else:
        backward = b[np.ix_(chosen, chosen)]
        w = np.linalg.eigvals(np.block([[matrix, backward], [-backward, -matrix]]))
        assert abs(w.imag).max() < 1.e-10
        energy = np.sort(w.real[w.real > 0])
    return energy[state-1], {pairs[k] for k in low}, {pairs[k] for k in chosen}


@pytest.mark.parametrize('spin,xc,opts', [
    (0, None, dict(state=2, tda=True, ethresh=np.inf)),
    (0, None, dict(state=1, tda=False, ethresh=14., mo_window=45., pthresh=5.e-4)),
    (0, 'pbe0', dict(state=1, tda=False, singlet=False, ethresh=14., mo_window=35., pthresh=3.e-4)),
    (0, 'pbe', dict(state=2, tda=True, ethresh=16., ptlimit=28., pt_shift=False)),
    (1, None, dict(state=1, tda=False, ethresh=np.inf)),
    (1, None, dict(state=2, tda=True, ethresh=14., mo_window=45., pthresh=5.e-4)),
    (1, 'pbe0', dict(state=2, tda=False, ethresh=14., ptlimit=26., mo_window=45., pthresh=5.e-4)),
])
def test_reoptimized_independent(spin, xc, opts):
    h = 3.e-4
    values = []
    for dx in (0., h, -h):
        mf = _mf(spin, xc, displacement=dx*VECTOR)
        if not dx:
            out = stda_grad.analyze(mf, hardness=ETA, block_size=4, **opts)
        omega, primary, chosen = _independent(mf, **opts)
        assert primary == set(map(tuple, out['configurations'][out['primary']]))
        assert chosen == set(map(tuple, out['configurations']))
        values.append([omega, mf.e_tot, omega+mf.e_tot])
    assert out['excitation'] == pytest.approx(values[0][0], abs=1.e-10)
    np.testing.assert_array_equal(out['force'], -out['gradient'])
    fd = (np.array(values[1])-values[2])/(2*h)
    analytic = [np.sum(VECTOR*out[k]) for k in ('excitation_gradient', 'ground_gradient', 'gradient')]
    np.testing.assert_allclose(analytic, fd, rtol=0, atol=5.e-7)
    assert out['orbital_residual'] < 1.e-8
    assert out['rotation_residual'] < 1.e-9
    assert out['root_residual'] < 1.e-10


@pytest.mark.parametrize('spin', [0, 1])
def test_relaxed_density(spin):
    mf = _mf(spin)
    opts = dict(ethresh=14., mo_window=45., pthresh=5.e-4, tda=False)
    out = stda_grad.analyze(mf, **opts)
    assert out['nweak'] and out['primary'].sum() < len(out['primary'])
    # A general symmetric one-electron field probes nonlocal AO density
    # elements. Use the same perturbation for both spin components.
    v = np.random.default_rng(51).normal(size=mf.get_hcore().shape)
    v = (v+v.T)/np.linalg.norm(v+v.T)
    h = 1.e-4

    def energy(dx):
        sc = _mf(spin, perturbation=dx*v)
        return sc.e_tot+stda.analyze(sc, nroots=1, multipoles=False, **opts)['energy'][0]

    expected = (energy(h)-energy(-h))/(2*h)
    np.testing.assert_allclose((out['density']*v).sum(), expected, atol=5.e-7, rtol=0)
    np.testing.assert_allclose((out['difference']*mf.get_ovlp()).sum(axis=(-2, -1)), 0., atol=2.e-12)


def test_covariance_and_labeling():
    mf = _mf()
    opts = dict(ethresh=14., mo_window=45., pthresh=5.e-4, tda=False)
    result = stda_grad.analyze(mf, block_size=2, **opts)
    grad = result['gradient']
    coords = mf.mol.atom_coords()
    np.testing.assert_allclose(grad.sum(axis=0), 0., atol=2.e-11)
    np.testing.assert_allclose(np.cross(coords, grad).sum(axis=0), 0., atol=2.e-9)
    r = Rotation.from_rotvec([.1, -.7, .4]).as_matrix()
    alt = _mf(transform=lambda x: x @ r+[1.3, -2., -.4])
    np.testing.assert_allclose(stda_grad.kernel(alt, **opts), grad @ r, atol=2.e-8, rtol=0)
    # Reordering even across the occupation boundary is just a relabeling.
    rng = np.random.default_rng(12)
    order = rng.permutation(len(mf.mo_occ))
    permuted = copy(mf)
    permuted.mo_coeff = mf.mo_coeff[:, order]*rng.choice([-1., 1.], size=len(order))
    permuted.mo_energy = mf.mo_energy[order]
    permuted.mo_occ = mf.mo_occ[order]
    got = stda_grad.analyze(permuted, **opts)
    for key in ('gradient', 'density', 'gamma_gradient'):
        np.testing.assert_allclose(got[key], result[key], atol=2.e-10, rtol=0)


def test_local_branch_guards():
    mf = _mf()
    matrix = stda.matrices(mf, tda=True, ethresh=np.inf)['a']
    eps = np.diag(matrix)
    cut = np.sort(eps)[4]
    with pytest.raises(ValueError, match='ethresh boundary'):
        stda_grad.kernel(mf, ethresh=cut*HARTREE2EV)
    with pytest.raises(ValueError, match='ptlimit boundary'):
        stda_grad.kernel(mf, ethresh=(cut-.01)*HARTREE2EV, ptlimit=cut*HARTREE2EV)
    low = eps < cut
    k = np.argsort(eps)[4]
    score = np.sum(matrix[k, low]**2/(eps[k]-eps[low]))
    with pytest.raises(ValueError, match='pthresh boundary'):
        stda_grad.kernel(mf, ethresh=.5*(max(eps[low])+cut)*HARTREE2EV, pthresh=score)
    width = mf.mo_energy[-2]-max(mf.mo_energy[mf.mo_occ > 0])
    with pytest.raises(ValueError, match='mo_window boundary'):
        stda_grad.kernel(mf, ethresh=np.inf, mo_window=width*HARTREE2EV)
    with pytest.raises(ValueError, match='PT2 denominator'):
        stda_grad.kernel(mf, ethresh=14., denom_tol=1.)
    with pytest.raises(ValueError, match='isolated root'):
        stda_grad.kernel(mf, state=2, ethresh=np.inf, min_gap=1.)
    with pytest.raises(ValueError, match='canonical'):
        bad = copy(mf)
        bad.mo_energy = mf.mo_energy+.01
        stda_grad.kernel(bad)
    for opts in [dict(state=0), dict(state=True), dict(state=100), dict(max_cycle=False),
                 dict(grid_response=0), dict(selection_tol=0), dict(gap_tol=np.inf)]:
        with pytest.raises(ValueError):
            stda_grad.kernel(mf, ethresh=np.inf, **opts)


def test_degenerate_orbitals_and_roots():
    # Cylindrical symmetry. In the all-pair model degenerate virtual
    # rotations cancel exactly for an isolated sigma state.
    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    opts = dict(ethresh=np.inf)
    matrix = stda.matrices(mf, tda=True, **opts)['a']
    e = np.linalg.eigvalsh(matrix)
    first = int(np.argmin(np.diff(e)))+1
    assert abs(e[first]-e[first-1]) < 1.e-10 and first > 1
    for state in (first, first+1):
        with pytest.raises(ValueError, match='isolated root'):
            stda_grad.kernel(mf, state, **opts)
    j = int(np.argmin(np.diff(mf.mo_energy)))
    assert abs(mf.mo_energy[j]-mf.mo_energy[j+1]) < 1.e-10
    alt = copy(mf)
    alt.mo_coeff = mf.mo_coeff.copy()
    alt.mo_coeff[:, j:j+2] = mf.mo_coeff[:, j:j+2] @ np.array([[.8, -.6], [.6, .8]])
    np.testing.assert_allclose(stda_grad.kernel(mf, **opts), stda_grad.kernel(alt, **opts),
                               atol=1.e-10, rtol=0)
    # Making the discarded diagonal PT2 terms orbital-specific breaks
    # this invariance and needs an explicit canonical-gap guard.
    with pytest.raises(NotImplementedError, match='degenerate virtual'):
        stda_grad.kernel(mf, ethresh=10., pthresh=np.inf)


def test_unrestricted_closed_shell_limit():
    # For identical alpha/beta orbitals the full spin-conserving problem
    # splits into the restricted singlet and M_S=0 triplet problems.
    mf = _mf()
    u = mf.to_uhf()
    opts = dict(ethresh=np.inf, tda=False)
    spectrum = stda.analyze(u, nroots=8, multipoles=False, **opts)['energy']
    for singlet in (True, False):
        r = stda_grad.analyze(mf, state=2, singlet=singlet, **opts)
        state = int(np.argmin(abs(spectrum-r['excitation'])))+1
        got = stda_grad.analyze(u, state, **opts)
        assert abs(got['excitation']-r['excitation']) < 1.e-10
        np.testing.assert_allclose(got['gradient'], r['gradient'], rtol=0, atol=1.e-9)
        np.testing.assert_allclose(got['difference'].sum(axis=0), r['difference'], rtol=0, atol=1.e-9)


def test_distance_derivative_at_fixed_orbitals(monkeypatch):
    # Move only the gamma distances. S and the orbital energies must stay fixed.
    mf = _mf(1)
    opts = dict(tda=False, ethresh=14., mo_window=45., pthresh=5.e-4)
    out = stda_grad.analyze(mf, state=2, **opts)
    h = 1.e-4
    gammas = stda.gammas

    def evaluate(displacement):
        moved = mf.mol.set_geom_(mf.mol.atom_coords()+displacement*VECTOR, unit='Bohr', inplace=False)
        monkeypatch.setattr(stda, 'gammas', lambda mol, par, hardness: gammas(moved, par, hardness))
        return stda.analyze(mf, nroots=2, multipoles=False, **opts)['energy'][1]

    fd = (evaluate(h)-evaluate(-h))/(2*h)
    assert abs(fd) > 1.e-5
    np.testing.assert_allclose((out['gamma_gradient']*VECTOR).sum(), fd, atol=1.e-9, rtol=0)


def test_external_orbitals():
    import json
    from benchmarks import stda_grad_orca as bench

    with np.load(bench.DATA) as archive:
        meta = json.loads(str(archive['metadata']))
        assert meta['program'] == 'ORCA 7.0.0'
        cases = meta['cases']
        decks = dict(bench.inputs())
        assert len(cases) == len(bench.STEPS)*len(bench.CASES)
        for key, row in cases.items():
            assert decks[key] == row['input']
        for name in bench.CASES:
            for state in ((1, 3) if name.startswith('h2s-') else (1,)):
                replay, _ = bench.replay(name, state, archive, cases)
                assert replay['stable'] == (name != 'ph2-sTDDFT')
                assert replay['max_replay_error_eV'] < 8.e-5
                assert replay['min_gap_eV'] > .1
        for name, state in (('sih2-sTDA', 1), ('h2s-sTDDFT', 3)):
            r = bench.compare(name, state, archive, cases)
            # The first difference is a raw ORCA spectrum finite difference.
            # The second independently recomputes energies on exported orbitals.
            assert abs(r['excitation']-r['printed'][0]) < 3.e-4
            expected = (4*r['replay'][1]-r['replay'][0])/3
            assert abs(r['excitation']-expected) < 8.e-6
