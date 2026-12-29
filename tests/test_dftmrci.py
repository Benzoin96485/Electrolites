"""DFT/MRCI against closed formulae, exact FCI and a separate implementation."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from pyscf import dft, fci, gto
import pytest

from electrolites import dftmrci as ci
from electrolites import dftmrci_io as io

AUX = 'def2-svp-ri'


def _make(atom):
    mol = gto.M(atom=atom, basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='bhandhlyp').density_fit(auxbasis=AUX).run(conv_tol=1e-11)
    return io.from_rks(mf, AUX)


@pytest.fixture(scope='module')
def water():
    return _make('O 0 0 0; H 0 -.757 .587; H 0 .757 .587')


@pytest.fixture(scope='module')
def hydrogen():
    return _make('H 0 0 0; H 0 0 .74')


@pytest.fixture(scope='module')
def h4():
    return _make('H 0 0 0; H .85 0 0; H 1.23 1.75 .10; H .18 1.7 .03')


@pytest.mark.parametrize('param', [ci.R2016, ci.R2016_SHORT])
def test_two_level_closed_formula(hydrogen, param):
    # Parity separates the open-shell singlet from the two gerade roots.
    singlet = ci.kernel(hydrogen, 2, 2, nroots=3, nmo=2, model=param)
    triplet = ci.kernel(hydrogen, 2, 2, spin=1, nroots=1, nmo=2, model=param)
    pair = hydrogen.bkji[:3] @ hydrogen.bkji[:3].T
    jj, kk = pair[0, 2], pair[1, 1]
    gap = hydrogen.mo_energy[1] - hydrogen.mo_energy[0]
    pj, pf = param.p_j, param.p_f
    t = gap - (1-pj)*jj - .5*pf*kk
    s = t + 2*(1-pf)*kk
    d = 2*gap + (1-pj)*(pair[0, 0]+pair[2, 2]-4*jj) + 2*(1-pf)*kk
    x = (param.p2*d)**5
    off = kk*param.p1/(1+x*np.arctan(x))
    eg, ee = np.linalg.eigvalsh([[0., off], [off, d]])
    np.testing.assert_allclose(triplet.e_tot-hydrogen.e_tot, [t], atol=2e-12, rtol=0)
    np.testing.assert_allclose(singlet.e_tot-hydrogen.e_tot, sorted([eg, s, ee]),
                               atol=2e-12, rtol=0)
    assert singlet.oscillator_strength()[2] < 1e-16
    assert singlet.oscillator_strength()[1] > 1e-3


def test_normal_ordered_fci_limit_and_density(h4):
    # Disable all empirical terms, use independent PySCF FCI with the
    # normal-ordered one-body matrix constructed directly from RI factors.
    plain = ci.Parameters(0., 0., 1., 0., 1.)
    result = ci.kernel(h4, 4, 4, nroots=5, nmo=4, model=plain)
    assert result.nref == 19 and result.ncsf == 20 and result.ndet == 36
    n = 4
    i, j = np.indices((n, n))
    ids = np.maximum(i, j)*(np.maximum(i, j)+1)//2 + np.minimum(i, j)
    b = h4.bkji[ids]
    v = np.einsum('ijQ,klQ->ijkl', b, b)
    h = np.diag(h4.mo_energy[:n])
    for occ in (0, 1):
        h -= 2*v[:, :, occ, occ] - v[:, occ, occ, :]
    e0 = 2*np.trace(h[:2, :2]) + sum(2*v[a, a, b, b]-v[a, b, b, a]
                                      for a in range(2) for b in range(2))
    # In a four-open-shell system M=0 spin-inversion-even states include
    # quintets. Classify the full determinant spectrum by S^2.
    solver = fci.direct_spin1.FCI()
    all_e, all_c = solver.kernel(h, v, n, 4, nroots=36, tol=1e-13)
    idx = [i for i, vec in enumerate(all_c) if solver.spin_square(vec, n, 4)[0] < 1e-8]
    assert len(idx) == 20
    energy, vectors = all_e[idx[:5]], [all_c[i] for i in idx[:5]]
    np.testing.assert_allclose(result.e_tot, energy-e0+h4.e_tot, rtol=0, atol=1e-11)
    for i, vec in enumerate(vectors):
        dm = solver.make_rdm1(vec, n, 4)
        np.testing.assert_allclose(result.rdm1(i)[:n, :n], dm, atol=1e-10, rtol=0)
    td = fci.direct_spin1.trans_rdm1(vectors[0], vectors[1], n, 4).T
    calc = result.rdm1(0, 1)[:n, :n]
    np.testing.assert_allclose(calc, td*np.sign(np.sum(calc*td)), atol=1e-10, rtol=0)


@pytest.mark.parametrize('tag,spin,model,cutoff', [
    ('water_s', 0, 'r2016', 1.), ('water_t', 1, 'r2016', 1.),
    ('water_s_short', 0, 'r2016_short', 1.)])
def test_graci_spectra(water, tag, spin, model, cutoff):
    path = Path(__file__).parents[1] / 'benchmarks/data/dftmrci_graci.json'
    ref = json.loads(path.read_text())['cases'][tag]
    nmo = int(np.sum(water.mo_energy <= cutoff))
    result = ci.kernel(water, 4, 4, nroots=4, spin=spin, nmo=nmo, model=model)
    assert result.ncsf == ref['ncsf'] and nmo == ref['nmo']
    np.testing.assert_allclose(result.e_ref, ref['e_ref'], atol=2e-7, rtol=0)
    np.testing.assert_allclose(result.e_tot, ref['e_tot'], atol=2e-7, rtol=0)
    np.testing.assert_allclose(result.oscillator_strength()[1:], ref['f'], atol=1e-6)
    np.testing.assert_allclose(np.abs([result.dipole(0, i) for i in range(1, 4)]).T,
                               ref['mu'], atol=5e-6)
    assert np.all(result.residuals < 1e-9)
    assert np.min(result.reference_weight) > .5
    np.testing.assert_allclose(result.weights.sum(axis=0), 1., atol=1e-12)
    for i in range(4):
        assert abs(np.trace(result.rdm1(i)) - water.mol.nelectron) < 1e-12
        if i:
            assert abs(np.trace(result.rdm1(0, i))) < 1e-12
            np.testing.assert_allclose(result.rdm1(0, i), result.rdm1(i, 0).T, atol=1e-13)
    grid = np.linspace(-5., 30., 4001)
    integral = result.spectrum(grid, fwhm=.2).sum() * (grid[1]-grid[0])
    assert abs(integral - result.oscillator_strength().sum()) < 1e-10


def test_selected_convergence_and_explicit_refs(h4):
    old = None
    ref = [[2, 0], [1, 1], [0, 2]]
    counts = []
    for window in (0., .3, .8, 1., 1.5, np.inf):
        result = ci.kernel(h4, 2, 2, nroots=2, nmo=7, window=window, refs=ref)
        counts.append(result.ncsf)
        if old is not None:
            assert {tuple(x) for x in old.configs} <= {tuple(x) for x in result.configs}
            # Parameter set fixed, so the Ritz values in nested spaces can only decrease.
            assert np.all(result.e_tot <= old.e_tot + 2e-11)
        old = result
    assert len(set(counts)) >= 4
    small = ci.kernel(h4, 2, 2, nroots=2, frozen=1, nmo=7, window=np.inf)
    assert small.ncsf < result.ncsf and np.all(small.configs[:, 0] == 2)
    np.testing.assert_allclose(small.rdm1(1)[0, 0], 2.)
    np.testing.assert_allclose(small.rdm1(0, 1)[0, 0], 0.)
    reduced = ci.kernel(h4, 2, 2, nroots=2, refs=ref[:2])
    assert reduced.nref == 2


def test_separated_triplet_pair_multiplets():
    # Two well-separated, inequivalent H2 units. Coupling the two local
    # triplets must give a degenerate S = 0, 1, 2 manifold. The inequivalent
    # bond lengths keep the canonical fragment orbitals local.
    mol = gto.M(atom='H 0 0 0; H 0 0 .74; H 30 0 0; H 30 0 .89',
                basis='sto-3g', verbose=0)
    data = io.from_rks(dft.RKS(mol, xc='bhandhlyp').run(conv_tol=1e-11), AUX)
    tt = []
    for s, roots in enumerate((20, 15, 1)):
        result = ci.kernel(data, 4, 4, nroots=roots, spin=s)
        four = np.all(result.configs == 1, axis=1)
        # The lowest nearly pure four-open-shell root is the pair of triplets.
        pick = np.flatnonzero(result.weights[four][0] > .999)[0]
        tt.append(result.e_tot[pick])
    np.testing.assert_allclose(tt, tt[-1], atol=2e-10, rtol=0)


def test_ddci2_selection(water):
    sd = ci.kernel(water, 2, 2, nroots=2, nmo=8, window=np.inf)
    dd = ci.kernel(water, 2, 2, nroots=2, nmo=8, window=np.inf, ddci2=True)
    mask = (2-sd.configs[:, :4]).sum(axis=1) + sd.configs[:, 6:].sum(axis=1) <= 2
    np.testing.assert_array_equal(sd.configs[mask], dd.configs)
    assert np.all(sd.e_tot <= dd.e_tot + 1e-10) and sd.ncsf > dd.ncsf


def test_orbital_sign_and_auxiliary_rotation_invariance(water, tmp_path):
    rng = np.random.default_rng(17)
    n, k = water.mol.nao, water.naux
    s = rng.choice([-1., 1.], n)
    signs = np.outer(s, s)
    q = np.linalg.qr(rng.normal(size=(k, k)))[0]
    altered = replace(water, mo_coeff=water.mo_coeff*s, hcore=water.hcore*signs,
                      bkji=(water.bkji @ q)*signs[np.tril_indices(n)][:, None])
    io.write_interface(tmp_path/'water', altered)
    again = io.read_interface(tmp_path/'water')
    left = ci.kernel(water, 4, 4, nroots=4)
    right = ci.kernel(again, 4, 4, nroots=4)
    for key in ('e_ref', 'e_tot', 'weights'):
        np.testing.assert_allclose(getattr(left, key), getattr(right, key), atol=2e-11, rtol=0)
    np.testing.assert_allclose(left.oscillator_strength(), right.oscillator_strength(), atol=1e-10)
    np.testing.assert_allclose(left.dipole(2), right.dipole(2), atol=1e-10)


def test_limits_and_errors(water):
    base = ci.kernel(water, 0, 0, window=0.)
    assert base.e_tot[0] == water.e_tot and base.ncsf == 1
    for args in (dict(spin=3), dict(nroots=21), dict(nmo=6), dict(frozen=4),
                 dict(model='other'), dict(window=-1), dict(max_det=2), dict(backend='typo'),
                 dict(auxbasis='second'), dict(refs=[[2, 2, 1, 0]]), dict(refs=[[2, 2]])):
        with pytest.raises(ValueError):
            ci.kernel(water, 4, 4, **args)
    with pytest.raises(IndexError):
        base.rdm1(-1)
    with pytest.raises(ValueError):
        base.spectrum([1., 2.], fwhm=0.)
