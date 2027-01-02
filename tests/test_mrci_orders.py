"""MR-ACPF-2a, MRMP3, MRMP4 and the selection by spin functions.

The references are dense matrices in the determinant space, made with PySCF's FCI
code and a separate enumeration of the determinants, and ORCA 7.0.0.
    python -m pytest tests/test_mrci_orders.py
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import fci

from electrolites import mrci
from test_mrci import CH2, close, expand, full_ci, full_hamiltonian, mean_field

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mrci_orders', ROOT/'benchmarks/mrci_orders.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
DATA = json.loads(bench.DATA.read_text())['rows']
CH2P = 'C 0 0 0; H 0 .95 .45; H .05 -.93 .47'


class Dense:
    """All determinants at most doubly excited from a complete active space."""

    def __init__(self, mf, frozen, ncore, ncas, nelec):
        self.ham, self.h, self.eri, self.enuc = full_hamiltonian(mf, frozen, nelec)
        self.n, self.nelec = n, _ = len(self.h), nelec
        occ = [np.array([[int(x) >> p & 1 for p in range(n)] for x in
                         fci.cistring.make_strings(range(n), k)]) for k in nelec]
        self.shape = tuple(map(len, occ))
        total = occ[0][:, None]+occ[1][None]
        self.holes = 2*ncore-total[..., :ncore].sum(axis=-1)
        self.ext = total[..., ncore+ncas:].sum(axis=-1)
        # some reference is within two electron moves: h core holes, p external electrons
        # and, for a complete active space, nothing else
        inside = (self.holes <= 2) & (self.ext <= 2)
        self.index = np.nonzero(inside.ravel())[0]
        self.ref = ((self.holes == 0) & (self.ext == 0)).ravel()[self.index]
        self.H = self.matrix(self.ham)

    def full(self, v):
        out = np.zeros(self.shape[0]*self.shape[1])
        out[self.index] = v
        return out.reshape(self.shape)

    def matrix(self, op):
        return np.array([op(self.full(e)).ravel()[self.index] for e in np.eye(len(self.index))])

    def references(self, s):
        """Eigenstates of the reference CI with spin s."""
        r = np.nonzero(self.ref)[0]
        ss = np.array([fci.spin_op.contract_ss(self.full(e), self.n, self.nelec).ravel()[
            self.index][r] for e in np.eye(len(self.index))[r]])
        e, c = np.linalg.eigh(self.H[np.ix_(r, r)]+10*(ss-s*(s+1)*np.eye(len(r))))
        out = np.zeros((len(c), len(self.index)))
        out[:, r] = c.T
        return e, out

    def fock(self, c0, g3):
        d = fci.direct_spin1.make_rdm1(self.full(c0), self.n, self.nelec)
        f = self.h+np.einsum('pqrs,rs', self.eri, d)-.5*np.einsum('prsq,rs', self.eri, d)
        if g3:
            x = d @ (2*np.eye(self.n)-d)
            f = f-.5*x @ np.einsum('prsq,rs', self.eri, x) @ x
        return d, f


CASES = [(CH2, 0, 0, 2, 2, 0, 2), (CH2P, 1, 1, 1, 1, .5, 2), (CH2, 2, 0, 2, 2, 1, 2)]


def dense(case):
    atom, spin, charge, ncas, ne, s, ncore = case
    mf = mean_field(atom, '6-31g' if charge else 'sto-3g', spin, charge)
    n = 2*ncore+ne
    na = (n+int(2*s))//2
    return mf, (mf, ncas, ne, {s: 1}), Dense(mf, 1, ncore, ncas, (na, n-na))


@pytest.mark.parametrize('case', CASES)
def test_acpf2a(case):
    mf, args, space = dense(case)
    n = sum(space.nelec)
    # four and more electrons: 4/n for at most one external electron, 2/n for two
    g = np.where(space.ext == 2, 2/n, 4/n).ravel()[space.index]
    g[space.ref] = 1
    e0, c0 = space.references(case[5])
    e0, c0, ec = e0[0], c0[0], 0.
    for _ in range(200):
        w, u = np.linalg.eigh(space.H+np.diag((1-g)*ec))
        k = np.argmax(abs(c0 @ u))
        last, ec = ec, w[k]-e0
        if abs(ec-last) < 1e-13:
            break
    st = mrci.kernel(*args, frozen=1, method='mracpf2a', reject_refs=False, conv_tol=1e-9).states[0]
    close(st.energy, e0+ec+space.enuc, 1e-9)
    # value of the functional
    x = u[:, k]
    close((x @ space.H @ x-e0)/(x*x @ g), ec, 1e-10)
    close(fci.spin_op.spin_square0(expand(st), st.norb, st.nelec)[0], case[5]*(case[5]+1), 1e-10)


def test_acpf2a_limits():
    two = mean_field('H 0 0 0; H 0 0 .9', 'cc-pvdz')
    r = mrci.kernel(two, 1, 2, {0: 1}, method='mracpf2a', conv_tol=1e-9)
    close(r.e_tot, full_ci(full_hamiltonian(two, 0, (1, 1)), 10, (1, 1), 0, 1), 1e-9)
    full = mean_field('Be 0 0 0; H 0 0 1.3', 'sto-3g', 1)
    r = mrci.kernel(full, 6, 5, {.5: 1}, method='mracpf2a')
    close(r.e_tot, full_ci(full_hamiltonian(full, 0, (3, 2)), 6, (3, 2), .5, 1), 1e-9)
    # identical closed shells of four electrons far apart: both factors are proportional to
    # 1/n, unlike that of the single excitations in ACPF-2
    one = mean_field('Li 0 0 0; H 0 0 1.6', '6-31g')
    pair = mean_field('Li 0 0 0; H 0 0 1.6; Li 0 500 0; H 0 500 1.6', '6-31g')
    error = {}
    for m in ('mrci', 'mracpf2', 'mracpf2a'):
        a, b = (mrci.kernel(x, k, 2*k, {0: 1}, method=m, conv_tol=1e-7).e_tot[0]
                for x, k in ((one, 1), (pair, 2)))
        error[m] = b-2*a
    assert abs(error['mracpf2a']) < 1e-8
    assert 1e-6 < error['mracpf2'] < .05*error['mrci']


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('h0,g3', [('projected', False), ('projected', True), ('diagonal', False)])
def test_perturbation_series(case, h0, g3):
    mf, args, space = dense(case)
    e_ref, refs = space.references(case[5])
    c0 = refs[0]
    d, f = space.fock(c0, g3)
    if h0 == 'diagonal':
        fock = space.matrix(lambda x: fci.direct_spin1.contract_1e(
            np.diag(np.diag(f)), x, space.n, space.nelec))
    else:
        fock = space.matrix(lambda x: fci.direct_spin1.contract_1e(f, x, space.n, space.nelec))
    # the reference state and the excited determinants
    basis = np.vstack([c0, np.eye(len(c0))[~space.ref]])
    H = basis @ space.H @ basis.T
    H0 = basis @ fock @ basis.T
    H0[0], H0[:, 0] = 0, 0
    H0[0, 0] = np.vdot(d, f)
    V = H-H0
    # recursion psi_n = R [V psi_(n-1) - sum_k E_k psi_(n-k)]
    psi, e = [np.eye(len(H))[0]], [H0[0, 0], V[0, 0]]
    for n in range(1, 4):
        rhs = V @ psi[-1]-sum(e[k]*psi[n-k] for k in range(1, n+1))
        t = np.zeros(len(H))
        t[1:] = np.linalg.solve(H0[1:, 1:]-e[0]*np.eye(len(H)-1), -rhs[1:])
        psi.append(t)
        e.append(V[0] @ t)
    opt = dict(frozen=1, h0=h0, g3=g3, reject_refs=False)
    third, fourth = (mrci.mrpt(*args, order=k, **opt) for k in (3, 4))
    strict = mrci.mrpt(*args, order=4, renormalize=True, **opt)
    s = case[5]
    a = strict.details[s, 0]
    close([a['e2'], a['e3'], a['e4']], e[2:5], 1e-9)
    close(strict.e_tot[0], sum(e[:5])+space.enuc, 1e-9)
    close(third.e_tot[0], sum(e[:4])+space.enuc, 1e-9)
    close(mrci.mrpt2(*args, **opt).e_tot[0], sum(e[:3])+space.enuc, 1e-9)
    close(strict.e_tot-fourth.e_tot, -a['e2']*a['norm'], 1e-12)
    for r in (third, fourth):
        x = expand(r.states[0])
        close(fci.spin_op.spin_square0(x, space.n, space.nelec)[0], s*(s+1), 1e-9)
    if h0 == 'projected' and not g3:
        # derivatives of the lowest energy with respect to the coupling strength
        for step in (.04, .02):
            z = step*np.arange(-5, 6)
            curve = [np.linalg.eigvalsh(H0+k*V)[0]-e[0]-k*e[1] for k in z]
            fit = np.linalg.lstsq((z/step)[:, None]**np.arange(2, 11), curve, rcond=None)[0]
            close(fit[:3]/step**np.arange(2, 5), e[2:5], 1e-6)


def test_series_size_consistency():
    one = mean_field('H 0 0 0; H 0 0 .74', '6-31g')
    two = mean_field('H 0 0 0; H 0 0 .74; H 0 500 0; H 0 500 .74', '6-31g')
    for order, renormalize, ok in ((3, False, True), (4, False, True), (4, True, False)):
        e1, e2 = (mrci.mrpt(x, k, 2*k, {0: 1}, order=order, renormalize=renormalize)
                  for x, k in ((one, 1), (two, 2)))
        if ok:
            # fourth order lacks the normalization term of two electrons
            close(e2.e_tot, 2*e1.e_tot, 1e-8)
        else:
            assert abs(e2.e_tot[0]-2*e1.e_tot[0]) > 1e-4


def test_series_orbital_invariance_and_input():
    mf = mean_field(CH2, '6-31g')
    args = dict(frozen=1, order=4, reject_refs=False)
    mo = mf.mo_coeff.copy()
    rng = np.random.default_rng(5)
    for a, b in ((1, 3), (3, 5), (5, mo.shape[1])):
        mo[:, a:b] = mo[:, a:b] @ np.linalg.qr(rng.normal(size=(b-a, b-a)))[0]
    close(*(mrci.mrpt(mf, 2, 2, {0: 2, 1: 1}, mo_coeff=c, **args).e_tot
            for c in (mf.mo_coeff, mo)), 1e-9)
    for opt in ({'order': 5}, {'shift': .1}, {'h0': 're'}, {'h0': 'x'}, {'renormalize': True},
                {'shift': -1}):
        with pytest.raises(ValueError):
            mrci.mrpt(mf, 2, 2, {0: 1}, **opt)
    with pytest.raises(ValueError):
        mrci.kernel(mf, 2, 2, {0: 1}, selection='x')


@pytest.mark.parametrize('m,s', [(0, 0), (1, .5), (2, 0), (3, .5), (4, 1), (6, 0), (6, 1), (5, 1.5)])
def test_genealogical_functions(m, s):
    t = mrci._genealogical(m, s)
    number = {(0, 0): 1, (1, .5): 1, (2, 0): 1, (3, .5): 2, (4, 1): 3, (6, 0): 5, (6, 1): 9,
              (5, 1.5): 4}[m, s]
    assert len(t) == number
    close(t @ t.T, np.eye(number), 1e-12)
    # eigenfunctions of the spin of the first k shells: S^2 = k(4-k)/4 + sum of transpositions
    for k in range(1, m+1):
        ss = k*(4-k)/4*np.eye(2**m)
        for i in range(k):
            for j in range(i):
                for p in range(2**m):
                    q = p
                    if (p >> i & 1) != (p >> j & 1):
                        q ^= 1 << i | 1 << j
                    ss[p, q] += 1
        z = t @ ss @ t.T
        close(z, np.diag(np.diag(z)), 1e-12)
        spin = (np.sqrt(1+4*np.diag(z))-1)/2
        close(2*spin, np.round(2*spin), 1e-10)
    if m:
        close(np.diag(z), s*(s+1), 1e-12)


def test_selection_rules():
    mf = mean_field(CH2, '6-31g')
    args = (mf, 3, 4, {0: 1, 1: 1})
    e, n = {}, {}
    for rule in mrci.SELECTIONS:
        for all_singles in (True, False):
            r = mrci.kernel(*args, frozen=1, tsel=1e-5, selection=rule, all_singles=all_singles,
                            conv_tol=1e-7)
            e[rule, all_singles] = r.e_tot
            n[rule, all_singles] = np.array(bench.counts(r))
            for st in r.states:
                close(fci.spin_op.spin_square0(expand(st), st.norb, st.nelec)[0],
                      st.s*(st.s+1), 1e-10)
    # one spin function never exceeds the sum over the configuration
    assert np.all(n['csf', False] < n['configuration', False])
    for rule in mrci.SELECTIONS:
        assert np.all(n[rule, False] < n[rule, True])
    # both are the same without a threshold
    close(*(mrci.kernel(*args, frozen=1, selection=rule).e_tot for rule in mrci.SELECTIONS), 1e-12)
    close(e['csf', True], e['configuration', True], 1e-3)


def orca(mol, *methods):
    ref = bench.orbitals(mol)
    for row in DATA:
        if row['molecule'] == mol and row['method'] in methods:
            yield row, bench.compute(ref, row)


@pytest.mark.parametrize('mol', ['bh', 'ch2+', 'ch2'])
def test_orca(mol):
    for row, r in orca(mol, 'mracpf2a', *bench.SERIES):
        assert max(bench.difference(r, row)) < 2e-8


def test_orca_selection():
    for row, r in orca('ch2', 'select'):
        assert bench.counts(r) == row['configurations']
        assert max(bench.difference(r, row)) < 1e-7


def test_orca_sorci():
    row = next(x for x in json.loads((ROOT/'benchmarks/data/mrci_orca7.json').read_text())['rows']
               if (x['molecule'], x['method']) == ('ch2', 'sorci'))
    r = mrci.sorci(mean_field(CH2, 'cc-pvdz'), 2, 2, {0: 2, 1: 1}, frozen=1, selection='csf',
                   conv_tol=1e-8)
    first = r.details['first']
    assert bench.counts(first)+bench.counts(r) == row['configurations']
    close(first.corrected('davidson1', 'relaxed'), row['first'], 1e-8)
    close(r.e_tot, row['energy'], 1e-8)


def test_gpu():
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.Device(0).compute_capability
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    args = (mean_field(CH2, 'cc-pvdz'), 4, 4, {0: 2, 1: 1})
    for opt in ({'method': 'mracpf2a'}, {'tsel': 1e-5, 'selection': 'csf', 'g3': True}):
        close(*(mrci.kernel(*args, frozen=1, backend=x, conv_tol=1e-7, **opt).e_tot
                for x in ('gpu', 'cpu')), 1e-9)
    close(*(mrci.mrpt(*args, order=4, frozen=1, backend=x).e_tot for x in ('gpu', 'cpu')), 1e-9)
