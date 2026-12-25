"""Uncontracted MRCI, coupled-pair functionals, DDCI and MRMP2.

The reference is PySCF's FCI code: every vector is written out in the full
determinant space. Only the orbitals and integrals are shared.
    python -m pytest tests/test_mrci.py
"""
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import ao2mo, ci, fci, gto, mp, scf
from scipy.stats import ortho_group

from electrolites import mrci, qdpt
from electrolites.isc.soc import _tdm_blocks

DATA = json.loads((Path(__file__).resolve().parents[1]
                   / 'benchmarks/data/mrci_orca7.json').read_text())['rows']
CH2 = 'C 0 0 0; H 0 .9 .6; H .05 -.88 .62'
LIH = 'Li 0 0 0; H 0 0 1.6'


def close(a, b, tol):
    assert_allclose(a, b, rtol=0, atol=tol)


def mean_field(atom, basis, spin=0, charge=0):
    mol = gto.M(atom=atom, basis=basis, spin=spin, charge=charge, verbose=0)
    return (scf.ROHF if spin else scf.RHF)(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)


def full_map(space):
    """Position and phase of every determinant in the FCI vector. The strings
    are ordered as alpha then beta creators, external ones in front."""
    n, nv = space.ni, space.nv
    norb = n+nv
    index, phase = [], []
    strings = [fci.cistring.make_strings(range(norb), k) for k in space.nelec]
    for x in mrci._SETS:
        ext = {'0': [()], 'ab': [(a, b) for a in range(nv) for b in range(nv)]}.get(
            x, [(a,) for a in range(nv)] if len(x) == 1 else
            list(zip(*np.tril_indices(nv, -1))))
        for code in space.codes[x].tolist():
            for e in ext:
                s = [code & (1 << n)-1, code >> n]
                sign = 1
                for spin, p in reversed(list(zip(x.strip('0'), e))):
                    k, bit = 'ab'.index(spin), 1 << (n+int(p))
                    before = (s[k] & bit-1).bit_count() + (s[0].bit_count() if k else 0)
                    sign *= (-1)**before
                    s[k] |= bit
                i, j = (np.searchsorted(q, z) for q, z in zip(strings, s))
                index.append(i*len(strings[1])+j)
                phase.append(sign)
    assert len(set(index)) == space.size
    # PySCF orders the creators of a string from the highest orbital
    order = (-1)**sum(k*(k-1)//2 for k in space.nelec)
    return np.array(index), np.array(phase)*order


def expand(state):
    index, phase = full_map(state.space)
    na, nb = (fci.cistring.num_strings(state.norb, k) for k in state.nelec)
    out = np.zeros(na*nb)
    out[index] = state.vector*phase
    return out.reshape(na, nb)


def full_hamiltonian(mf, frozen, nelec):
    """c -> H c in the full space of the unfrozen orbitals, and its integrals."""
    mol, c = mf.mol, mf.mo_coeff[:, frozen:]
    n = c.shape[1]
    core = 2*mf.mo_coeff[:, :frozen] @ mf.mo_coeff[:, :frozen].T
    j, k = scf.hf.get_jk(mol, core)
    h = c.T @ (mf.get_hcore()+j-.5*k) @ c
    e0 = mol.energy_nuc()+np.einsum('ij,ji', mf.get_hcore()+.5*(j-.5*k), core)
    eri = ao2mo.kernel(mol, c, compact=False).reshape((n,)*4)
    h2 = fci.direct_spin1.absorb_h1e(h, eri, n, nelec, .5)
    return lambda x: fci.direct_spin1.contract_2e(h2, x, n, nelec), h, eri, e0


SIGMA = [
    (LIH, '6-31g', 0, 0, {'refs': [[2, 0]]}, 2, 2, 0),
    (LIH, '6-31g', 0, 0, {}, 2, 2, 1),
    ('Be 0 0 0; H 0 0 1.3', '6-31g', 1, 1, {}, 3, 3, .5),
    ('Be 0 0 0; H 0 0 1.3', '6-31g', 1, 0, {}, 3, 3, 1.5),
    (CH2, '6-31g', 0, 1, {'excitations': 'ddci3'}, 3, 4, 0),
    (CH2, '6-31g', 0, 1, {'refs': [[2, 2, 0], [2, 1, 1]]}, 3, 4, 1),
]


@pytest.mark.parametrize('atom,basis,spin,frozen,opt,ncas,ne,s', SIGMA)
def test_sigma_and_spin(atom, basis, spin, frozen, opt, ncas, ne, s):
    mf = mean_field(atom, basis, spin)
    r = mrci.kernel(mf, ncas, ne, {s: 1}, frozen=frozen, conv_tol=1e-8, **opt)
    st = r.states[0]
    index, phase = full_map(st.space)
    ham, h, eri, e0 = full_hamiltonian(mf, frozen, st.nelec)
    op = mrci._Operator(st.space, mrci._integrals(mf, mf.mo_coeff, frozen, st.space.ni, None))
    c = np.random.default_rng(3).normal(size=st.space.size)
    x = expand(st)
    full = np.zeros(x.size)
    full[index] = c*phase
    close(op(c), ham(full.reshape(x.shape)).ravel()[index]*phase, 1e-11)
    # the spin penalty is an exact operator
    pure = mrci._Operator(st.space, mrci._integrals(mf, mf.mo_coeff, frozen, st.space.ni, None),
                          spin=s)
    ss = fci.spin_op.contract_ss(full.reshape(x.shape), st.norb, st.nelec).ravel()[index]*phase
    close(pure(c)-op(c), ss-s*(s+1)*c, 1e-11)
    hx = ham(x)
    close(np.vdot(x, hx)+e0, st.energy, 1e-11)
    close(hx.ravel()[index], (st.energy-e0)*x.ravel()[index], 1e-7)
    close(fci.spin_op.spin_square0(x, st.norb, st.nelec)[0], s*(s+1), 1e-10)


def test_densities_and_spin_blocks():
    mf = mean_field(CH2, '6-31g')
    r = mrci.kernel(mf, 3, 4, {0: 2, 1: 1}, frozen=1, conv_tol=1e-8)
    a, b, t = r.states
    xa, xb, xt = (expand(z) for z in r.states)
    n = a.norb
    for p, q, xp, xq in ((a, a, xa, xa), (a, b, xa, xb), (t, t, xt, xt)):
        g = p.spin_blocks(q)
        ref = fci.direct_spin1.trans_rdm1s(xp, xq, n, p.nelec)
        close(g[0, 0], ref[0].T, 1e-12)
        close(g[1, 1], ref[1].T, 1e-12)
    close(t.spin_blocks(a)[0, 1], _tdm_blocks(xt, t.nelec, xa, a.nelec, n)[0, 1], 1e-12)
    close(a.overlap(b), 0, 1e-8)
    g = sum(fci.direct_spin1.trans_rdm1s(xa, xb, n, a.nelec)).T
    with mf.mol.with_common_orig((0, 0, 0)):
        dip = mf.mol.intor('int1e_r')
    c = mf.mo_coeff[:, 1:]
    close(a.dipole(b), -np.einsum('xij,ip,jq,pq->x', dip, c, c, g), 1e-7)


def full_ci(ham, norb, nelec, s, nroots):
    sol = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=s*(s+1), shift=1.)
    sol.nroots, sol.conv_tol, sol.conv_tol_residual = nroots, 1e-13, 1e-8
    e, _ = sol.kernel(ham[1], ham[2], norb, nelec)
    return np.atleast_1d(e)+ham[3]


def test_fci_limits():
    # two correlated electrons: singles and doubles are complete
    mf = mean_field(LIH, 'cc-pvdz')
    n = mf.mo_coeff.shape[1]-1
    roots = {0: 3, 1: 1}
    ham = full_hamiltonian(mf, 1, (1, 1))
    for method in mrci.METHODS[:3]:
        r = mrci.kernel(mf, 4, 2, roots, frozen=1, method=method, conv_tol=1e-9)
        assert r.converged
        for s, ne in ((0, (1, 1)), (1, (2, 0))):
            close([x.e_tot for x in r.states if x.s == s], full_ci(ham, n, ne, s, roots[s]), 1e-9)
    # Pople's correction vanishes for two electrons
    close(mrci.davidson_correction(.9, -.1, 2, 'pople'), 0, 1e-14)
    # complete reference space, without external orbitals
    mf = mean_field('Be 0 0 0; H 0 0 1.3', 'sto-3g', 1)
    r = mrci.kernel(mf, 6, 5, {.5: 2, 1.5: 1})
    ham = full_hamiltonian(mf, 0, (3, 2))
    for s, ne in ((.5, (3, 2)), (1.5, (4, 1))):
        close([x.e_tot for x in r.states if x.s == s],
              full_ci(ham, 6, ne, s, 2 if s == .5 else 1), 1e-9)
        assert all(x.weight > 1-1e-12 for x in r.states)


def test_single_reference_limits():
    mf = mean_field('O 0 0 0; H .1 .76 .6; H 0 -.8 .55', '6-31g')
    closed = {'refs': [[2, 0]], 'frozen': 1}
    r = mrci.kernel(mf, 2, 2, {0: 1}, conv_tol=1e-8, **closed)
    ref = ci.CISD(mf, frozen=1).set(conv_tol=1e-12, conv_tol_normt=1e-8).run()
    close(r.e_tot[0], ref.e_tot, 1e-9)
    close(r.states[0].weight, ref.ci[0]**2, 1e-6)
    e2 = mp.MP2(mf, frozen=1).run().e_tot
    for h0 in ('projected', 'diagonal'):
        for g3 in (False, True):
            close(mrci.mrpt2(mf, 2, 2, {0: 1}, h0=h0, g3=g3, **closed).e_tot[0], e2, 1e-9)
    # open-shell determinant: MRCI space of one triplet configuration
    mf = mean_field(CH2, '6-31g', 2)
    r = mrci.kernel(mf, 2, 2, {1: 1}, frozen=1)
    close(r.states[0].e_ref, mf.e_tot, 1e-10)


def test_functionals():
    mf = mean_field(CH2, '6-31g')
    e = {}
    for method in mrci.METHODS[1:]:
        for reference in ('fixed', 'relaxed'):
            r = mrci.kernel(mf, 2, 2, {0: 1}, frozen=1, method=method, reference=reference,
                            conv_tol=1e-9)
            st = r.states[0]
            g = {'mracpf': 2/6, 'mraqcc': 1-12/30, 'mrcepa(0)': 0}[method]
            index, phase = full_map(st.space)
            ham, _, _, enuc = full_hamiltonian(mf, 1, st.nelec)
            x = expand(st)
            q = np.zeros(x.size)
            q[index] = st.space.external
            q = q.reshape(x.shape)
            hx = ham(x)
            p = x*(1-q)
            e_rel = np.vdot(p, ham(p))/np.vdot(p, p)+enuc
            close(e_rel, st.e_relaxed, 1e-10)
            e0 = st.e_ref if reference == 'fixed' else e_rel
            ec = st.energy-e0
            res = hx + ((1-g)*ec*q + enuc - st.energy)*x
            w = np.vdot(p, p)
            if reference == 'relaxed':          # E0 depends on the coefficients
                res -= (1-g)*(1-w)/w*(ham(p) + (enuc-e0)*p)*(1-q)
            close(res.ravel()[index], 0, 1e-8)
            close((np.vdot(x, hx)+enuc-e0)/(w+g*(1-w)), ec, 1e-10)
            e[method, reference] = st.energy
    ref = mrci.kernel(mf, 2, 2, {0: 1}, frozen=1)
    # g decreases from 1 (CI) over AQCC and ACPF to 0
    order = [ref.e_tot[0]]+[e[m, 'fixed'] for m in ('mraqcc', 'mracpf', 'mrcepa(0)')]
    assert np.all(np.diff(order) < 0)


def test_size_consistency():
    # two-electron fragments at 1000 bohr, one reference configuration
    one = mean_field('H 0 0 0; H 0 0 .74', '6-31g')
    two = mean_field('H 0 0 0; H 0 0 .74; H 0 500 0; H 0 500 .74', '6-31g')
    e1 = mrci.kernel(one, 1, 2, {0: 1}).e_tot[0]
    r = mrci.kernel(two, 2, 4, {0: 1}, conv_tol=1e-8)
    error = {'none': r.e_tot[0]-2*e1}
    for kind in mrci.CORRECTIONS:
        error[kind] = r.corrected(kind)[0]-2*e1
    acpf = mrci.kernel(two, 2, 4, {0: 1}, method='mracpf', conv_tol=1e-8).e_tot[0]
    close(acpf, 2*e1, 1e-8)
    close(mrci.mrpt2(two, 2, 4, {0: 1}).e_tot[0], 2*mrci.mrpt2(one, 1, 2, {0: 1}).e_tot[0], 1e-9)
    assert error['none'] > 5e-4
    assert abs(error['pople']) < .01*error['none']
    # the others overshoot for two electron pairs
    assert error['davidson2'] < error['siegbahn'] < error['davidson1'] < 0


def test_orbital_invariance():
    mf = mean_field(CH2, '6-31g')
    # all configurations of the active space must be references
    args = dict(frozen=1, reject_refs=False)
    n = mf.mo_coeff.shape[1]
    mo = mf.mo_coeff.copy()
    rng = np.random.default_rng(5)
    for a, b in ((1, 3), (3, 5), (5, n)):
        mo[:, a:b] = mo[:, a:b] @ ortho_group.rvs(b-a, random_state=rng)
    for f in (lambda c: mrci.kernel(mf, 2, 2, {0: 2, 1: 1}, mo_coeff=c, conv_tol=1e-8, **args),
              lambda c: mrci.kernel(mf, 2, 2, {0: 1}, method='mracpf', mo_coeff=c,
                                    conv_tol=1e-8, **args),
              lambda c: mrci.kernel(mf, 2, 2, {0: 1}, excitations='ddci2', mo_coeff=c,
                                    conv_tol=1e-8, **args),
              lambda c: mrci.mrpt2(mf, 2, 2, {0: 2, 1: 1}, mo_coeff=c, **args),
              lambda c: mrci.mrpt2(mf, 2, 2, {0: 1, 1: 1}, g3=True, shift=.2, mo_coeff=c,
                                   **args)):
        close(f(mf.mo_coeff).e_tot, f(mo).e_tot, 1e-9)


def test_perturbation_theory():
    # explicit first-order equation with the FCI code
    mf = mean_field(CH2, '6-31g')
    st = mrci.mrpt2(mf, 2, 2, {0: 1}, frozen=1).states[0]
    index, phase = full_map(st.space)
    ham, h, eri, enuc = full_hamiltonian(mf, 1, st.nelec)
    n = st.norb
    shape = expand(st).shape
    ext = st.space.external
    c0 = np.where(ext, 0, st.vector)
    c0 /= np.linalg.norm(c0)

    def full(v):
        out = np.zeros(shape[0]*shape[1])
        out[index] = v*phase
        return out.reshape(shape)
    d = fci.direct_spin1.make_rdm1(full(c0), n, st.nelec)
    f = h+np.einsum('pqrs,rs', eri, d)-.5*np.einsum('prsq,rs', eri, d)

    def fock(v):
        return fci.direct_spin1.contract_1e(f, full(v), n, st.nelec).ravel()[index]*phase
    e0 = np.vdot(d, f)
    v = ham(full(c0)).ravel()[index]*phase*ext
    t = np.where(ext, st.vector, 0)
    t /= c0 @ st.vector
    close(ext*(fock(t)-e0*t)+v, 0, 1e-8)
    close(v @ t+st.e_ref, st.energy, 1e-10)
    # the shift correction restores the energy to first order in the shift
    e = [mrci.mrpt2(mf, 2, 2, {0: 1}, frozen=1, shift=x).e_tot[0]-st.energy for x in (.01, .02)]
    assert abs(e[0]) < 1e-5
    close(e[1]/e[0], 4, .2)


def test_selection():
    mf = mean_field(CH2, '6-31g')
    args = (mf, 3, 4, {0: 1, 1: 1})
    full = mrci.kernel(*args, frozen=1, conv_tol=1e-8)
    error, estimate, size = [], [], []
    for tsel in (1e-4, 1e-5, 1e-7, 1e-14):
        r = mrci.kernel(*args, frozen=1, tsel=tsel, conv_tol=1e-8)
        error.append([s.energy for s in r.states]-full.e_tot)
        estimate.append([s.e_unselected for s in r.states])
        size.append([s.ndet for s in r.states])
    assert np.all(np.diff(error, axis=0) < 0) and np.all(np.diff(size, axis=0) > 0)
    # configurations without a first-order interaction are still missing
    assert np.all(error[-1] < 3e-4)
    assert np.all(abs(np.array(error)+estimate)[0] < .5*np.array(error)[0])
    # selected configurations keep all spin couplings
    st = mrci.kernel(*args, frozen=1, tsel=1e-4).states[0]
    close(fci.spin_op.spin_square0(expand(st), st.norb, st.nelec)[0], 0, 1e-10)
    r = mrci.kernel(*args, frozen=1, tpre=1e-2, conv_tol=1e-8)
    assert r.details[0]['references'] < full.details[0]['references']
    assert np.all(r.e_tot > full.e_tot)
    # only configurations of another symmetry disappear with a tiny threshold
    tiny = mrci.kernel(*args, frozen=1, tpre=1e-20, conv_tol=1e-8).e_tot
    assert np.all((tiny < r.e_tot) & (tiny > full.e_tot) & (tiny < full.e_tot+2e-4))
    # excitation lists are nested subspaces
    e = [mrci.kernel(mf, 3, 4, {0: 1}, frozen=1, excitations=x).e_tot[0]
         for x in ('ddci1', 'ddci2', 'ddci3', 'sd')]
    assert np.all(np.diff(e) < 0)
    assert len(mrci.ras_references(4, 1, 1, 2, 1, 1)) < len(mrci.cas_references(4, 4))


def test_natural_orbitals():
    mf = mean_field(CH2, '6-31g')
    r = mrci.kernel(mf, 2, 2, {0: 1, 1: 1}, frozen=1, conv_tol=1e-8)
    occ, mo, frozen, deleted = mrci.natural_orbitals(r.states, tnat=1e-3)
    close(occ.sum(), 8, 1e-10)
    assert frozen >= 1 and deleted > 0
    s = mf.mol.intor('int1e_ovlp')
    # the active space is unchanged
    p, q = (c[:, 3:5] @ c[:, 3:5].T @ s for c in (mo, mf.mo_coeff))
    close(p, q, 1e-10)
    close(mrci.kernel(mf, 2, 2, {0: 1, 1: 1}, frozen=1, mo_coeff=mo, conv_tol=1e-8).e_tot,
          r.e_tot, 1e-9)
    small = mrci.kernel(mf, 2, 2, {0: 1, 1: 1}, frozen=frozen, mo_coeff=mo[:, :-deleted])
    assert np.all((small.e_tot > r.e_tot) & (small.e_tot < r.e_tot+3e-2))


def test_spin_orbit():
    # valence full CI of two electrons through both routes
    mf = mean_field('Mg 0 0 0; H 0 0 1.7; He 1.6 0 .6', '6-31g', charge=1)
    n = mf.mo_coeff.shape[1]
    roots = {0: 3, 1: 2}
    r = mrci.kernel(mf, 5, 2, roots, frozen=6, conv_tol=1e-9)
    dm = mf.make_rdm1()
    a = mrci.state_interaction(r.states, density=dm)
    b = qdpt.casci(mf, n-6, 2, roots, density=dm)
    close(a.energies, b.energies, 1e-9)
    close(np.linalg.norm(a.soc), np.linalg.norm(b.soc), 1e-9)
    assert np.linalg.norm(a.soc) > 1e-5
    close(np.linalg.norm(a.dipole()), np.linalg.norm(b.dipole()), 1e-6)
    shifted = mrci.state_interaction(r.states, density=dm, correction='davidson1')
    close(shifted.shifts, r.corrected()-r.e_tot, 1e-12)


def test_orca():
    # orbitals of the same RHF, no selection
    rows = {x['method']: x for x in DATA if x['molecule'] == 'ch2'}
    mf = mean_field(CH2, 'cc-pvdz')
    roots = {0: 2, 1: 1}
    r = mrci.kernel(mf, 2, 2, roots, frozen=1, conv_tol=1e-8)
    base = np.array(rows['mrci']['energy'])-np.array(rows['mrci']['corrections'])[:, 1]
    for k, kind in enumerate(mrci.CORRECTIONS):
        close(r.corrected(kind, 'relaxed'), base+np.array(rows['mrci']['corrections'])[:, k+1],
              2e-6)
    close(r.e_tot, base, 2e-6)
    r = mrci.kernel(mf, 2, 2, roots, frozen=1, method='mracpf', reference='relaxed')
    close(r.e_tot, rows['mracpf']['energy'], 1e-8)
    r = mrci.mrpt2(mf, 2, 2, roots, frozen=1, g3=True)
    close(r.e_tot, rows['mp2_g3']['energy'], 1e-6)


def test_fitted_integrals_and_input():
    mf = mean_field(LIH, 'cc-pvdz')
    e = mrci.kernel(mf, 2, 2, {0: 1}).e_tot[0]
    fitted = mrci.kernel(mf, 2, 2, {0: 1}, auxbasis='cc-pv5z-ri').e_tot[0]
    assert 0 < abs(fitted-e) < 1e-4
    for opt in ({'method': 'cisd'}, {'excitations': 'x'}, {'tsel': -1}, {'tpre': 1.},
                {'frozen': 2}, {'refs': [[2, 1]]}, {'refs': [[2, 0, 0]]}, {'backend': 'x'},
                {'unselected': 'x'}, {'reference': 'x'}, {'nelec_corr': 1}):
        with pytest.raises(ValueError):
            mrci.kernel(mf, 2, 2, {0: 1}, **opt)
    for roots in ({}, {.5: 1}, {0: 0}, {0: 9}, {2: 1}):
        with pytest.raises(ValueError):
            mrci.kernel(mf, 2, 2, roots)
    with pytest.raises(ValueError):
        mrci.mrpt2(mf, 2, 2, {0: 1}, h0='x')
    with pytest.raises(ValueError):
        mrci.davidson_correction(.4, -.1, 4, 'davidson2')
    with pytest.raises(MemoryError):
        mrci.kernel(mf, 2, 2, {0: 1}, max_memory=1e-3)


def test_gpu():
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.Device(0).compute_capability
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    mf = mean_field(CH2, 'cc-pvdz')
    args = (mf, 4, 4, {0: 2, 1: 1})
    for opt in ({}, {'method': 'mracpf'}, {'tsel': 1e-5}):
        close(mrci.kernel(*args, frozen=1, backend='gpu', **opt).e_tot,
              mrci.kernel(*args, frozen=1, **opt).e_tot, 1e-9)
    close(mrci.mrpt2(*args, frozen=1, backend='gpu').e_tot,
          mrci.mrpt2(*args, frozen=1).e_tot, 1e-9)
