"""FIC-MRCI, CEPA(0), ACPF, AQCC: determinant space, CISD, FCI, ORCA 7.

    python -m pytest tests/test_fic_mrci.py
"""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import ci, fci, gto, mcscf, scf

from electrolites import fic_mrci as F
from electrolites import mrpt2_ref

BEH2 = 'Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4'
WATER = 'O 0 0 0; H 0 .76 -.5; H 0 -.8 -.45'
DATA = Path(__file__).parents[1] / 'benchmarks' / 'data' / 'fic_mrci_orca7.json'


def casci(atom, ncas, nelecas, spin=0, charge=0, basis='sto-3g', nroots=1):
    mol = gto.M(atom=atom, basis=basis, spin=spin, charge=charge, verbose=0)
    mc = mcscf.CASCI(scf.ROHF(mol).run(conv_tol=1e-12), ncas, nelecas)
    mc.fix_spin_(ss=spin / 2 * (spin / 2 + 1))
    mc.fcisolver.conv_tol = 1e-13
    mc.fcisolver.nroots = nroots
    mc.kernel()
    return mc


def projected(mc, mo, c0, nf):
    """Build H in the span of E_pq E_rs |0> as determinant vectors."""
    ref = mrpt2_ref.Reference(mc.mol, mo, c0, mc.ncore - nf, mc.ncas,
                              mc.nelecas, nfrozen=nf)
    sp, basis = ref.full_space(), []
    for v in ref.vectors().values():
        if len(v):
            w, u = np.linalg.eigh(v @ v.T)
            basis.append((u[:, w > 1e-6] / np.sqrt(w[w > 1e-6])).T @ v)
    b, zero = np.concatenate(basis), ref.c0.ravel()

    def ham(x):
        return sp.apply_2e(ref.h1, ref.eri, x.reshape(-1, sp.na, sp.nb)).reshape(x.shape)
    h0 = ham(zero[None])[0]
    a, v, e0 = b @ ham(b).T, b @ h0, zero @ h0
    return (a, v, e0), sp, ref, zero, b


def solve_projected(a, v, e0, lam):
    ec = 0.
    for _ in range(200):
        x = np.linalg.solve(a - (e0 + lam * ec) * np.eye(len(a)), -v)
        last, ec = ec, v @ x
        if abs(last - ec) < 1e-13:
            return ec, x
    raise AssertionError('determinant solver failed to converge')


def explicit(mc, res, method):
    c0 = res._space.data.string._half[()]
    problem, sp, ref, zero, b = projected(mc, res.mo_coeff, c0, res.nfrozen)
    # Table III of Saitow et al. Use the number of *correlated* electrons
    # and evaluate the functional independently of the production helper.
    n = mc.mol.nelectron - 2 * res.nfrozen
    lam = {'mrci': 1., 'cepa0': 0., 'acpf': 2. / n, 'aqcc': (4.*n - 6.) / (n*(n-1))}[method]
    ec, x = solve_projected(*problem, lam)

    def rdm(psi):
        psi = psi.reshape(sp.na, sp.nb)
        r = range(ref.norb)
        return np.array([[np.vdot(psi, sp.apply(p, q, psi)) for q in r] for p in r])
    d0, n = rdm(zero), x @ x
    return ec, d0 + (rdm(zero + x @ b) - (1 + n) * d0) / (1 + lam * n)


@pytest.mark.parametrize('atom,ncas,ne,spin,charge,nf,root,method', [
    (BEH2, 2, 2, 0, 0, 0, 0, 'mrci'), (BEH2, 3, 3, 1, 1, 0, 0, 'cepa0'),
    ('N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45', 2, 3, 1, 0, 1, 0, 'acpf'),
    (WATER, 3, 4, 0, 0, 0, 0, 'aqcc')])
def test_explicit_determinants(atom, ncas, ne, spin, charge, nf, root, method):
    mc = casci(atom, ncas, ne, spin, charge)
    res = F.fic_mrci(mc, method, nfrozen=nf, conv_tol=1e-7)
    assert res.converged and abs(res.e_ref - mc.e_tot) < 1e-9
    e, dm = explicit(mc, res, method)
    ours = res.make_rdm1()
    assert abs(res.e_corr - e) < 1e-11
    assert abs(ours[nf:, nf:] - dm).max() < 1e-6
    assert abs(np.trace(ours) - mc.mol.nelectron) < 1e-9
    assert abs(res.natural_orbitals()[0].sum() - mc.mol.nelectron) < 1e-9


def test_cisd_limit():
    """A doubly occupied active orbital gives CISD, including its density."""
    mc = casci(WATER, 1, 2)
    res = F.fic_mrci(mc, conv_tol=1e-7)
    ref = ci.UCISD(mc._scf)
    ref.conv_tol = 1e-13
    ref.kernel()
    assert abs(res.e_tot - ref.e_tot) < 1e-10
    c, dm = mc._scf.mo_coeff, sum(ref.make_rdm1())      # UCISD
    assert abs(res.make_rdm1(ao_repr=True) - c @ dm @ c.T).max() < 1e-6


@pytest.mark.parametrize('ncas,spin', [(1, 0), (2, 2)])
def test_two_electron_fci(ncas, spin):
    """One reference CSF and two electrons: MRCI is exact."""
    mc = casci('H 0 0 0; H 0 0 .9', ncas, 2, spin, basis='6-31g')
    solver = fci.addons.fix_spin_(fci.FCI(mc._scf), ss=spin / 2 * (spin / 2 + 1))
    solver.conv_tol = 1e-13
    assert abs(F.fic_mrci(mc).e_tot - solver.kernel()[0]) < 1e-9


def test_active_rotation():
    """A rotation of active orbitals only relabels |0>."""
    mc = casci(BEH2, 3, 4)
    e = F.fic_mrci(mc, 'acpf').e_tot
    mo = mc.mo_coeff.copy()
    u = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    mo[:, 1:4] = mo[:, 1:4] @ u
    mc.kernel(mo)
    assert abs(F.fic_mrci(mc, 'acpf').e_tot - e) < 1e-9


def ch2_reference():
    case = json.loads(DATA.read_text())['CH2 STO-3G']
    mol = gto.M(atom=case['atom'], unit='B', basis=case['basis'], verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol), 2, 2)
    mc.fix_spin_(ss=0)
    mc.kernel(np.array(case['mo']))
    return mc, case


def test_orca():
    mc, case = ch2_reference()
    for calc in case['calculations']:
        r = F.fic_mrci(mc, calc['method'], nfrozen=calc['nfrozen'])
        assert r.converged
        e = r.e_tot + (r.e_davidson if calc['davidson'] else 0.)
        assert abs(e - calc['e_tot']) < 3e-9


def test_orca_aqcc_convention():
    """Discriminate Saitow Table III from the fraction printed after (3.163)."""
    mc, case = ch2_reference()
    records = {c['nfrozen']: c['e_tot'] for c in case['calculations'] if c['method'] == 'aqcc'}
    assert set(records) == {0, 1}
    for nf, target in records.items():
        # Raw archived orbitals, no call to the production solver.
        problem = projected(mc, mc.mo_coeff, mc.ci, nf)[0]
        n = mc.mol.nelectron - 2*nf
        table = (4*n - 6) / (n*(n-1))
        printed = (1 - (n-3)*(n-2)) / (n*(n-1))

        def delta(lam):
            return mc.e_tot + solve_projected(*problem, lam)[0] - target

        assert abs(delta(table)) < 1.e-9
        assert -1.2e-3 < delta(printed) < -1.e-3
        if nf:
            # Counting the frozen electrons would instead give N=8.
            assert -1.5e-4 < delta(26/56) < -1.4e-4


def test_input_checks():
    mc = casci(BEH2, 2, 2)
    for args, kw in ((('ccsd',), {}), ((), dict(max_cas=1)), ((), dict(nfrozen=9)),
                     ((), dict(root=3)), ((), dict(backend='x')), ((), dict(thresh=0.))):
        with pytest.raises(ValueError):
            F.fic_mrci(mc, *args, **kw)
    mc.ci = np.eye(2)[::-1].copy()
    with pytest.raises(ValueError):
        F.fic_mrci(mc)
