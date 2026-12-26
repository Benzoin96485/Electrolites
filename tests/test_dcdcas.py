"""DCD-CAS(2): explicit determinant space, exact limits, invariances, ORCA 7.

    python -m pytest tests/test_dcdcas.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pyscf import fci, gto, lib, mcscf, mp, scf
from pyscf.fci import cistring

from electrolites import mrpt2_ref
from electrolites.dcdcas import dcdcas2

BEH2 = 'Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4'
spec = importlib.util.spec_from_file_location(
    'bench_dcdcas', Path(__file__).parents[1] / 'benchmarks' / 'dcdcas.py')
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def cas(ncas, nelecas, spin, atom=BEH2, charge=0, basis='sto-3g'):
    mol = gto.M(atom=atom, basis=basis, spin=spin, charge=charge, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, ncas, nelecas)
    mc.fix_spin_(ss=spin / 2 * (spin / 2 + 1))
    mc.conv_tol = 1e-11
    mc.kernel()
    assert mc.converged
    return mc


def explicit(mc, res, spin):
    """Dress the CASCI matrix with every determinant of the first-order space."""
    b, nc, na = res.blocks[spin], res.ncore, res.ncas
    dm = mc.fcisolver.make_rdm1(mc.ci, na, mc.nelecas)
    ref = mrpt2_ref.Reference(mc.mol, res.mo_coeff, b.ci_cas[..., 0], nc, na, b.nelec,
                              fock_dm1=dm)
    sp = ref.full_space()
    occ = [np.array([[int(s) >> p & 1 for p in range(ref.norb)]
                     for s in cistring.make_strings(range(ref.norb), n)]) for n in ref.nelec]
    n = occ[0][:, None] + occ[1]
    holes, parts = 2 * nc - n[..., :nc].sum(-1), n[..., nc+na:].sum(-1)
    idx = np.flatnonzero((holes + parts > 0) & (holes < 3) & (parts < 3))
    cs = np.array([mrpt2_ref.embed_ci(b.ci_cas[..., j], nc, na, b.nelec, ref.norb)[0]
                   for j in range(len(b.e_cas))])
    hc = sp.apply_2e(ref.h1, ref.eri, cs).reshape(len(cs), -1)
    unit = np.zeros((len(idx), sp.na * sp.nb))
    unit[np.arange(len(idx)), idx] = 1
    h0 = ref.h0_dyall(unit.reshape(-1, sp.na, sp.nb))[0].reshape(len(idx), -1)[:, idx]
    w, u = np.linalg.eigh(h0)
    v = hc[:, idx] @ u
    ham = cs.reshape(len(cs), -1) @ hc.T + np.eye(len(cs)) * mc.mol.energy_nuc() - (v / w) @ v.T
    e, c = np.linalg.eigh(ham)
    delta = np.einsum('ij,i,ij->j', c, b.e_cas - b.e_cas[0], c)
    bias = -sum(delta ** k * ((c.T @ v) ** 2 / w ** (k + 1)).sum(1) for k in (1, 2))
    return ham, e + bias


@pytest.mark.parametrize('ncas,ne,ms,spins', [(2, 2, 0, (0., 1.)), (3, 4, 2, (0., 1.)),
                                              (3, 3, 1, (.5, 1.5))])
def test_explicit_determinants(ncas, ne, ms, spins):
    mc = cas(ncas, ne, ms, charge=ne % 2)
    res = dcdcas2(mc, spins, difference_dedicated=False, order=2)
    for s in spins:
        ham, e = explicit(mc, res, s)
        assert abs(ham - res.blocks[s].hamiltonian).max() < 1e-11
        assert abs(e - res.blocks[s].e_tot).max() < 1e-11


@pytest.mark.parametrize('ncas,ne,ms', [(2, 2, 2), (2, 2, 0), (3, 4, 2), (3, 3, 1)])
def test_ground_state_element_and_fic_nevpt2(ncas, ne, ms):
    """The (0, 0) element is uncontracted NEVPT2. It lies below FIC-NEVPT2
    (Hylleraas), and equals it for two active electrons."""
    mc = cas(ncas, ne, ms, charge=ne % 2)
    res = dcdcas2(mc)
    b = res.blocks[ms / 2]
    ref = mrpt2_ref.Reference(mc.mol, res.mo_coeff, b.ci_cas[..., 0], res.ncore, ncas, b.nelec)
    fic = mrpt2_ref.solve(*ref.build('dyall'), coupled=False, thresh=1e-9)[0]
    e2 = b.hamiltonian[0, 0] - b.e_cas[0]
    assert abs(b.e_cas[0] - mc.e_tot) < 1e-10
    if ne == 2:
        assert abs(e2 - fic) < 1e-9
    else:
        assert 1e-8 < fic - e2 < 1e-5


def test_fci_limit():
    """Without external orbitals the result is FCI for every root."""
    mol = gto.M(atom='H 0 0 0; H 0 0 .8; H 0 .9 0; H .1 1 1', verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, 4, 4).run()
    res = dcdcas2(mc, [0., 1., 2.])
    h, e0 = mc.get_h1eff()
    e = fci.direct_spin1.FCI().kernel(h, mc.get_h2eff(), 4, 4, nroots=36, ecore=e0)[0]
    ours = np.sort(np.concatenate([b.e_tot for b in res.blocks.values()]))
    assert [len(b.e_tot) for b in res.blocks.values()] == [20, 15, 1]
    assert abs(ours - e).max() < 1e-9


def test_separability():
    """A distant closed-shell atom adds its RHF and MP2 energies to the
    difference-dedicated ground state and leaves the spectrum unchanged."""
    a = 'Li 0 0 0; H 0 0 1.6'
    kw = dict(basis='6-31g', verbose=0)
    m1 = mcscf.CASSCF(scf.RHF(gto.M(atom=a, **kw)).run(conv_tol=1e-13), 2, 2)
    m1.conv_tol = 1e-12
    m1.kernel()
    he = scf.RHF(gto.M(atom='He 0 0 0', **kw)).run(conv_tol=1e-13)
    e_he = mp.MP2(he).run().e_tot
    mol = gto.M(atom=a + '; He 0 0 1000', **kw)
    mo = np.zeros((mol.nao, mol.nao))
    n = m1.mol.nao
    mo[:n, 1:n+1] = m1.mo_coeff
    mo[n:, 0], mo[n:, -1] = he.mo_coeff.T
    m2 = mcscf.CASCI(scf.RHF(mol), 2, 2)
    m2.mo_coeff, m2.ci = mo, m1.ci
    x, y = dcdcas2(m1).blocks[0.], dcdcas2(m2).blocks[0.]
    assert abs(y.e_tot - x.e_tot - e_he).max() < 1e-8


def test_orbital_invariance_and_degenerate_roots():
    """Rotations inside core, active and virtual spaces; degenerate roots."""
    mc, dm = bench.reference(bench.load()['O'])
    ref = dcdcas2(mc, [1., 0.], dm_active=dm)
    rng = np.random.default_rng(4)
    mo = mc.mo_coeff.copy()
    for part in (slice(0, 1), slice(1, 5), slice(5, None)):
        k = mo[:, part].shape[1]
        u = np.linalg.qr(rng.normal(size=(k, k)))[0]
        mo[:, part] = mo[:, part] @ u
        if part.start == 1:
            dm = u.T @ dm @ u
    mc.mo_coeff = mo
    rot = dcdcas2(mc, [1., 0.], dm_active=dm)
    # 2s2 2p4: natural occupations of exactly 2 stay in the active space
    assert abs(rot.natural_orbitals(1., 0)[0] - [2, 2, 1, 1]).max() < 1e-10
    for s in (1., 0.):
        assert abs(ref.blocks[s].e_tot - rot.blocks[s].e_tot).max() < 1e-10
    e = rot.blocks[1.].e_tot
    assert np.ptp(e[:3]) < 1e-9
    e = rot.blocks[0.].e_tot
    assert np.ptp(e[:5]) < 1e-9 and e[5] - e[4] > .01      # 1D, 1S


def test_density_fitting():
    """The fitted path with a complete decomposition of the integrals."""
    from pyscf import df
    mc = cas(2, 2, 0)
    w, u = np.linalg.eigh(mc.mol.intor('int2e', aosym='s4'))
    fit = df.DF(mc.mol)
    fit._cderi = (u[:, w > 1e-14] * np.sqrt(w[w > 1e-14])).T
    a, b = (dcdcas2(mc, [0., 1.], density_fit=x) for x in (None, fit))
    for s in (0., 1.):
        assert abs(a.blocks[s].e_tot - b.blocks[s].e_tot).max() < 1e-10


def test_orca_and_spin_orbit():
    data = bench.load()
    for name in ('CH2', 'O', 'LiF 8.0 bohr'):
        d = bench.compare(data[name])
        assert max(d['dressed'], d['corrected']) < 2e-9
        assert d['soc'] < 2e-4 and d['charge'] < 2e-6


def test_orca_spin_dependent():
    """g, hyperfine, spin-spin D tensors, levels and magnetization."""
    data = bench.load()
    d = bench.compare(data['NH2'])
    assert max(d['dressed'], d['corrected']) < 2e-9 and d['soc'] < 3e-4
    assert d['kramers']['g'] < 5e-6 and d['kramers']['a'] < 2e-4
    d = bench.compare(data['CH2 bent'])['triplet']
    assert d['levels'] < 2e-4 and d['d'] < 1e-6 and d['moment'] < 5e-6


def test_avoided_crossing():
    """The dressed states of LiF keep changing character well beyond the
    CASSCF crossing, and the ionic state is stabilized more."""
    data = bench.load()
    weights, gaps = [], []
    for r in ('6.0', '7.0', '7.5', '8.0', '10.0', '14.0'):
        mc, dm = bench.reference(data[f'LiF {r} bohr'])
        res = dcdcas2(mc, dm_active=dm)
        mu = [float(r) * 9 - lib.einsum('ij,ji', mc.mol.intor('int1e_r')[2],
                                        res.make_rdm1(0., k)) for k in (0, 1)]
        assert abs(sum(mu) + float(r)) < .9           # one ionic, one covalent
        weights.append(-mu[0] / float(r))
        gaps.append(np.diff(res.blocks[0.].e_tot[:2])[0])
    assert weights[0] > .7 and weights[-1] < .01
    assert all(x > y for x, y in zip(weights, weights[1:]))
    assert 0 < np.argmin(gaps) < 5


def test_published_lif_gaps():
    """Pathak, Lang and Neese (2017), Table IV: the smallest gap of LiF, CAS(2,2)/
    def2-TZVP, for the four variants, at the printed distances."""
    ref = {5.65: (False, 'e_dressed', .20), 5.80: (False, 'e_tot', .12),
           5.70: (True, 'e_dressed', .18), 5.85: (True, 'e_tot', .13)}
    mo = mol0 = None
    for r in sorted(ref):
        mol = gto.M(atom=f'Li 0 0 0; F 0 0 {r}', basis='def2-tzvp', verbose=0)
        mf = scf.RHF(mol).run()
        mc = mcscf.CASSCF(mf, 2, 2).state_average_([.5, .5])
        mc.fix_spin_(ss=0)
        mc.conv_tol = 1e-9
        if mo is None:                          # F 2p sigma and Li 2s
            sc = abs(mf.get_ovlp() @ mf.mo_coeff)
            p = np.argmax(sc[mol.search_ao_label('F 2pz')][:, :6].sum(axis=0))
            s = np.argmax(sc[mol.search_ao_label('Li 2s')][:, 6:12].sum(axis=0))
            guess = mcscf.sort_mo(mc, mf.mo_coeff, [p + 1, s + 7])
        else:
            guess = mcscf.project_init_guess(mc, mo, prev_mol=mol0)
        mc.kernel(guess)
        assert mc.converged
        mo, mol0 = mc.mo_coeff, mol
        dedicated, energy, gap = ref[r]
        block = dcdcas2(mc, difference_dedicated=dedicated).blocks[0.]
        assert abs(np.diff(getattr(block, energy)[:2])[0] * 27.21139 - gap) < .006


def test_input_checks():
    mc = cas(2, 2, 0)
    for kw in (dict(spins=[.5]), dict(spins=[2.]), dict(order=-1), dict(nfrozen=9),
               dict(dm_active=np.eye(3)), dict(max_det=1)):
        with pytest.raises(ValueError):
            dcdcas2(mc, **kw)
    with pytest.raises(ValueError):
        dcdcas2(mc).make_rdm1(1.)
