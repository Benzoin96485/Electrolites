"""Correlated effective Hamiltonians in CAS spin-orbit coupling and magnetism."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto, mcscf, scf
from pyscf.data import nist

from electrolites import mrci, qdpt
from electrolites import mrpt2_ref as R
from electrolites.cas_magnetic import MODELS, CASReference
from electrolites.dcdcas import dcdcas2
from electrolites.isc.soc import SpinState
from electrolites.kramers import kramers_tensors, spin_operator, hyperfine_integrals

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'benchmarks'))
CM, GE = nist.HARTREE2WAVENUMBER, nist.G_ELECTRON
OPTIONS = {'xdw-caspt2': {'zeta': 50.}}
FAST = [m for m in MODELS if not m.startswith('fic-') or m == 'fic-nevpt2']


@pytest.fixture(scope='module')
def radical():
    mol = gto.M(atom='N 0 0 0.1; H 0.1 1.6 -0.9; H 0 -1.4 -1.0', unit='B', spin=1,
                basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    return CASReference(mf, 3, 3, {1.5: 1, .5: 3})


@pytest.fixture(scope='module')
def carbon():
    """Spherical orbitals, 3P, 1D and 1S."""
    mf = scf.addons.frac_occ(scf.RHF(gto.M(atom='C', basis='6-31g', verbose=0)))
    mf.run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, 3, (2, 0)).state_average_([1/3]*3)
    mc.conv_tol, mc.conv_tol_grad = 1e-12, 1e-7
    mc.kernel()
    assert mc.converged
    return CASReference(mf, 3, 2, {1: 3, 0: 6}, mo_coeff=mc.mo_coeff)


def rotated(ref):
    """The same reference with mixed degenerate roots."""
    import copy
    new = copy.copy(ref)
    new.sectors = {}
    rng = np.random.default_rng(4)
    for nelec, st in ref.sectors.items():
        n = 3 if len(st) == 3 else 5
        u = np.linalg.qr(rng.normal(size=(n, n)))[0]
        new.sectors[nelec] = [SpinState(st[0].s, sum(x*o.highest for x, o in zip(c, st)), nelec,
                                        ref.ncas, st[0].energy) for c in u.T] + st[n:]
    return new


def test_effective_hamiltonians_against_determinants(radical):
    """QD-NEVPT2 and FIC-NEVPT2 on the host from first-order vectors in the full CI space."""
    ref, options = radical, dict(metric='molcas', thresh=1e-10, dthresh=0.)
    states = ref.sectors[2, 1]
    refs = [R.Reference(ref.mol, ref.mo, st.highest, ref.ncore, 3, (2, 1)) for st in states]
    sp, b = refs[0].full_space(), np.zeros((3, 3))
    for j, x in enumerate(refs):
        s, h, v = x.build('dyall')
        psi = R.first_order(s, h, v, x.vectors(), coupled=False)
        hpsi = sp.apply_2e(x.h1, x.eri, psi.reshape(1, sp.na, sp.nb)).ravel()
        b[:, j] = [y.c0.ravel() @ hpsi for y in refs]
    e = np.diag([st.energy for st in states])
    r = ref.interaction('qd-nevpt2', contraction='fic', **options)
    assert abs(r.metadata['effective_hamiltonian'][.5] - e - .5*(b + b.T)).max() < 1e-8
    assert abs(b - np.diag(np.diag(b))).max() > 1e-4
    d = ref.interaction('fic-nevpt2', **options)
    assert abs(d.shifts[1:] - np.diag(b)).max() < 1e-8


def test_special_cases(radical):
    ref = radical
    args = ref.mf, 3, 3, ref.roots
    for model, pt2 in (('cas', None), ('sc-nevpt2', 'sc-nevpt2')):
        old, new = qdpt.casci(*args, pt2=pt2), ref.interaction(model)
        assert abs(old.energies - new.energies).max() < 1e-12
        for b in (0., 7.):
            assert abs(old.powder_moment(4., b) - new.powder_moment(4., b)) < 1e-9
    # the strongly contracted energies of two codes
    qd = ref.interaction('qd-nevpt2').metadata['effective_hamiltonian'][.5]
    assert abs(np.diag(qd) - new.shifts[1:] - [st.energy for st in ref.sectors[2, 1]]).max() < 1e-7
    res = dcdcas2(ref.solver((2, 1)), [1.5, .5], dm_active=ref.dm_active)
    z = ref.cas.z_act
    old, new = res.spin_orbit(z, ref.roots), ref.interaction('dcd-cas2')
    assert abs(old.energies - new.energies).max() < 1e-10
    r = mrci.kernel(ref.mf, 3, 3, ref.roots, mo_coeff=ref.mo)
    old, new = mrci.state_interaction(r.states, density=ref.cas.density), ref.interaction('mrci')
    assert abs(old.energies - new.energies).max() < 1e-10


@pytest.mark.parametrize('model', ['qd-nevpt2', 'ms-caspt2', 'xms-caspt2', 'xdw-caspt2',
                                   'dcd-cas2'])
def test_rotated_states_in_all_properties(radical, model):
    """Levels in a field and A A^T from operators in the original CASCI roots."""
    if model == 'dcd-cas2':                      # needs the whole spin blocks
        ref = CASReference(radical.mf, 3, 3, {1.5: 1, .5: 8})
    else:
        ref = radical
    r, base = ref.interaction(model, **OPTIONS.get(model, {})), ref.cas
    h = np.array(base.soc)
    for s, x in r.metadata['effective_hamiltonian'].items():
        assert abs(r.metadata['rotation'][s] - np.eye(len(x))).max() > 1e-3 or s == 1.5
        for m in np.arange(-s, s + 1):
            k = [i for i, (_, t, n) in enumerate(base.labels) if (t, n) == (s, m)]
            u = r.metadata['rotation'][s]
            if model == 'dcd-cas2':             # DCD-CAS(2) solves the CASCI itself
                x = (u * (r.shifts + [st.energy for st in r.states])[[
                    i for i, st in enumerate(r.states) if st.s == s]]) @ u.T
                p = [np.sign(np.sum(_dcd_roots(ref)[s][..., i] * st.highest))
                     for i, st in enumerate(ref.sectors[int(1.5+s), int(1.5-s)])]
                x = x * np.outer(p, p)
            h[np.ix_(k, k)] += x
    h -= r.offset * np.eye(len(h))
    zeeman = base.vectors @ base.zeeman() @ base.vectors.conj().T
    mu = nist.BOHR_MAGNETON / nist.HARTREE2J
    for field in ([0., 0., 0.], [3., -4., 6.]):
        e = np.linalg.eigvalsh(h + mu * np.einsum('k,kij->ij', field, zeeman))
        x = np.linalg.eigvalsh(np.diag(r.relative_energies)
                               + mu * np.einsum('k,kij->ij', field, r.zeeman()))
        assert abs(e - x).max() * CM < 1e-6
    # only the spin part of A, times tr(sigma sigma) = 2
    v = np.linalg.eigh(h)[1][:, :2]
    _, dip, con = hyperfine_integrals(ref.mol, 0, base.active)
    op = dip + 8*np.pi/3 * np.einsum('kl,pq->klpq', np.eye(3), con)
    a = v.conj().T @ spin_operator(base, op) @ v
    w = r.vectors[:, :2]
    b = w.conj().T @ spin_operator(r, op) @ w
    aa, bb = (np.einsum('kij,lji->kl', y, y) for y in (a, b))
    assert abs(aa - bb).max() < 1e-8


def _dcd_roots(ref):
    res = dcdcas2(ref.solver((2, 1)), [1.5, .5], dm_active=ref.dm_active)
    return {s: b.ci_cas for s, b in res.blocks.items()}


def test_no_correlation():
    """No core and virtual orbitals, and an infinite level shift."""
    mol = gto.M(atom='B', basis='sto-3g', spin=1, verbose=0)
    mf = scf.addons.frac_occ(scf.ROHF(mol)).run(conv_tol=1e-12)
    ref = CASReference(mf, 5, 5, {.5: 3, 1.5: 1})
    for model in FAST:
        r = ref.interaction(model, **OPTIONS.get(model, {}))
        assert abs(r.energies - ref.cas.energies).max() < 1e-8, model
        assert abs(r.magnetic_response(20.).susceptibility_cm3_mol
                   - ref.cas.magnetic_response(20.).susceptibility_cm3_mol).max() < 1e-6, model


def test_large_shift(radical):
    for model in ('caspt2', 'caspt2-k', 'ms-caspt2', 'xms-caspt2', 'xdw-caspt2'):
        change = []
        for shift in (1e3, 2e3):
            r = radical.interaction(model, shift=shift, **OPTIONS.get(model, {}))
            change.append(abs(r.energies - radical.cas.energies).max())
        assert change[0] < 1e-3 and change[0] / change[1] == pytest.approx(2, rel=.05), model


def test_atom(carbon):
    """J levels of 3P, Lande factor, and rotations of the roots."""
    other = rotated(carbon)
    for model in FAST:
        options = OPTIONS.get(model, {})
        r = carbon.interaction(model, **options)
        j = np.split(r.levels_cm, [1, 4, 9])
        assert max(np.ptp(x) for x in j[:3]) < .05, model
        # J = 2 with M_J: g_J = 3/2 up to g_e and spin mixing
        m = np.linalg.eigvalsh(r.zeeman()[2, 4:9, 4:9])
        assert m == pytest.approx((1 + GE) / 2 * np.arange(-2, 3), abs=5e-3 if model == 'mrci' else 1e-3), model
        if model in ('cas', 'dcd-cas2', 'mrpt2-re', 'mrci'):
            x = other.interaction(model, **options)
            assert abs(x.levels_cm - r.levels_cm).max() < 1e-3, model
            assert max(np.ptp(y) for y in np.split(r.levels_cm, [1, 4, 9, 14])) < 1e-3, model
    # contracted models split 1D
    bad = other.interaction('caspt2')
    assert bad.metadata['degeneracy_error_cm'] > 1
    good = other.interaction('caspt2', average_degenerate=True)
    assert np.ptp(good.levels_cm[9:14]) < 1e-5
    assert good.metadata['degeneracy_error_cm'] == pytest.approx(
        bad.metadata['degeneracy_error_cm'], abs=1e-3)


def test_linear_molecule():
    """2Pi of OH alone: Omega = 3/2 has g = (0, 0, 2 L + g_e), 1/2 has |g_e - 2 L|."""
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31g', spin=1, verbose=0)
    mf = scf.addons.frac_occ(scf.ROHF(mol)).run(conv_tol=1e-12)
    mo = mf.mo_coeff
    ref = CASReference(mf, 2, 3, {.5: 2}, mo_coeff=mo)
    for model in FAST:
        r = ref.interaction(model, **OPTIONS.get(model, {}))
        e = r.levels_cm
        assert max(e[1] - e[0], e[3] - e[2]) < 1e-6 and e[2] > 50, model
        c = ref.cas.active
        lz = 1. if model == 'mrci' else abs((c.T @ mol.intor('int1e_cg_irxp')[2] @ c)[0, 1])
        for first, ref_g in ((0, GE + 2*lz), (2, abs(GE - 2*lz))):
            g = np.sort(abs(kramers_tensors(r, first, origin=(0, 0, 0)).g.values))
            assert g == pytest.approx([0, 0, ref_g], abs=1e-6), model


def test_moment_from_free_energy(radical):
    r = radical.interaction('xms-caspt2')
    mu, b = nist.BOHR_MAGNETON / nist.HARTREE2J, np.array([.5, -1., 2.])
    exact = r.magnetic_response(3., b).moment_mu_b
    for h in (2e-3, 1e-3):
        num = [-(r.magnetic_response(3., b + h*k).free_energy_eh
                 - r.magnetic_response(3., b - h*k).free_energy_eh) / (2*h*mu)
               for k in np.eye(3)]
        assert abs(num - exact).max() < 1e-6


def test_given_hamiltonian_and_spin_spin(radical):
    r = radical.interaction('ms-caspt2')
    x = radical.interaction(r.metadata['effective_hamiltonian'])
    assert abs(x.energies - r.energies).max() < 1e-11
    assert x.with_spin_spin().relative_energies.shape == r.relative_energies.shape
    y = radical.interaction({1.5: [-55.], .5: [-55.3, -55.1, -55.05]})
    assert abs(np.sort(y.energies)[0] + 55.3) < 1e-6


def test_orca():
    """ORCA 7.0.0, same orbitals. QD-NEVPT2 with remixed states in ORCA too."""
    from cas_magnetic import MODEL, compare, mixed_basis, reference
    data = json.loads((ROOT / 'benchmarks/data/cas_magnetic_orca7.json').read_text())
    limits = {'energy': 3e-7, 'levels': 6e-2, 'moment': 3e-6, 'chiT': 2e-4, 'D': 6e-7,
              'ggT': 3e-6, 'A': 1e-4}
    for name in ('ch2', 'h2cn'):
        cas = reference(name)
        for key in ('qd', 'fic', 'caspt2'):
            r = cas.interaction(MODEL[key][0])
            err = compare(r, data[name][key])
            if name == 'h2cn' and key == 'qd':
                # ORCA keeps the hyperfine integrals of the CASCI roots
                assert err['A'] > .05
                err['A'] = compare(mixed_basis(r, cas.cas), data[name][key])['A']
            assert all(v < limits[k] for k, v in err.items()), (name, key, err)


def test_input_checks(radical):
    for bad in (dict(model='mp2'), dict(model='caspt2-k', fock='average'),
                dict(model='xdw-caspt2'), dict(model='caspt2', typo=1),
                dict(model='qd-nevpt2', average_degenerate=True), dict(model='cas', nfrozen=1),
                dict(model={.5: [1., 2., 3.]}), dict(model='mrci', method='mracpf')):
        with pytest.raises(ValueError):
            radical.interaction(**bad)
    with pytest.raises(ValueError):
        CASReference(radical.mf, 3, 3, {.5: 1}, pt2='sc-nevpt2')


def test_gpu(radical, carbon):
    """GPU against the host, and MS-MR XMS-CASPT2 for mixed degenerate roots."""
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
        cp.zeros(1)
    except Exception:
        pytest.skip('no GPU')
    for model in ('fic-nevpt2', 'qd-nevpt2', 'caspt2', 'caspt2-k', 'ac0', 'nevpts', 'ms-caspt2',
                  'xms-caspt2', 'mrci'):
        a, b = (radical.interaction(model, backend=x) for x in ('cpu', 'gpu'))
        assert abs(a.energies - b.energies).max() < 1e-8, model
    a, b = (x.interaction('xms-caspt2', msmr=True, backend='gpu')
            for x in (carbon, rotated(carbon)))
    assert abs(a.levels_cm - b.levels_cm).max() < 1e-2
    assert max(np.ptp(y) for y in np.split(a.levels_cm, [1, 4, 9, 14])) < 1e-2
