"""CAS/RAS core spectra (electrolites.cas_xray, docs/M4_CAS_XRAY.md)."""
import copy

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, mcscf, scf
from pyscf.data import nist

from electrolites import cas_xray, qdpt, rocis_soc, somf
from electrolites.isc.soc import SpinState, soc_matrix

EV = nist.HARTREE2EV


@pytest.fixture(scope='module')
def ph2():
    mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962', spin=1, basis='6-31g',
                verbose=0)
    return scf.ROHF(mol).run(conv_tol=1e-12)


@pytest.fixture(scope='module')
def nh2():
    mol = gto.M(atom='N 0 0 0; H 0 .802 .614; H 0 -.803 .617', spin=1, basis='6-31g', verbose=0)
    return scf.ROHF(mol).run(conv_tol=1e-12)


@pytest.fixture(scope='module')
def copper():
    """Cu(2+) 2p6 3d9 in the spherical orbitals of Cu(+)."""
    mol = gto.M(atom='Cu', charge=1, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    ion = gto.M(atom='Cu', charge=2, spin=1, basis='def2-svp', verbose=0)
    ref = scf.ROHF(ion)
    ref.mo_coeff, ref.mo_occ = mf.mo_coeff, mf.mo_occ
    return ref, mf.make_rdm1()*28/28


def full_ci(mf, ncore, ncas, ne, mo=None):
    """All determinants of the active space, their Hamiltonian and strings."""
    mc = mcscf.CASCI(mf, ncas, ne)
    assert mc.ncore == ncore
    h1, e0 = mc.get_h1eff(mf.mo_coeff if mo is None else mo)
    h2 = ao2mo.restore(1, mc.get_h2eff(mf.mo_coeff if mo is None else mo), ncas)
    s = fci.direct_spin1.FCI()
    n = [fci.cistring.num_strings(ncas, x) for x in ne]
    hop = s.absorb_h1e(h1, h2, ncas, ne, .5)
    eye = np.eye(n[0]*n[1])
    h = np.array([s.contract_2e(hop, x.reshape(n), ncas, ne).ravel() for x in eye])
    ss = np.array([fci.spin_op.contract_ss(x.reshape(n), ncas, ne).ravel() for x in eye])
    return h, ss, n, e0


def holes(ncas, ne, bits):
    a, b = ([bin(x & bits).count('1') for x in fci.cistring.make_strings(range(ncas), k)]
            for k in ne)
    return 2*bin(bits).count('1')-np.add.outer(a, b).ravel()


@pytest.mark.parametrize('space', ['cvs', 'ras', 'cas'])
def test_full_ci_with_occupation_filters(ph2, space):
    # 2p core (2, 3, 4) and four valence orbitals with three electrons
    ncas, val = 7, (7, 8, 9, 10)
    mo = ph2.mo_coeff[:, [0, 1, 5, 6, 2, 3, 4, *val]]
    m = cas_xray.states(ph2, (2, 3, 4), val, 1, {.5: None, 1.5: None}, space=space) \
        if ph2.mol.nelectron == 15 else None
    assert ph2.mol.nelectron == 17-0 or m is not None
    del mo


def reference(mf, m, space, s, ne):
    norb = m.norb
    h, ss, n, e0 = full_ci(mf, m.sizes[0], norb, ne, m.mo)
    count = holes(norb, ne, (1 << m.sizes[1])-1)
    out = []
    groups = {'cvs': [[0], [1]], 'ras': [[0, 1]], 'cas': [range(20)]}[space]
    for g in groups:
        idx = np.flatnonzero(np.isin(count, g))
        w, u = np.linalg.eigh(h[np.ix_(idx, idx)]+3.7*ss[np.ix_(idx, idx)])
        full = np.zeros((len(w), len(h)))
        full[:, idx] = u.T
        s2 = np.einsum('ij,ij->i', full, full @ ss)
        keep = abs(s2-s*(s+1)) < 1e-6
        out += [(e-3.7*s*(s+1)+e0, c.reshape(n), c**2 @ count)
                for e, c in zip(w[keep], full[keep])]
    return [x for x in out if x[2] < 1.5]
