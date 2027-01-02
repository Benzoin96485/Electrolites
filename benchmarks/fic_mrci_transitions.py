"""Spin-resolved FIC transitions and state interaction against full determinants.

Run python -m benchmarks.fic_mrci_transitions [--case water] [--fit] [--probe] [--gpu].
Explicit bit strings and spin lowering check every M component on the host.
"""
import argparse

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.data import nist
from pyscf.fci import cistring

from benchmarks.fic_mrci_response import Comparison
from benchmarks.fic_nevpt_field import BEH2, H2O
from electrolites import somf
from electrolites.fic_mrci_transitions import state_interaction

CASES = {
    'lih': ('Li 0 0 0; H 0 0 1.6', 2, 2, 0),
    'beh2': (BEH2, 2, 2, 1),
    'water': (H2O, 3, 4, 1),
}
METHODS = ('mrci', 'ddci3')


def references(name, fitted, rotated=True):
    atom, na, ne, frozen = CASES[name]
    mol = gto.M(atom=atom, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mf.run(conv_tol=1.e-13)
    if not mf.converged:
        raise ArithmeticError('unconverged benchmark RHF')
    controls = []
    for i, (spin, root) in enumerate(((0, 0), (0, 1), (1, 0))):
        mc = mcscf.CASCI(mf, na, (ne//2+spin, ne//2-spin))
        if not spin:
            mc.fcisolver = fci.direct_spin0.FCISolver(mol)
        mc.canonicalization = False
        mc.fcisolver.nroots = root+1
        mc.fcisolver.conv_tol = 1.e-14
        mo = mf.mo_coeff.copy()
        if i and rotated:
            # Mix the active and external spaces, including a reflection.
            angle = -.027 if spin else .016
            c, s = np.cos(angle), np.sin(angle)
            ix = [mc.ncore, mc.ncore+na]
            mo[:, ix] = mo[:, ix] @ np.array([[-c, s], [s, c]])
        mc.kernel(mo)
        if not np.all(mc.converged):
            raise ArithmeticError('unconverged benchmark CASCI')
        controls.append(Comparison(mc, root=root, nfrozen=frozen))
    return controls


def _state(control, method, *, davidson=False):
    """Independent dense root in an SVD basis, with the raw CAS vector first."""
    sp, x, dims = control.basis
    size = len(x)-(dims['H'] if method == 'ddci3' else 0)
    h = control.central[0][:size, :size]
    e, u = np.linalg.eigh(h)
    root = int(np.argmax(abs(u[0])))
    ci = (u[:, root] @ x[:size]).reshape(sp.na, sp.nb)*np.sign(u[0, root])
    mc = control.mc
    c = mc._scf.mo_coeff
    change = mc.mo_coeff.T @ mc._scf.get_ovlp() @ c
    ci = fci.addons.transform_ci_for_orbital_rotation(ci, sp.norb, sp.nelec, change)
    a, b = [cistring.make_strings(range(sp.norb), k) for k in sp.nelec]
    state = {(int(p) << sp.norb) | int(q): ci[i, j]
             for i, p in enumerate(a) for j, q in enumerate(b)}
    shift = 0.
    if davidson:
        if method != 'mrci':
            raise ValueError('the Davidson correction requires MRCI')
        shift = (1.-u[0, root]**2)*(e[root]-h[0, 0])
    return e[root]+shift+mc.energy_nuc(), state


def _apply(code, p, q):
    """Action of create(p) remove(q) in descending alpha, descending beta order."""
    if not code & (1 << q):
        return None
    after = code ^ (1 << q)
    if after & (1 << p):
        return None
    count = (code >> (q+1)).bit_count() + (after >> (p+1)).bit_count()
    return after | (1 << p), (-1)**count


def _lower(state, n):
    """S-/sqrt(2) for each successive triplet component."""
    out = {}
    for code, v in state.items():
        for p in range(n):
            pair = _apply(code, p, n+p)
            if pair is not None:
                key, sign = pair
                out[key] = out.get(key, 0.)+v*sign/np.sqrt(2.)
    if abs(sum(x*x for x in out.values())-1.) > 1.e-10:
        raise ArithmeticError('invalid triplet component')
    return out


def blocks(left, right, n):
    g = np.zeros((2, 2, n, n))
    overlap = 0.
    for code, v in right.items():
        overlap += left.get(code, 0.)*v
        for q in range(2*n):
            if not code & (1 << q):
                continue
            for p in range(2*n):
                pair = _apply(code, p, q)
                if pair is not None:
                    key, sign = pair
                    g[1-p//n, 1-q//n, p % n, q % n] += left.get(key, 0.)*v*sign
    return overlap, g


def operators(mf, vectors, z):
    """SOC, dipole and Zeeman in a possibly nonorthogonal determinant basis."""
    mol, c = mf.mol, mf.mo_coeff
    n = len(c)
    h = np.zeros((len(vectors), len(vectors)), dtype=complex)
    mu = np.zeros((3, len(vectors), len(vectors)))
    magnetic = np.zeros_like(mu, dtype=complex)
    pos = c.T @ mol.intor_symmetric('int1e_r', comp=3) @ c
    ang = -1j*(c.T @ mol.intor('int1e_cg_irxp', comp=3, hermi=2) @ c)
    zz = c.T @ z @ c
    for i, a in enumerate(vectors):
        for j, b in enumerate(vectors):
            ov, g = blocks(a, b, n)
            sx = (g[0, 1]+g[1, 0])*.5
            sy = (g[0, 1]-g[1, 0])/(2j)
            sz = (g[0, 0]-g[1, 1])*.5
            h[i, j] = 1j*np.sum(zz[0]*sx+zz[1]*sy+zz[2]*sz)
            d = g[0, 0]+g[1, 1]
            mu[:, i, j] = ov*mol.atom_charges() @ mol.atom_coords()-np.sum(pos*d, axis=(1, 2))
            spin = np.array([np.trace(x) for x in (sx, sy, sz)])
            magnetic[:, i, j] = np.sum(ang*d, axis=(1, 2))+nist.G_ELECTRON*spin
    return h, mu, magnetic


def soc_test(mf, singlet, triplet, states, z, shifts=None, *, solve=state_interaction,
             energies=None):
    """Check all four components of the explicit singlet-triplet model."""
    t0 = _lower(triplet, len(mf.mo_coeff))
    vectors = (singlet, triplet, t0, _lower(t0, len(mf.mo_coeff)))
    h, mu, magnetic = operators(mf, vectors, z)
    so = solve(states, z, shifts=shifts)
    v = so.vectors
    err_h = np.max(abs(h-so.soc))
    err_mu = np.max(abs(mu-v @ so.dipole(np.zeros(3)) @ v.conj().T))
    err_g = np.max(abs(magnetic-v @ so.zeeman(np.zeros(3)) @ v.conj().T))
    if energies is None:
        energies = [s.e_tot for s in states]
    energies = np.asarray(energies)+so.shifts
    h += np.diag(np.repeat(energies-energies.min(), [1, 3]))
    field = np.array([.23, -.31, .78])
    applied = h + (nist.BOHR_MAGNETON/nist.HARTREE2J)*np.einsum('x,xij->ij', field, magnetic)
    target = np.linalg.eigvalsh(applied)-np.linalg.eigvalsh(h)[0]
    actual = so.magnetic_response(200., field, origin=np.zeros(3))
    return so, np.array([err_h, err_mu, err_g, np.max(abs(actual.levels_eh-target))])


def check(controls, method, backend='cpu', probe=False):
    results = [p.solve(method, backend) for p in controls]
    mf = controls[0].mc._scf
    c = mf.mo_coeff
    ref = [_state(p, method) for p in controls]
    energy = max(abs(r.e_tot-e) for r, (e, _) in zip(results, ref))
    targets = []
    for i in range(3):
        for j in range(3):
            tr = results[i].transition(results[j])
            ov, g = blocks(ref[i][1], ref[j][1], len(c))
            targets.append([abs(ov-tr.overlap), np.max(abs(c @ g @ c.T-tr.spin_blocks(True)))])
    if probe:
        a = np.random.default_rng(235).normal(size=(3, len(c), len(c)))
        z = (a-a.swapaxes(-1, -2))*1.e-4
    else:
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    _, errors = soc_test(mf, ref[0][1], ref[2][1], [results[0], results[2]], z)
    return results, z, np.r_[energy, np.max(targets, axis=0), errors]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for case in args.case or CASES:
        controls = references(case, args.fit)
        for method in METHODS:
            roots, _, errors = check(controls, method, 'gpu' if args.gpu else 'cpu', args.probe)
            print(case, method, 'singlet overlap', roots[0].transition(roots[1]).overlap,
                  'errors', errors, flush=True)
            if not np.all(errors < 1.e-7):
                raise ArithmeticError('inconsistent transition or state interaction')
