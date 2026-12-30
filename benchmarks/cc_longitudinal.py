"""Fixed-M_S spin response checked by diagonalizations and independent UCCSD fields.

    python -m benchmarks.cc_longitudinal [--gpu]
    python -m benchmarks.cc_longitudinal --case nh2 --fields [--frozen 1]

The optional NH2 sweep performs 392 independent UCCSD calculations per
orbital treatment. Use single-threaded BLAS for these small systems.
"""
import argparse

import numpy as np
from pyscf import ao2mo, cc, gto, lib, scf
from pyscf.data import nist
from scipy.linalg import eigh
from scipy.optimize import root

from electrolites import cc_magnetic

TRIPLET = 'H 0 .1 -.2; H .3 0 1.3; H 1.55 .54 .2'
DOUBLET = 'N .1 0 0; H 0 -1.51 1.13; H .19 1.51 1.13'
K_UNIT = (nist.HARTREE2J/nist.NUC_MAGNETON**2*1e-19
          * (.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4)


def reference(case):
    if case == 'h3':
        mol = gto.M(atom=TRIPLET, unit='bohr', spin=2, charge=1, basis='6-31g', verbose=0)
    else:
        mol = gto.M(atom=DOUBLET, unit='bohr', spin=1, basis='sto-3g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def operators(mol, atom):
    """Obtain contact and dipolar operators by parts from the Coulomb Hessian."""
    with mol.with_rinv_origin(mol.atom_coord(atom)):
        d = mol.intor('int1e_ipiprinv', comp=9)+mol.intor('int1e_iprinvip', comp=9)
    d = (d+d.transpose(0, 2, 1)).reshape(3, 3, mol.nao, mol.nao)
    fc = -np.trace(d, axis1=0, axis2=1)/3
    sd = .5*(d+np.eye(3)[:, :, None, None]*fc)
    return np.stack([fc, sd[0, 0], sd[1, 1], sd[2, 2], sd[0, 1], sd[0, 2], sd[1, 2]])


def triplet_fci(mf):
    """All two-alpha determinants. Return H and both sets of seven matrices."""
    if mf.mol.nelec != (2, 0):
        raise ValueError('expected two alpha electrons')
    c = mf.mo_coeff[0]
    n = c.shape[1]
    g = ao2mo.restore(1, ao2mo.kernel(mf.mol, c), n)
    k, r = np.triu_indices(n, 1)
    i, j = k[:, None], r[:, None]

    def one(x):
        m = c.T @ x @ c
        return (m[i, k]*(j == r)-m[i, r]*(j == k)
                -m[j, k]*(i == r)+m[j, r]*(i == k))

    h = one(mf.get_hcore())+g[i, k, j, r]-g[i, r, j, k]

    def site(atom):
        return np.array([one(x) for x in operators(mf.mol, atom)])

    return h, site(0), site(1)


def spectral(h, first, second):
    e, u = np.linalg.eigh(h)
    if e[1]-e[0] < 1.e-6:
        raise ValueError('the fixed-M_S ground state must be isolated')
    left, right = (u[:, 0] @ (x @ u[:, 1:]) for x in (first, second))
    return e[0], 2*K_UNIT*((left/(e[0]-e[1:])) @ right.T)


def _displaced_uhf(mf, h, eri):
    """Solve the finite-field UHF stationarity equations in a local orbital chart.

    The occupied orbitals are spanned by C_occ + C_vir X. A numerical
    nonlinear root search avoids a total-energy change test at machine
    precision. The final Fock diagonalization must give the same projector.
    """
    ne = mf.mol.nelec
    nao = mf.mol.nao
    sizes = [n*(nao-n) for n in ne]

    def fock(x):
        p, q, density = [], [], []
        for c, n, t in zip(mf.mo_coeff, ne, np.split(x, [sizes[0]])):
            t = t.reshape(nao-n, n)
            occupied = c[:, :n]+c[:, n:] @ t
            p.append(occupied)
            q.append(c[:, n:]-c[:, :n] @ t.T)
            density.append(occupied @ np.linalg.solve(np.eye(n)+t.T @ t, occupied.T))
        d = np.array(density)
        f = h+np.einsum('ijkl,lk->ij', eri, d.sum(0))-np.einsum('ijkl,sjk->sil', eri, d)
        return np.concatenate([(v.T @ w @ u).ravel() for u, v, w in zip(p, q, f)]), d, f

    x = root(lambda t: fock(t)[0], np.zeros(sum(sizes)), tol=1.e-11).x
    r, dm, f = fock(x)
    e, c = zip(*(eigh(block, mf.get_ovlp()) for block in f))
    mf.mo_energy, mf.mo_coeff = np.array(e), np.array(c)
    if not (abs(r).max() < 2.e-12 and abs(dm-mf.make_rdm1()).max() < 2.e-11):
        raise RuntimeError('displaced UHF did not converge to the selected sector')
    return dm


def field_energy(mf, frozen, fixed):
    """Fresh PySCF UCCSD in opposite alpha/beta one-electron fields.

    Subtract the unperturbed HF energy before differencing. For fixed
    orbitals its field-dependent part is linear and drops out exactly.
    """
    class ScaledDIIS(lib.diis.DIIS):
        # Keep tiny changes in the amplitudes above the absolute threshold
        # on the eigenvalues of the DIIS error overlap.
        def update(self, x):
            return super().update(1.e7*x)/1.e7

    h0, dm = mf.get_hcore(), mf.make_rdm1()
    f0 = mf.get_fock(dm=dm)
    eri = mf.mol.intor('int2e')

    def energy(op):
        v = np.array([op, -op])
        shifted = mf.copy()
        shifted.chkfile = None
        shifted.get_hcore = lambda *args: h0+v
        delta_hf = 0.
        if not fixed:
            p = _displaced_uhf(shifted, h0+v, eri)
            delta_hf = .5*np.sum((p-dm)*(f0+mf.get_fock(dm=p)))+np.sum(p*v)
        solver = cc.UCCSD(shifted, frozen=frozen or None)
        solver.diis = ScaledDIIS(solver)
        solver.diis.space = 8
        solver.conv_tol, solver.conv_tol_normt, solver.max_cycle = 5.e-15, 1.e-13, 180
        solver.kernel()
        if not solver.converged:
            raise RuntimeError('displaced UCCSD did not converge')
        return delta_hf+solver.e_corr
    return energy


def finite_fields(energy, first, second, step):
    """Independent four-corner mixed energy differences, all operator pairs."""
    d = []
    for h in (step, step/2):
        result = np.empty((len(first), len(second)))
        for i, x in enumerate(first):
            for j, y in enumerate(second):
                result[i, j] = sum(p*q*energy(h*(p*x+q*y)) for p in (1, -1)
                                   for q in (1, -1))*K_UNIT/(4*h*h)
        d.append(result)
    return d[0], d[1], (4*d[1]-d[0])/3


def run(case, device, fields, modes, step, frozen):
    mf = reference(case)
    if case == 'h3':
        if frozen:
            raise ValueError('the two-electron FCI comparison needs all electrons')
        h, a, b = triplet_fci(mf)
        exact, response = spectral(h, a, b)
        errors = finite_fields(lambda v: np.linalg.eigvalsh(h+v)[0], a, b, step)
    else:
        a, b = (operators(mf.mol, k) for k in (0, 1))
    for mode in modes:
        print(case, device, mode, 'frozen', frozen)
        state = cc_magnetic.solve(mf, orbitals=mode, device=device, tol=1.e-10, frozen=frozen)
        result = cc_magnetic.spin_spin(state, [(0, 1), (1, 0)], terms=('fc', 'sd'),
                                      spin_response='longitudinal')
        q, rev = result['K_spin']
        print('energy', state.e_tot, 'residual', result['residual'])
        print('K operator block\n', q)
        print('max K reciprocity error', abs(q-rev.T).max())
        print('J FC / SD / FC-SD / total [Hz]')
        for name, value in result['J'].items():
            print(name, value[0])
        if case == 'h3':
            print('FCI energy and max K errors', abs(state.e_tot-mf.energy_nuc()-exact),
                  abs(q-response).max())
        elif fields:
            energy = field_energy(mf, frozen, mode == 'unrelaxed')
            print('unperturbed correlation energy error', abs(energy(0.*a[0])-state.e_corr))
            errors = finite_fields(energy, a, b, step)
        else:
            continue
        print('max K errors for h, h/2, extrapolated', step, *[abs(q-x).max() for x in errors])
        print('extrapolated minus analytic\n', errors[-1]-q, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=('h3', 'nh2'), default='h3')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fields', action='store_true')
    parser.add_argument('--modes', nargs='+', choices=('unrelaxed', 'relaxed'),
                        default=('unrelaxed', 'relaxed'))
    parser.add_argument('--step', type=float, default=1.e-3)
    parser.add_argument('--frozen', type=int, default=0)
    args = parser.parse_args()
    run(args.case, 'gpu' if args.gpu else 'cpu', args.fields, args.modes, args.step, args.frozen)
