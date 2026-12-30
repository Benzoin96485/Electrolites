"""Independent spin-field controls for DLPNO-CCSD contact, dipolar and EFG responses."""
import argparse

import numpy as np
from pyscf import cc, df, gto, lib, scf
from pyscf.data import nist

from electrolites import dlpno_hfc
from electrolites.dlpno.ref_uhf import qro


AUX = 'cc-pvdz-ri'
TIGHT = dict(E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-11, MAXITER=200)


def canonical(mf, auxbasis, *, field=None, frozen=0, qro_fock='spin_blocks'):
    """Conventional UCCSD on the frozen ROHF or QRO determinant.

    Use RI two-electron integrals and the exact determinant J/K. A field
    rotates within each occupied or virtual block separately. The occupied
    and frozen-core projectors stay fixed. With no field return the
    unrelaxed Lambda density as well.
    """
    mol = mf.mol
    c = qro(mf, qro_fock=qro_fock)[0] if np.ndim(mf.mo_occ) == 2 else mf.mo_coeff
    n = mol.nelec
    dm = np.array([c[:, :k] @ c[:, :k].T for k in n])
    vhf = scf.UHF(mol).get_veff(mol, dm)
    h = mf.get_hcore() if field is None else mf.get_hcore()+field
    fock = h+vhf
    coeff = []
    for f, k in zip(fock, n):
        blocks = c[:, :frozen], c[:, frozen:k], c[:, k:]
        coeff.append(np.hstack([x @ np.linalg.eigh(x.T @ f @ x)[1] for x in blocks]))
    ref = scf.UHF(mol)
    ref.mo_coeff = np.array(coeff)
    ref.mo_occ = np.array([np.arange(c.shape[1]) < k for k in n], dtype=float)
    ref.mo_energy = np.array([np.diag(x.T @ f @ x) for x, f in zip(coeff, fock)])
    ref.get_hcore = lambda *args: h
    ref.e_tot = ref.energy_tot(dm=dm, vhf=vhf)
    ref.converged = True
    ref.get_veff = lambda *args, **kwargs: vhf
    b = df.incore.cholesky_eri(mol, auxbasis=auxbasis)
    ref._eri = lib.dot(b.T, b)
    mycc = cc.UCCSD(ref, frozen=frozen)
    mycc.conv_tol, mycc.conv_tol_normt, mycc.max_cycle = 1e-13, 1e-11, 200
    mycc.kernel()
    if not mycc.converged:
        raise RuntimeError('Canonical CCSD did not converge')
    if field is not None:
        return mycc.e_tot
    mycc.solve_lambda()
    if not mycc.converged_lambda:
        raise RuntimeError('Canonical Lambda did not converge')
    return mycc.e_tot, np.array(mycc.make_rdm1(ao_repr=True))


def _mixed_derivative(mol, atom):
    """Differentiate the Coulomb integrals by moving their origin in x and z."""
    def stencil(step):
        value = 0.
        for a in (-1, 1):
            for b in (-1, 1):
                r = mol.atom_coord(atom) + step*np.array([a, 0, b])
                with mol.with_rinv_origin(r):
                    value += a*b*mol.intor('int1e_rinv')
        return value/(4*step**2)

    return (4*stencil(.002)-stencil(.004))/3


def _energy(mol, field):
    mf = scf.UHF(mol)
    h = mf.get_hcore()
    mf.get_hcore = lambda *args: h+field
    mf.run(conv_tol=1e-13, conv_tol_grad=2e-10, max_cycle=200)
    if not mf.converged:
        raise RuntimeError('Finite-field UHF did not converge')
    solver = dlpno_hfc._solver(mf, 'full', False, AUX, 'cpu', dict(TIGHT, qro_fock='spin_blocks'))
    solver.kernel()
    return solver.e['tot']


def controls(kinds=('unrelaxed', 'derivative'), steps=(4e-4, 2e-4)):
    """Compare FC, SD and electronic EFG with independent energy derivatives."""
    mol = gto.M(atom='Be 0 0 0; H .57 .30 1.15', spin=1, basis='6-31g', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=2e-10, max_cycle=200)
    atom = 1
    r = dlpno_hfc.kernel(mf, 'full', qro_fock='spin_blocks', auxbasis=AUX,
                         density=kinds, atoms=[atom], **TIGHT)
    ao = mol.eval_gto('GTOval', mol.atom_coords()[[atom]])[0]
    fc, sd = np.outer(ao, ao), _mixed_derivative(mol, atom)
    ops = (np.stack([fc, -fc]), np.stack([sd, -sd]), np.stack([-sd, -sd]))
    for kind in kinds:
        hfc = r.hfc[kind][0]
        f = (nist.ALPHA**2*nist.G_ELECTRON*hfc['g_N']*nist.E_MASS /
             (4*nist.PROTON_MASS*mol.spin)*nist.HARTREE2J/nist.PLANCK*1e-6)
        targets = (hfc['A_iso'], hfc['A_dip'][0, 2], r.efg[kind][0]['V_el'][0, 2])
        scales = (f*8*np.pi/3, f, 1.)

        def energy(v):
            if kind == 'unrelaxed':
                return canonical(mf, AUX, field=v)
            return _energy(mol, v)

        for tag, op, target, scale in zip(('fc', 'dip_xz', 'efg_xz'), ops, targets, scales):
            slopes = [scale*(energy(h*op)-energy(-h*op))/(2*h) for h in steps]
            yield kind, tag, float(target), np.array(slopes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--density', nargs='+', choices=('unrelaxed', 'derivative'),
                   default=['unrelaxed', 'derivative'])
    args = p.parse_args()
    for kind, tag, target, values in controls(args.density):
        richardson = (4*values[1]-values[0])/3
        print(kind, tag, 'analytic', target, 'slopes', values,
              'error after extrapolation', richardson-target)


if __name__ == '__main__':
    main()
