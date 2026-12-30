"""Test integral assignments for the ORCA 7 LiH CAS-srDFT energy shifts.

The directional RI-J equation in this diagnostic uses a nonsymmetric
operator in AO pair space. Its fixed point differs from the stationary
point of the symmetrized Coulomb quadratic. The production variational
derivative keeps symmetric fits for each operator.
"""
import argparse

import numpy as np
from pyscf import df
from scipy.linalg import expm
from scipy.optimize import root

from benchmarks.cas_srdft_roots_ri_orca import AUX, exact, load


def optimize(sr, fit_active=True, fit_j=False):
    """Independent three-CSF fixed point for each active and Coulomb assignment."""
    mol = sr.base.mol
    c0 = sr.mo_coeff
    n = mol.nao
    if (sr.mc.ncore, sr.mc.ncas, sr.mc.nelecas) != (1, 2, (1, 1)):
        raise ValueError('this control requires a doubly occupied core and two active electrons')
    if not np.array_equal(sr.weights, [.5, .5]):
        raise ValueError('expected a two-state equal average')
    aux = df.addons.make_auxmol(mol, AUX)
    aux_lr = df.addons.make_auxmol(sr.mc.mol, AUX)
    b = df.incore.aux_e2(mol, aux).reshape(n*n, -1)
    b_lr = df.incore.aux_e2(sr.mc.mol, aux_lr).reshape(n*n, -1)
    x = np.linalg.solve(aux.intor_symmetric('int2c2e'), b.T)
    g = sr.mc.mol.intor('int2e')
    robust = b_lr @ x + (b_lr @ x).T - x.T @ aux_lr.intor_symmetric('int2c2e') @ x
    ga = robust.reshape(g.shape) if fit_active else g
    half = (b_lr @ x).T
    gj = half.reshape(g.shape) if fit_j else g
    short_eri = (mol.intor('int2e')-g).reshape(n*n, -1)
    # This directional field uses a full Coulomb fit on the output side.
    srj = b @ x - half - short_eri
    active_change = b @ x - robust - short_eri
    h = sr.mc.h_bare
    labels = [0, 1, 1]+[2]*(n-3)
    i, j = np.where(np.subtract.outer(labels, labels) > 0)
    singlets = np.array([np.diag([1., 0.]), np.diag([0., 1.]), np.fliplr(np.eye(2))/np.sqrt(2.)])
    t1, t2 = np.einsum('kab,iab->ik', singlets, np.array(sr.ci))
    vectors = np.einsum('ik,kab->iab', [t1, t2, np.cross(t1, t2)], singlets)
    dc = np.diag([2., 0., 0.])
    eye = np.eye(2)

    def short(d):
        eh, ex, v, _ = sr._short_range(d, np.zeros_like(d))
        if fit_j:
            shift = (srj @ d.ravel()).reshape(n, n)
            return eh+ex+.5*(d*shift).sum(), v+shift
        return eh+ex, v

    def evaluate(parameters, final=False):
        k = np.zeros((n, n))
        k[i, j] = parameters[:-2]
        c = c0 @ expm(k-k.T)
        t = np.zeros((3, 3))
        t[2, :2] = parameters[-2:]
        u = np.einsum('ki,kab->iab', expm(t-t.T), vectors)
        occ = c[:, :3]
        a = np.array([dc, dc])
        a[:, 1:, 1:] = 2*u[:2] @ u[:2].transpose(0, 2, 1)
        d = a.mean(axis=0)
        mean = occ @ d @ occ.T
        e, v = short(mean)

        def transform(eri):
            return np.einsum('abcd,ai,bj,ck,dl->ijkl', eri, c, occ, occ, occ, optimize=True)

        gj1, gk1, ga1 = map(transform, (gj, g, ga))
        f = c.T @ (h+v) @ occ
        core = f + 2*gj1[:, :, 0, 0] - gk1[:, 0, 0, :]
        ecore = mol.energy_nuc()+core[0, 0]+f[0, 0]
        fc = core[1:3, 1:]
        mat = (np.einsum('ac,bd->abcd', fc, eye) + np.einsum('ac,bd->abcd', eye, fc)
               + ga1[1:3, 1:, 1:, 1:].transpose(0, 2, 1, 3))
        fci = np.einsum('iab,abcd,jcd->ij', u, mat, u)
        if final:
            levels, r = np.linalg.eigh(fci[:2, :2])
            ci = np.einsum('ki,kab->iab', r, u[:2])
            lin = levels+ecore+e-(mean*v).sum()
            ss = []
            for value, w in zip(lin, ci):
                one = dc.copy()
                one[1:, 1:] = 2*w @ w.T
                matrix = occ @ one @ occ.T
                delta_ss = 0.
                if fit_active:
                    p = matrix-2*occ[:, 0, None]*occ[None, :, 0]
                    # Replace the active short-range J and K with the
                    # full fit minus the robust active LR integral.
                    change = active_change
                    delta_ss += .5*p.ravel() @ change @ p.ravel()
                    if fit_j:
                        delta_ss -= .5*p.ravel() @ srj @ p.ravel()
                        # Use the directional core field in the mixed
                        # active-inactive block, with core on the right.
                        delta_ss += .5*p.ravel() @ (srj-srj.T) @ (matrix-p).ravel()
                    exch = change.reshape(g.shape).swapaxes(1, 2).reshape(n*n, -1)
                    delta_ss -= sr.functional.hyb*.25*p.ravel() @ exch @ p.ravel()
                ss.append(value+short(matrix)[0]-e-((matrix-mean)*v).sum()+delta_ss)
            return np.r_[lin.mean(), ss, lin]

        tj = (d-.5*dc)[:, :, None, None]*dc
        tk = -.5*tj.swapaxes(1, 2)
        ta = np.zeros_like(tj)
        ta[1:, 1:, 1:, 1:] = .5*np.einsum('iac,ibd->abcd', u[:2], u[:2])
        field = np.zeros((n, n))
        field[:, :3] = 2*f @ d
        for eri, z in [(gj1, tj), (gk1, tk), (ga1, ta)]:
            z = .5*(z+z.swapaxes(0, 1))
            z = .5*(z+z.swapaxes(2, 3))
            z = .5*(z+z.transpose(2, 3, 0, 1))
            field[:, :3] += 4*eri.reshape(n, -1) @ z.reshape(3, -1).T
        return np.r_[(field-field.T)[i, j], fci[2, :2]]

    opt = root(evaluate, np.zeros(len(i)+2), tol=1.e-9)
    if not np.max(abs(opt.fun)) < 1.e-9:
        raise RuntimeError(opt.message)
    return evaluate(opt.x, final=True)


def compare(xc, level=4):
    """Yield optimized and ORCA shifts relative to each program's exact run."""
    sr = exact.reference(xc, level)
    base = np.r_[sr.e_tot, sr.e_states_ss, sr.e_states]
    original, table = exact.load(), load()
    center = original[xc]['points'][2]
    if abs(optimize(sr, False, False)-base).max() > 1.e-9:
        raise ValueError('the independent singlet calculation did not recover the exact baseline')
    for mode in ('NoRI', 'RIJONX'):
        values = optimize(sr, True, mode == 'RIJONX')
        row = table[xc][mode]
        observed = [row['average']-center['average'], *np.subtract(row['roots'], center['roots'])]
        ci = 'CI-'+xc
        if ci in table:
            observed.extend(np.subtract(table[ci][mode]['roots'], original[ci]['points'][2]['roots']))
        yield mode, (values-base)[:len(observed)]*1.e6, np.array(observed)*1.e6


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--level', type=int, default=4)
    args = p.parse_args()
    for name in ['srPBE', 'srPBE0']:
        for mode, predicted, observed in compare(name, args.level):
            print(name, mode, 'model, ORCA and residual (microhartree)',
                  predicted, observed, predicted-observed, flush=True)
