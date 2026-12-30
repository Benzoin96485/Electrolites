"""Small integral-model controls for the LiH RI-based ctPBE comparison.

Use two electrons in two active spatial orbitals. The reference is an
independent orbital optimization of the two lowest singlets. Different
integral assignments below are diagnostics for the printed ORCA switches.
"""
import itertools

import numpy as np
from scipy.linalg import expm
from scipy.optimize import root

from benchmarks.ct_mcpdft_gradient import CASES, mesh, reference
from electrolites import ct_mcpdft


def optimize_reference(mc, assignment):
    """J/K with inactive, and all-active repulsion, respectively (0 exact, 1 fit)."""
    n, ao = mc.mol.nao, mc.mo_coeff
    if (mc.ncore, mc.ncas, mc.nelecas) != (1, 2, (1, 1)):
        raise ValueError('this independent two-singlet control requires the LiH CAS(2,2)')
    gao = mc.mol.intor('int2e')
    gfit = mc.with_df.ao2mo(np.eye(n), compact=False).reshape(gao.shape)
    operators = [gao, gfit]
    labels = [0, 1, 1] + [2]*(n-3)
    p, q = np.where(np.subtract.outer(labels, labels) > 0)
    singlet = np.array([np.diag([1., 0.]), np.diag([0., 1.]), np.fliplr(np.eye(2))/np.sqrt(2.)])
    dc = np.diag([2., 0., 0.])
    hcore = mc.get_hcore()
    eye = np.eye(2)

    def evaluate(params, final=False):
        skew = np.zeros((n, n))
        skew[p, q], skew[q, p] = params, -params
        c = ao @ expm(skew)
        occ = c[:, :3]
        h = c.T @ hcore @ occ
        g = [np.einsum('abcd,ai,bj,ck,dl->ijkl', eri, c, occ, occ, occ, optimize=True)
             for eri in operators]
        j, k, active = (g[t] for t in assignment)
        f = h + 2*j[:, :, 0, 0] - k[:, 0, 0, :]
        ecore = mc.mol.energy_nuc() + h[0, 0] + f[0, 0]
        f = f[1:3, 1:3]
        full = (np.einsum('ac,bd->abcd', f, eye) + np.einsum('ac,bd->abcd', eye, f)
                + active[1:3, 1:, 1:, 1:].transpose(0, 2, 1, 3))
        matrix = np.einsum('iab,abcd,jcd->ij', singlet, full, singlet)
        e, rotation = np.linalg.eigh(matrix)
        vectors = np.einsum('ki,kab->iab', rotation[:, :2], singlet)
        if final:
            return c, e[:2] + ecore, vectors, np.array(g)[:, :3]
        # The constrained orbital residual includes all three differentiated tensors.
        d = dc.copy()
        d[1:, 1:] = np.einsum('iab,icb->ac', vectors, vectors)
        tj = (d-.5*dc)[:, :, None, None] * dc
        tk = -.5*tj.swapaxes(1, 2)
        ta = np.zeros_like(tj)
        ta[1:, 1:, 1:, 1:] = .5*np.einsum('iac,ibd->abcd', vectors, vectors)
        force = np.zeros((n, n))
        force[:, :3] = 2*h @ d
        for eri, t in ((j, tj), (k, tk), (active, ta)):
            t = .5*(t+t.swapaxes(0, 1))
            t = .5*(t+t.swapaxes(2, 3))
            t = .5*(t+t.transpose(2, 3, 0, 1))
            force[:, :3] += 4*eri.reshape(n, -1) @ t.reshape(3, -1).T
        return (force-force.T)[p, q]

    opt = root(evaluate, np.zeros(len(p)), tol=1.e-10)
    if max(abs(opt.fun)) > 1.e-10:
        raise RuntimeError(opt.message)
    return evaluate(opt.x, final=True)


def controls(level=5):
    """Compare separate final Hartree choices after each orbital solution."""
    mc = reference(**CASES['sa'], auxbasis='def2-universal-jkfit')
    grid = mesh(mc.mol, level, build=True)
    for model in itertools.product((0, 1), repeat=3):
        c, e, vectors, g = optimize_reference(mc, model)
        h = c[:, :3].T @ mc.get_hcore() @ c[:, :3]
        roots = []
        for ci in vectors:
            d = np.diag([2., 0., 0.])
            d[1:, 1:] = 2 * ci @ ci.T
            dm2 = 2*np.einsum('ac,bd->abcd', ci, ci)
            xc = ct_mcpdft.on_top_xc(mc, c, d[1:, 1:], dm2, grid, 'PBE')[:2].sum()
            base = mc.mol.energy_nuc() + (h*d).sum() + xc
            hartree = .5*np.einsum('ipqrs,pq,rs->i', g, d, d)
            # A mixed integral transformation treats just the active
            # part with A and retains J for all terms involving the core.
            j, _, active = model
            mixed = hartree[j] + .5*np.einsum('pqrs,pq,rs->',
                                              (g[active]-g[j])[1:, 1:, 1:, 1:],
                                              d[1:, 1:], d[1:, 1:])
            roots.append(base + np.append(hartree, mixed))
        yield model, e.mean(), np.array(roots)


if __name__ == '__main__':
    for flags, cas, two in controls():
        print(''.join(map(str, flags)), f'{cas:.12f}', *(f'{v:.12f}' for v in two.T.ravel()))
