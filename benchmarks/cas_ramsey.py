"""Independent spinor spectrum and split-level finite fields for I07 CASCI.

Run with python -m benchmarks.cas_ramsey --fields --gpu. Use --large for a
separate direct-CI timing. Small model spaces here exercise the equations,
not the basis convergence of experimental J couplings.
"""
import argparse
from itertools import combinations, product
from time import perf_counter

import numpy as np
from pyscf import ao2mo, dft, gto, scf
from pyscf.data import nist

from electrolites import cas_ramsey

KU = (nist.HARTREE2J*(nist.E_MASS/(2*nist.PROTON_MASS))**2*nist.ALPHA**4
      /nist.NUC_MAGNETON**2*1.e-19)
H3 = 'H 0 0 0; H 1.7 -.23 .3; H .2 1.9 .4'
NH2 = 'N 0 0 0; H 1.7 -.23 .3; H .2 1.9 .4'
CH2 = 'C 0 0 0; H 1.9 -.23 .3; H .2 1.9 .4'
# atom, basis, charge, 2S, ncas, nelecas, target across spins
CASES = {'singlet': (H3, '6-31g', 1, 0, 6, 2, 0),
         'doublet': (NH2, '6-31g', 0, 1, 4, 3, 0),
         'triplet': (H3, '6-31g', 1, 2, 6, 2, 1),
         'carbene': (CH2, '6-31g', 0, 2, 4, 4, 0),
         'quartet': (H3, 'sto-3g', 0, 3, 3, 3, 2)}


def reference(case):
    atom, basis, charge, spin, n, ne, root = CASES[case]
    mol = gto.M(atom=atom, basis=basis, charge=charge, spin=spin, unit='Bohr', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf, n, ne, root


def _operators(n, ne):
    """Direct bit occupations of 2n spin orbitals, without fixed M or CI links."""
    det = [sum(1 << i for i in c) for c in combinations(range(2*n), ne)]
    ind = {v: i for i, v in enumerate(det)}
    t = np.zeros((2*n, 2*n, len(det), len(det)))
    for j, occ in enumerate(det):
        for q in range(2*n):
            if not occ & (1 << q):
                continue
            after = occ ^ (1 << q)
            for p in range(2*n):
                if after & (1 << p):
                    continue
                i = ind[after | (1 << p)]
                sign = sum((after & ((1 << k)-1)).bit_count() for k in (p, q))
                t[p, q, i, j] = (-1)**sign
    ms = np.array([ne-2*(d >> n).bit_count() for d in det])
    return t, ms


def _grid(mol, c, level):
    """Integrate both vector potentials on an atom-centred real-space mesh."""
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.build()
    dso = np.zeros((3, 3, c.shape[1], c.shape[1]))
    for start in range(0, len(grid.weights), 8192):
        sl = slice(start, start+8192)
        r = grid.coords[sl]
        v = dft.numint.eval_ao(mol, r) @ c

        def potential(k):
            x = r-mol.atom_coord(k)
            return np.cross(np.eye(3)[:, None], x/np.linalg.norm(x, axis=1)[:, None]**3)
        prod = np.einsum('xgi,ygi->xyg', potential(0), potential(1))
        dso += np.einsum('xyg,g,gi,gj->xyij', prod, grid.weights[sl], v, v, optimize=True)
    return dso


def spinor(mf, n, ne, root, level=6):
    """Full determinant Hamiltonian, Pauli matrices and independent AO operators."""
    mol = mf.mol
    nc = (mol.nelectron-ne)//2
    c = mf.mo_coeff[:, :nc+n]
    v = c[:, nc:]
    t, ms = _operators(n, ne)
    scalar = t[:n, :n]+t[n:, n:]
    # Explicit integrals over both core and active orbitals, including
    # exchange with doubly occupied spectators.
    h = c.T @ mf.get_hcore() @ c
    g = ao2mo.restore(1, ao2mo.kernel(mol, c), len(h))
    ec = mol.energy_nuc()+2*np.trace(h[:nc, :nc])
    f = h.copy()
    for i in range(nc):
        f += 2*g[i, i]-g[:, i, i]
        for j in range(nc):
            ec += 2*g[i, i, j, j]-g[i, j, j, i]
    g = g[nc:, nc:, nc:, nc:]
    h = np.einsum('pq,pqij->ij', f[nc:, nc:]-.5*np.einsum('pqqs->ps', g), scalar)
    h += .5*np.einsum('pqrs,pqik,rskj->ij', g, scalar, scalar, optimize=True)
    single = np.where(ms == ne % 2)[0]
    e0 = np.linalg.eigvalsh(h[np.ix_(single, single)])[root]
    e, u = np.linalg.eigh(h)
    cluster = np.flatnonzero(abs(e-e0) < 1.e-8)
    if len(cluster) != mol.spin+1:
        raise ValueError(f'expected {mol.spin+1} roots in cluster, got {len(cluster)}')
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])

    def site(k):
        # Traced and traceless pieces of the Coulomb Hessian by parts.
        with mol.with_rinv_origin(mol.atom_coord(k)):
            a = mol.intor('int1e_ipiprinv', comp=9)+mol.intor('int1e_iprinvip', comp=9)
            pso = -1j*mol.intor_asymmetric('int1e_prinvxp', comp=3)
        a = (a+a.swapaxes(-2, -1)).reshape(3, 3, mol.nao, mol.nao)
        fc = -np.einsum('aaij,bc->bcij', a, np.eye(3))/3

        def project(x):
            return np.einsum('xpab,pst,satbij->xij', v.T @ x @ v, pauli,
                             t.reshape(2, n, 2, n, len(e), len(e)), optimize=True)

        ops = dict(fc=project(fc), sd=project(.5*(a+fc)),
                   pso=np.einsum('xpq,pqij->xij', v.T @ pso @ v, scalar))
        ops['total'] = sum(ops.values())
        return ops

    diam = _grid(mol, c, level)
    dso = np.einsum('xypq,pqij->xyij', diam[:, :, nc:, nc:], scalar)
    dso += 2*np.einsum('xypp,ij->xyij', diam[:, :, :nc, :nc], np.eye(len(e)))
    return h, e, u, e0+ec, cluster, site(0), site(1), dso


def spectral(model):
    """All intermediate spinors outside the isolated target space."""
    _, e, u, _, cluster, left, right, dso = model
    v = u[:, cluster]
    q = np.delete(np.arange(len(e)), cluster)
    denom = np.mean(e[cluster])-e[q]

    def mixed(a, b):
        x = u[:, q].T @ left[a] @ v
        y = u[:, q].T @ right[b] @ v
        return 2*np.einsum('xki,yki,k->xy', x.conj(), y, 1/denom).real/len(cluster)

    parts = {t: mixed(t, t) for t in ('fc', 'sd', 'pso')}
    parts['fc_sd'] = mixed('fc', 'sd')+mixed('sd', 'fc')
    parts['dso'] = np.trace(v.T @ dso @ v, axis1=2, axis2=3)/len(cluster)
    parts['total'] = mixed('total', 'total')+parts['dso']
    return {t: KU*x for t, x in parts.items()}


def fields(model, step, terms=('fc', 'sd', 'fc_sd', 'pso', 'dso', 'total')):
    """Follow the split cluster in complex non-collinear nuclear fields."""
    h, e, u, _, cluster, left, right, dso = model
    h = h-np.eye(len(e))*np.mean(e[cluster])
    min_overlap = 1.

    def pair(x, y, z=0.):
        nonlocal min_overlap
        energies = []
        for a, b in product((-1, 1), repeat=2):
            val, vec = np.linalg.eigh(h+step*(a*x+b*y)+a*b*step**2*z)
            s = np.linalg.svd(u[:, cluster].T @ vec[:, cluster], compute_uv=False)
            min_overlap = min(min_overlap, s.min()**2)
            energies.append(a*b*val[cluster].mean())
        return KU*sum(energies)/(4*step**2)

    result = {t: np.empty((3, 3)) for t in terms}
    for t, m in result.items():
        for i, j in np.ndindex(3, 3):
            if t == 'fc_sd':
                m[i, j] = (pair(left['fc'][i], right['sd'][j])
                           + pair(left['sd'][i], right['fc'][j]))
            elif t == 'dso':
                m[i, j] = pair(0., 0., dso[i, j])
            else:
                z = dso[i, j] if t == 'total' else 0.
                m[i, j] = pair(left[t][i], right[t][j], z)
    if min_overlap < .99:
        raise RuntimeError('field too large for cluster tracking')
    return result, min_overlap


def _timed(mf, n, ne, root, backend, solver, **options):
    if backend == 'gpu':
        import cupy
        cupy.cuda.get_current_stream().synchronize()
    start = perf_counter()
    out = cas_ramsey.spin_spin(mf, n, ne, [(0, 1)], backend=backend,
                               solver=solver, root=root, **options)
    if backend == 'gpu':
        cupy.cuda.get_current_stream().synchronize()
    calls = sum(s['matvecs'] for s in out['sectors'].values())
    size = max(s['size'] for s in out['sectors'].values())
    print(f"{backend:3} {solver:9} {perf_counter()-start:.3f} s, D={size}, "
          f"{out['memory_mb']:.2f} MB est., {calls} products, E={out['e_tot']:.12f}, "
          f"gap={out['gap']:.8g} Eh, residuals {out['state_residual']:.2g} "
          f"{out['residual']:.2g}, K(z−xy)={out['spin_isotropy_error']:.2g}, "
          f"K(FC)={out['K_fc'][0]:.9f}, J(FC)={out['J_fc'][0]:.9f} Hz")
    return out


def _errors(actual, expected):
    return ' '.join(f'{t}={abs(actual[t]-x).max():.3g}' for t, x in expected.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    parser.add_argument('--fields', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--level', type=int, default=6)
    args = parser.parse_args()
    devices = ('cpu', 'gpu') if args.gpu else ('cpu',)
    for case in args.cases:
        print(case)
        mf, n, ne, root = reference(case)
        model = spinor(mf, n, ne, root, args.level)
        exact = spectral(model)
        ref = _timed(mf, n, ne, root, 'cpu', 'dense')
        print('spinor E diff %.3g Eh, K diff' % (model[3]-ref['e_tot']),
              _errors(ref['K'], exact))
        print('K(FC,z) by M', ref['K_spin_ms'][:, 1, 0, 0, 0])
        for device in devices:
            for solver in ('dense', 'iterative'):
                if solver == 'dense' and device == 'cpu':
                    continue
                test = _timed(mf, n, ne, root, device, solver)
                print('vs CPU dense', _errors(test['K'], ref['K']))
        if args.fields:
            # Tighter steps for the low-lying singlet in CH2 and the strong
            # orbital response on nitrogen. No derivative is reused here.
            h = {'doublet': .0003, 'carbene': .00015}.get(case, .0006)
            values = []
            for step in (h, .5*h):
                u, overlap = fields(model, step)
                print(f'field {step:g} min overlap² {overlap:.9f}, K diff',
                      _errors(u, ref['K']))
                values.append(u)
            rich = {t: (4*values[1][t]-values[0][t])/3 for t in exact}
            print('extrapolated K diff', _errors(rich, ref['K']))
    if args.large:
        mf = reference('doublet')[0]
        for n, ne, kw in ((8, 7, {}), (10, 9, {'terms': 'fc'})):
            print(f'NH2 CAS({ne},{n})', kw)
            ref = _timed(mf, n, ne, 0, 'cpu', 'iterative', **kw)
            if args.gpu:
                test = _timed(mf, n, ne, 0, 'gpu', 'iterative', **kw)
                print('vs CPU iterative', _errors(test['K'], ref['K']))


if __name__ == '__main__':
    main()
