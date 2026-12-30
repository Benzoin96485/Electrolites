"""Exact-spin SOC checks in all N-electron determinants of tiny systems.

python -m benchmarks.soc_projection
python -m benchmarks.soc_projection --timing
"""
from itertools import combinations
from math import sqrt

import numpy as np
from pyscf import gto, scf
from pyscf.data import nist
from scipy.linalg import block_diag
from scipy.sparse import csr_matrix

from benchmarks.soc_multiplets import Determinants
from electrolites import soc_response
from electrolites._population import host


CH2 = 'C 0 0 .1058; H 0 .991 -.3174; H 0 -.991 -.3174'


def _pairs(det):
    """Remove an ordered pair p<q with the fermionic sign in a_q a_p."""
    pairs = list(combinations(range(2*det.n), 2))
    index = {p: i for i, p in enumerate(pairs)}
    rest, rows, cols, signs = {}, [], [], []
    for col, occ in enumerate(det.basis):
        for i, j in combinations(range(len(occ)), 2):
            spec = occ[:i]+occ[i+1:j]+occ[j+1:]
            group = rest.setdefault(spec, len(rest))
            rows.append(group*len(pairs)+index[occ[i], occ[j]])
            cols.append(col)
            signs.append((-1)**(i+j-1))
    remove = csr_matrix((signs, (rows, cols)), shape=(len(rest)*len(pairs), len(det.basis)))
    return remove, np.asarray(pairs).T


def _hamiltonian(det, mol, c, states, shift):
    """Apply the electronic Hamiltonian via explicit one- and two-body strings."""
    h1 = c.T @ np.kron(np.eye(2), scf.hf.get_hcore(mol)) @ c
    n = len(c)
    coeff = c.reshape(2, mol.nao, n)
    products = np.einsum('xmp,xnr->prmn', coeff, coeff).reshape(n*n, -1)
    g = (products @ mol.intor('int2e').reshape(mol.nao**2, -1) @ products.T).reshape((n,)*4)
    remove, (p, q) = _pairs(det)
    pair_eri = g[p[:, None], p, q[:, None], q]-g[p[:, None], q, q[:, None], p]
    d = remove @ states
    v = pair_eri @ d.reshape(-1, len(p), states.shape[1])
    sigma = det.one(h1) @ states+remove.T @ v.reshape(d.shape)
    return sigma+(mol.energy_nuc()-shift)*states


def _project(det, space, out, minus):
    """Exact spectral polynomial, evaluated in the full Fock sector."""
    raw = []
    n = sum(det.nelec)
    smax = .5*min(n, 2*det.n-n)
    for change, root in out.input_roots:
        if not root:
            v = np.zeros(len(det.basis))
            v[det.ref] = 1.
        else:
            v = det.state(change, host(space.sectors[change]._x[root-1]))
        s = .5*space._mol.spin+change
        for j in np.arange(s+1, smax+.5):
            v -= minus @ (minus.T @ v)/(j*(j+1)-s*(s+1))
        raw.append(v)
    return np.stack(raw, axis=1)


def _somf(mol, dm, method):
    """Sum point nuclei and contract the explicit four-index Breit–Pauli tensor."""
    z = np.zeros((3, mol.nao, mol.nao))
    for i, charge in enumerate(mol.atom_charges()):
        with mol.with_rinv_at_nucleus(i):
            z -= charge*mol.intor('int1e_prinvxp', comp=3)
    if method == 'exact':
        g = mol.intor('int2e_p1vxp1', comp=3, aosym='s1')
        j = np.einsum('xijkl,lk->xij', g, dm)
        k = np.einsum('xijkl,jk->xil', g, dm)
        z += j-1.5*(k-k.transpose(0, 2, 1))
    elif method != '1e':
        raise ValueError('the determinant check supports exact and one-electron operators')
    return .5*nist.ALPHA**2*z


def compare(space, out):
    """Check projection, all spin components and signed SO/E1 against determinants."""
    mol = space._mol
    ca, cb = map(host, space._coeff)
    if ca.shape != (mol.nao, mol.nao):
        raise ValueError('the tiny determinant benchmark uses a complete AO basis')
    det = Determinants(mol.nelec, mol.nao)
    c = block_diag(ca, cb)
    lower = np.kron([[0., 0.], [1., 0.]], mol.intor_symmetric('int1e_ovlp'))
    minus = det.one(c.T @ lower @ c)
    raw = _project(det, space, out, minus)
    err = dict(gram=np.max(abs(raw.T @ raw-out.gram)),
               raising=np.max(abs(minus.T @ raw)))
    if out.projected_h is not None:
        h = raw.T @ _hamiltonian(det, mol, c, raw, out.metadata['scf_energy'])
        err['hamiltonian'] = np.max(abs(h-out.projected_h))
        levels = out.transform.T @ h @ out.transform
        target = np.array([out.spin_free[i] for i, (_, spin, m) in enumerate(out.labels)
                           if m == spin])+out.metadata['reference_shift']
        err['diagonalized'] = np.max(abs(levels-np.diag(target)))
    states = []
    for (k, _), v in zip(out.roots, (raw @ out.transform).T):
        states.append(v)
        spin = mol.spin*.5+k
        for j in range(int(2*spin)):
            v = minus @ v/sqrt((j+1)*(2*spin-j))
            states.append(v)
    w = np.stack(states, axis=1)
    err['orthogonality'] = np.max(abs(w.T @ w-np.eye(len(states))))
    dm = sum(a[:, :o] @ a[:, :o].T for a, o in zip((ca, cb), mol.nelec))
    z = _somf(mol, dm, out.metadata['method'])
    pauli = ([[0., 1.], [1., 0.]], [[0., -1j], [1j, 0.]], [[1., 0.], [0., -1.]])
    hso = .5j*sum(np.kron(p, axis) for p, axis in zip(pauli, z))
    so = w.T @ (det.one(c.T @ hso @ c) @ w)
    dipole = []
    for r in mol.intor_symmetric('int1e_r', comp=3):
        op = det.one(-c.T @ np.kron(np.eye(2), r) @ c)
        dipole.append(w.T @ (op @ w)-op[det.ref, det.ref]*np.eye(len(states)))
    err['soc'] = np.max(abs(so-out.soc))
    err['dipole'] = np.max(abs(np.array(dipole)-out.unmixed_dipoles))
    err['energies'] = np.max(abs(np.linalg.eigvalsh(np.diag(out.spin_free)+so)-out.energies))
    return err


def reference(basis='sto-3g'):
    mol = gto.M(atom=CH2, spin=2, basis=basis, verbose=0)
    return scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=120)


def convergence(space):
    """A variational check against spin-adapted singlet FCI at the same geometry."""
    from pyscf import ao2mo, fci
    mol = space._mol
    # Explicit spin-zero solver, regardless of the UHF reference spin.
    c = space._coeff[0]
    h = c.T @ scf.hf.get_hcore(mol) @ c
    eri = ao2mo.full(mol, c)
    exact, ci = fci.direct_spin0.kernel(h, eri, mol.nao, (4, 4), ecore=mol.energy_nuc(),
                                        tol=1.e-12)
    if abs(fci.spin_op.spin_square0(ci, mol.nao, (4, 4))[0]) > 1.e-9:
        raise ValueError('FCI singlet benchmark found an unexpected spin')
    curve = []
    for lower in ([2], [2, 3], range(1, 7), range(1, 21)):
        out = space.project(lower=lower, energy_model='projected_hf', method='1e', drop_linear=True)
        info = out.metadata
        root = info['scf_energy']+info['reference_shift']+out.spin_free[3]
        sector = info['sectors'][-1]
        curve.append((len(lower), sector['retained'], root, root-exact))
    return exact, curve


def timing(hf_only=False):
    """Single-thread CPU and synchronized A100 calculations on identical orbitals."""
    from time import perf_counter
    import cupy as cp
    from pyscf import dft

    def measure(mf, backend, model, selection, method, collinear):
        cp.cuda.Device().synchronize()
        start = perf_counter()
        space = soc_response.multiplet_space(mf, collinear=collinear)
        cp.cuda.Device().synchronize()
        mid = perf_counter()
        out = space.project(**selection, energy_model=model, method=method, somf_device=backend)
        cp.cuda.Device().synchronize()
        end = perf_counter()
        print(backend, 'pairs', tuple(len(x.energy) for x in space.sectors.values()),
              'points', out.metadata['points'], 'levels', len(out.labels), 'JK', out.metadata['jk'],
              'TDA', mid-start, 'project', end-mid, 'wall', end-start)
        return out

    small = dict(states=1, lower=[2, 3], higher=1)
    many = dict(states=range(1, 9), lower=range(2, 10), higher=range(1, 9))
    for basis, xc, fit, model, select in [
            ('def2-svp', None, False, 'tda', small),
            ('def2-svp', 'pbe0', False, 'tda', small),
            ('def2-tzvp', None, False, 'projected_hf', many),
            ('def2-qzvp', None, True, 'tda', small)]:
        if hf_only and model != 'projected_hf':
            continue
        mol = gto.M(atom=CH2, spin=2, basis=basis, verbose=0)
        print(basis, xc, 'DF', fit, 'AO', mol.nao, model)
        mf = dft.UKS(mol, xc=xc) if xc else scf.UHF(mol)
        if xc:
            mf.grids.level = 1
        if fit:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=120)
        gpu = mf.to_gpu()
        args = model, select, '1e' if fit else 'exact', 'mcol' if xc else 'col'
        a = measure(mf, 'cpu', *args)
        print('lowest weights', [x['weights'][0] for x in a.metadata['sectors'].values()],
              'f(300K)', a.lines(300.)['f_length'].sum())
        for trial in ('first', 'warm'):
            b = measure(gpu, 'gpu', *args)
            print(trial, 'max differences', 'E', abs(a.energies-b.energies).max(),
                  'SOCC', abs(a.socc_cm-b.socc_cm).max(), 'f (sum)',
                  abs(a.lines(300.)['f_length'].sum()-b.lines(300.)['f_length'].sum()),
                  'reference shift', abs(a.metadata['reference_shift']-b.metadata['reference_shift']))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--timing', action='store_true')
    parser.add_argument('--hf-only', action='store_true', help='time the projected Hamiltonian model')
    args = parser.parse_args()
    if args.timing or args.hf_only:
        return timing(args.hf_only)
    space = soc_response.multiplet_space(reference())
    print('FCI and selected singlets (input, rank, E, error)', convergence(space))
    opts = dict(states=2, lower=2, higher=1, somf_device='cpu')
    screened = space.mix(**opts)
    for model in ('tda', 'projected_hf'):
        out = space.project(**opts, energy_model=model)
        print(model, 'errors', compare(space, out))
        print('metadata', out.metadata)
        print('spectrum', out.levels_cm, 'integrated f at 300 K', out.lines(300.)['f_length'].sum())
        if model == 'tda':
            print('max changes vs screened', abs(out.soc-screened.soc).max(),
                  abs(out.unmixed_dipoles-screened.unmixed_dipoles).max(),
                  abs(out.energies-screened.energies).max())


if __name__ == '__main__':
    main()
