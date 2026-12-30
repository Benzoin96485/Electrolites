"""Independent spin-orbital determinant checks for TDA multiplet SOC.

python -m benchmarks.soc_multiplets
"""
from itertools import combinations
from math import sqrt

import numpy as np
from pyscf import gto, scf
from scipy.linalg import block_diag
from scipy.sparse import csr_matrix, eye

from electrolites import soc_response, somf
from electrolites._population import host


class Determinants:
    """Explicit full spin-orbital Fock sector, including all M projections."""

    def __init__(self, nelec, n):
        self.nelec, self.n = nelec, n
        self.basis = list(combinations(range(2*n), sum(nelec)))
        self.index = {row: k for k, row in enumerate(self.basis)}
        a, b = nelec
        ref = tuple(range(a))+tuple(range(n, n+b))
        self.ref = self.index[ref]
        self.links = []
        for col, occ in enumerate(self.basis):
            for k, q in enumerate(occ):
                rest = occ[:k]+occ[k+1:]
                for p in range(2*n):
                    if p not in rest:
                        row = self.index[tuple(sorted(rest+(p,)))]
                        sign = (-1)**(k+sum(x < p for x in rest))
                        self.links.append((row, col, p, q, sign))

        self.links = np.asarray(self.links).T

    def one(self, op):
        row, col, p, q, sign = self.links
        return csr_matrix((sign*op[p, q], (row, col)), shape=(len(self.basis),)*2)

    def state(self, change, coeff):
        """Construct singles by acting on the reference in its native phase."""
        n, (a, b) = self.n, self.nelec
        op = np.zeros((2*n, 2*n))
        blocks = {0: [(slice(0, a), slice(a, n)), (slice(n, n+b), slice(n+b, 2*n))],
                  -1: [(slice(0, a), slice(n+b, 2*n))],
                  +1: [(slice(n, n+b), slice(a, n))]}
        offset = 0
        for i, v in blocks[change]:
            part = op[v, i]
            part[:] = coeff[offset:offset+part.size].reshape(part.T.shape).T
            offset += part.size
        assert offset == len(coeff)
        return self.one(op)[:, self.ref].toarray().ravel()

    def direct(self, space, out, z, r, overlap, project=False):
        """Independently lower the states then contract every Pauli matrix."""
        ca, cb = map(host, space._coeff)
        c = block_diag(ca, cb)
        minus = self.one(c.T @ np.kron([[0., 0.], [1., 0.]], overlap) @ c)
        states, raising = [], []
        highest = []
        spins = np.array([.5*(self.nelec[0]-self.nelec[1])+k for k, _ in out.roots])
        for k, root in out.roots:
            if root == 0:
                v = np.zeros(len(self.basis))
                v[self.ref] = 1.
            else:
                v = self.state(k, host(space.sectors[k]._x[root-1]))
            highest.append(v)
        highest = np.stack(highest, axis=1)
        if project:
            # Remove every higher spin in the full determinant basis.
            # Orthogonalize projected states within each sector and keep
            # their original spin-free energies as a sensitivity check.
            n = sum(self.nelec)
            smax = min(n, 2*self.n-n)/2
            for s in set(spins):
                block = highest[:, spins == s]
                for j in np.arange(s+1, smax+.5):
                    block -= minus @ (minus.T @ block)/(j*(j+1)-s*(s+1))
                w, t = np.linalg.eigh(block.T @ block)
                highest[:, spins == s] = block @ (t/np.sqrt(w) @ t.T)
        for s, v in zip(spins, highest.T):
            raising.append(minus.T @ v)
            states.append(v)
            for j in range(int(2*s)):
                v = minus @ v/sqrt((j+1)*(2*s-j))
                states.append(v)
        basis = np.stack(states, axis=1)
        x = [[0., 1.], [1., 0.]]
        y = [[0., -1j], [1j, 0.]]
        zz = [[1., 0.], [0., -1.]]
        op = sum(.5j*np.kron(p, g) for p, g in zip((x, y, zz), z))
        so = basis.T @ self.one(c.T @ op @ c) @ basis
        dip = []
        for axis in r:
            full = self.one(-c.T @ np.kron(np.eye(2), axis) @ c)
            full -= eye(full.shape[0])*full[self.ref, self.ref]
            dip.append(basis.T @ full @ basis)
        return so, np.array(dip), np.array(raising), basis.T @ basis


def pure_model(seed=140):
    """One singlet pair, three triplets and two quintets with mixed orbitals.

    SC and spin-flip columns describe explicit highest weights. Rotations
    of beta occupied and virtual spaces test spatial alpha/beta overlap.
    """
    from electrolites import _soc_multiplets as sm
    mol = gto.M(atom='Be 0 0 0', basis='sto-3g', spin=2, verbose=0)
    n = mol.nao
    rng = np.random.default_rng(seed)
    s = mol.intor_symmetric('int1e_ovlp')
    c = np.linalg.inv(np.linalg.cholesky(s).T)
    ca = c @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    va, vb = np.linalg.qr(rng.normal(size=(2, 2)))[0], np.linalg.qr(rng.normal(size=(4, 4)))[0]
    cb = ca @ block_diag(-1., vb)
    ca = ca @ block_diag(np.eye(3), va)
    sectors = {}
    for k, (no, nv) in {0: (3, 2), -1: (3, 4), 1: (1, 2)}.items():
        singles = np.zeros((2, no, nv))
        if k == -1:
            singles[0, 1] = vb[1]
            singles[1, 2] = vb[0]
        elif k == 1:
            singles[:, 0] = va
        else:
            singles[0, 2] = va[0]
            singles[1, 1] = va[1]
        x = singles.reshape(2, -1)
        if k == 0:
            x = np.pad(x, ((0, 0), (0, n-1)))
        spin = 1.+k
        sectors[k] = sm.Sector(spin, np.array([.2, .2])+.25*k,
                                np.full(2, spin*(spin+1)), np.zeros(2), x)
    plus = sm._operator(None, None, (ca.T @ s @ cb)[None], mol.nelec)
    return sm.MultipletSpace(sectors, 2., dict(reference_spin=1.), mol, (ca, cb), plus)


def compare(space, out, project=False):
    mol = space._mol
    ca, cb = map(host, space._coeff)
    nelec = mol.nelec
    dm = sum(c[:, :o] @ c[:, :o].T for c, o in zip((ca, cb), nelec))
    z = somf.somf_integrals(mol, dm, out.metadata['method'], device='cpu')
    q = mol.atom_charges()
    with mol.with_common_orig(q @ mol.atom_coords()/q.sum()):
        r = mol.intor_symmetric('int1e_r', comp=3)
    direct = Determinants(nelec, mol.nao)
    so, mu, up, overlap = direct.direct(space, out, z, r, mol.intor_symmetric('int1e_ovlp'), project)
    eig = np.linalg.eigvalsh(np.diag(out.spin_free)+so)
    return dict(overlap=float(np.max(abs(overlap-np.eye(len(overlap))))),
                raising=float(np.linalg.norm(up, axis=1).max()),
                soc=float(np.max(abs(so-out.soc))),
                dipole=float(np.max(abs(mu-out.unmixed_dipoles))),
                energy=float(np.max(abs(eig-out.energies))))


def lithium():
    return scf.UHF(gto.M(atom='Li 0 0 0', basis='sto-3g', spin=1, verbose=0)).run(conv_tol=1e-12)


def projection():
    """How much can admitted spin contamination change the operators?"""
    mol = gto.M(atom='C 0 0 .1058; H 0 .991 -.3174; H 0 -.991 -.3174',
                basis='sto-3g', spin=2, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    space = soc_response.multiplet_space(mf)
    out = space.mix(states=2, lower=2, higher=1, method='exact', somf_device='cpu')
    print('CH2 selected S2', out.s2, 'SOC and dipole maxima',
          abs(out.soc).max(), abs(out.unmixed_dipoles).max())
    print('changes upon exact projection', compare(space, out, project=True))


def timing():
    """Single-thread CPU versus one GPU on identical unrestricted orbitals."""
    import cupy as cp
    from time import perf_counter
    from pyscf import dft

    atom = 'C 0 0 .1058; H 0 .991 -.3174; H 0 -.991 -.3174'

    def sync():
        cp.cuda.get_current_stream().synchronize()

    def measure(mf, device, model, choice, method):
        sync()
        start = perf_counter()
        space = soc_response.multiplet_space(mf, collinear=model)
        sync()
        mid = perf_counter()
        out = space.mix(**choice, method=method, somf_device=device)
        sync()
        end = perf_counter()
        sizes = tuple(len(s.energy) for s in space.sectors.values())
        print(device, 'pairs', sizes, 'TDA', mid-start, 'mix', end-mid, 'wall', end-start)
        return out

    for basis, functional, df in [('def2-svp', None, False), ('def2-svp', 'pbe0', False),
                                   ('def2-tzvp', None, True), ('def2-qzvp', None, True)]:
        mol = gto.M(atom=atom, spin=2, basis=basis, verbose=0)
        print(basis, functional, 'DF', df, 'AO', mol.nao)
        mf = scf.UHF(mol) if not functional else dft.UKS(mol, xc=functional)
        if df:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        if functional:
            mf.grids.level = 1
        mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=120)
        choice = dict(states=1, lower=[2, 3], higher=1)
        args = ('mcol' if functional else 'col', choice, '1e' if df else 'exact')
        gpu = mf.to_gpu()
        a = measure(mf, 'cpu', *args)
        print(a.roots, 'S2', a.s2, 'Gram max', a.metadata['max_raising_norm2'])
        print('SOCC cm^-1 from reference', a.socc_cm[0], 'levels', a.levels_cm)
        for trial in ('first', 'warm'):
            b = measure(gpu, 'gpu', *args)
            print(trial, 'max differences', 'E', abs(a.energies-b.energies).max(),
                  'SOCC', abs(a.socc_cm-b.socc_cm).max(), 'f (sum)',
                  abs(a.oscillator_strengths(3).sum()-b.oscillator_strengths(3).sum()))


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--timing', action='store_true')
    if parser.parse_args().timing:
        return timing()
    space = pure_model()
    pair = [1, 2]
    for method in ('1e', 'exact'):
        out = space.mix(pair, lower=pair, higher=pair, method=method, somf_device='cpu')
        print(method, compare(space, out))
        print('SOCC (cm^-1)', out.socc_cm)
    projection()
    data = soc_response.multiplet_space(lithium())
    for k, sector in data.sectors.items():
        print('Li', k, sector.energy, sector.s2)


if __name__ == '__main__':
    main()
