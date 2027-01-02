"""In-core moving two-electron integrals for RI-MP2 density response.

An unfitted reference uses the same exact ERIs for J and K. RI-JK references
use a common fit. RI-J references use a fitted J and exact K. In all three
cases the MP2 fit is independent of the SCF. Keep all channels on the same
device, in the same orbital frame, ordered (J=K, MP2) or (J, K, MP2).
"""
import numpy as np
from pyscf import df

from ._cisd_ri import _solve
from ._mp2_vcd import _pair_sym, _transform
from ._population import array_module


def _atoms(mol):
    start, end = mol.aoslice_by_atom()[:, 2:].T
    return np.repeat(np.arange(mol.natm), end-start)


def _centers(xp, indices, natm, values):
    """Sum one Cartesian vector per basis function into nuclear gradients."""
    return xp.eye(natm)[indices].T @ values


def _mo(raw, c):
    """Three-center (mu nu | P) to (P | pq), with both orbital indices."""
    return c.T @ raw.transpose(2, 0, 1) @ c


class _Fit:
    """Symmetric Coulomb product and its derivative at fixed MO coefficients."""

    def __init__(self, mol, aux, c, moving, out, *, magnetic=False):
        self.xp = xp = array_module(c)
        self.c = c
        m = xp.asarray(aux.intor('int2c2e', hermi=1))
        values = xp.linalg.eigvalsh(m)
        if not len(values) or not float(values[0]) > max(1.e-10, 1.e-12*float(values[-1])):
            raise ValueError('RI-MP2 response requires a full-rank Coulomb metric')
        lower = xp.linalg.cholesky(m)
        b = _mo(xp.asarray(df.incore.aux_e2(mol, aux, aosym='s1')), c)
        y = _solve(lower, b.reshape(len(m), -1), xp)
        self.shape = out.shape
        out[:] = (y.T @ y).reshape(self.shape)
        if moving or magnetic:
            self.lower = lower
            self.x = _solve(lower, y, xp, trans=True)
        if moving:
            self.ao = xp.asarray(_atoms(mol))
            self.aux = xp.asarray(_atoms(aux))
            self.db = -xp.asarray(df.incore.aux_e2(mol, aux, intor='int3c2e_ip1', comp=3))
            self.dm = -xp.asarray(aux.intor('int2c2e_ip1', comp=3))

    def _changes(self, v):
        """First changes of B and the left side of M at fixed coefficients."""
        xp = self.xp
        a, u = v[self.ao], v[self.aux]
        # Translation of all three centers cancels. The contribution of the
        # auxiliary center is the negative sum of the two orbital derivatives.
        left = xp.einsum('xijP,iPx->ijP', self.db, a[:, None]-u)
        db = _mo(left+left.swapaxes(0, 1), self.c).reshape(self.x.shape)
        dm = xp.einsum('xPQ,Px->PQ', self.dm, u)
        return db, dm

    def derivative(self, v):
        """Differentiate B^T M^-1 B using half the metric derivative on each side."""
        db, dm = self._changes(v)
        # dm differentiates the first metric index. Transposition supplies
        # the derivative of the second index.
        half = self.x.T @ (db-dm @ self.x)
        return (half+half.T).reshape(self.shape)

    def gradient(self, density, natm):
        """Contract all nuclear derivatives with an eightfold symmetric MO density."""
        # For X = M^-1 B and pair density D, the coefficients of dB and
        # dM are 2 XD and -XD X^T. Contract the orbital indices first.
        weight = self.x @ density.reshape(self.x.shape[1], -1)
        return self._contract(weight, natm)

    def _contract(self, weight, natm, response=False):
        xp, c = self.xp, self.c
        ao = c @ weight.reshape(-1, len(c), len(c)) @ c.T
        left = 4*xp.einsum('xijP,Pij->iPx', self.db, ao)
        # Each translated auxiliary center removes both orbital derivatives.
        orbital = left.sum(axis=1)
        auxiliary = -left.sum(axis=0)
        metric = weight @ self.x.T
        if response:
            # For dX D both factors of X in the metric coefficient change.
            metric = metric+metric.T
        auxiliary -= 2*xp.einsum('xPQ,PQ->Px', self.dm, metric)
        return (_centers(xp, self.ao, natm, orbital)
                + _centers(xp, self.aux, natm, auxiliary))

    def _explicit_second(self, mol, aux, weight):
        """2 <X D, B''> - <X D X^T, M''> from mixed-center integrals."""
        xp, c, n = self.xp, self.c, mol.natm
        ao = c @ weight.reshape(-1, len(c), len(c)) @ c.T
        owner = xp.eye(n)[self.ao].T
        other = xp.eye(n)[self.aux].T
        # i,j denote orbital centers, P,Q auxiliary centers. Only
        # distinct centers are needed because the integrals translate.
        ij = xp.asarray(df.incore.aux_e2(mol, aux, intor='int3c2e_ipvip1', comp=9))
        mixed = 2*(owner @ xp.einsum('xijP,Pij->xij', ij, ao) @ owner.T)
        del ij
        ip = xp.asarray(df.incore.aux_e2(mol, aux, intor='int3c2e_ip1ip2', comp=9))
        mixed += 4*(owner @ xp.einsum('xijP,Pij->xiP', ip, ao) @ other.T)
        del ip, ao
        pq = xp.asarray(aux.intor('int2c2e_ip1ip2', comp=9))
        mixed -= other @ (pq*(weight @ self.x.T)) @ other.T
        h = mixed.reshape(3, 3, n, n).transpose(2, 3, 0, 1)
        h = h+h.transpose(1, 0, 3, 2)
        i = xp.arange(n)
        h[i, i] = 0.
        h[i, i] = -h.sum(axis=1)
        return h

    def curvature(self, mol, aux, density):
        """Bare RI Hessian including the response of the inverse metric."""
        xp, n = self.xp, mol.natm
        d = density.reshape(self.x.shape[1], -1)
        h = self._explicit_second(mol, aux, self.x @ d)
        # One coordinate at a time. The other derivative contracts in
        # reverse, so no (3N, naux, nmo, nmo) array is needed.
        for atom in range(n):
            for axis in range(3):
                v = xp.zeros((n, 3))
                v[atom, axis] = 1.
                db, dm = self._changes(v)
                rhs = db-(dm+dm.T) @ self.x
                y = _solve(self.lower, rhs, xp)
                dx = _solve(self.lower, y, xp, trans=True)
                h[atom, :, axis] += self._contract(dx @ d, n, response=True)
        return h


class Interactions:
    """Build the channels and estimate dense memory before evaluating integrals."""

    def __init__(self, mf, auxbasis, moving, *, magnetic=False):
        if not isinstance(auxbasis, (str, dict, list, tuple)) or not auxbasis:
            raise ValueError('use a nonempty MP2 auxiliary basis or "auto"')
        self.mol = mol = mf.mol
        if mol.omega:
            raise NotImplementedError('requires the full Coulomb operator')
        if isinstance(auxbasis, str) and auxbasis.lower() == 'auto':
            auxbasis = df.addons.make_auxbasis(mol, mp2fit=True)
        self.mp2 = df.addons.make_auxmol(mol, auxbasis)
        scf_fit = getattr(mf, 'with_df', None)
        self.jk = None
        if scf_fit is not None:
            if not hasattr(scf_fit, 'auxbasis'):
                raise NotImplementedError('requires ordinary Coulomb density fitting')
            self.jk = df.addons.make_auxmol(mol, scf_fit.auxbasis)
        self.exact = self.jk is None or getattr(mf, 'only_dfj', False)
        self.moving = moving
        self.magnetic = magnetic
        self.channels = 2+int(self.jk is not None and self.exact)

    def words(self, work_arrays, hessian=False):
        n = self.mol.nao
        total = work_arrays*self.channels*n**4
        for aux in (self.mp2, self.jk):
            if aux is not None:
                total += (17 if hessian else 6)*(aux.nao**2+aux.nao*n**2)
                if self.magnetic:
                    total += (4 if self.moving else 16)*aux.nao*n**2
        return total

    def build(self, c):
        self.c = c
        self.xp = xp = array_module(c)
        self.fits = {}
        g = xp.empty((self.channels,)+(self.mol.nao,)*4)
        if self.exact:
            g[-2] = _transform(xp.asarray(self.mol.intor('int2e', aosym='s1')), [c]*4)
            if self.moving:
                self.ao = xp.asarray(_atoms(self.mol))
                self.ip = -xp.asarray(self.mol.intor('int2e_ip1', comp=3, aosym='s1'))
        for index, aux in ((0, self.jk), (-1, self.mp2)):
            if aux is not None:
                fit = _Fit(self.mol, aux, c, self.moving, g[index], magnetic=self.magnetic)
                if self.moving or self.magnetic:
                    self.fits[index] = fit
        return g

    def london(self):
        """Explicit imaginary ERI derivatives divided by i, one field at a time.

        The London phase follows only the orbital pair. The real charge
        fitting functions and their Coulomb metric have no field response.
        """
        xp, c = self.xp, self.c
        if self.exact:
            exact = self.mol.intor('int2e_ig1', comp=3, aosym='s1')
        phase = {}
        for index, aux in ((0, self.jk), (-1, self.mp2)):
            if aux is not None:
                phase[index] = df.incore.aux_e2(self.mol, aux, intor='int3c2e_ig1', comp=3)
        for axis in range(3):
            dg = xp.empty((self.channels,)+(self.mol.nao,)*4)
            if self.exact:
                term = _transform(-xp.asarray(exact[axis]), [c]*4)
                dg[-2] = term+term.transpose(2, 3, 0, 1)
                del term
            for index, fit in self.fits.items():
                db = _mo(-xp.asarray(phase[index][axis]), c).reshape(fit.x.shape)
                half = fit.x.T @ db
                dg[index] = (half+half.T).reshape(fit.shape)
                del db, half
            yield dg

    def curvature(self, density):
        """Fitted channels only. Exact exchange uses four-center integrals."""
        out = self.fits[-1].curvature(self.mol, self.mp2, density[-1])
        if self.jk is not None:
            out += self.fits[0].curvature(self.mol, self.jk, density[0])
        return out

    def gradient(self, density):
        """Transpose of the bare integral derivative for a symmetric pair density."""
        xp, c, natm = self.xp, self.c, self.mol.natm
        out = xp.zeros((natm, 3))
        if self.exact:
            ao = _transform(density[-2], [c.T]*4)
            orbital = 4*xp.einsum('xpqrs,pqrs->px', self.ip, ao)
            out += _centers(xp, self.ao, natm, orbital)
        for index, fit in self.fits.items():
            out += fit.gradient(density[index], natm)
        return out

    def derivative(self, direction):
        """One directional derivative of the bare ERIs, before orbital response."""
        xp, c = self.xp, self.c
        v = xp.asarray(direction)
        dg = xp.empty((self.channels,)+(self.mol.nao,)*4)
        if self.exact:
            left = xp.einsum('ix,xijkl->ijkl', v[self.ao], self.ip)
            dg[-2] = _pair_sym(_transform(left, [c]*4))
        for index, fit in self.fits.items():
            dg[index] = fit.derivative(v)
        return dg
