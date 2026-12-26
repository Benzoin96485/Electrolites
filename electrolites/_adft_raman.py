"""Analytical static polarizability derivatives of the variational ADFT model."""
from numbers import Real

import numpy as np
from scipy import linalg

from ._adft_hessian import _owner, _transpose
from ._adft_response import _channels, _matrices

_PAIRS = [(0, 1), (0, 2), (1, 2)]
_DIRECTIONS = np.r_[np.eye(3), [np.eye(3)[i]+np.eye(3)[j] for i, j in _PAIRS]]


def _tensor(values):
    """Restore a symmetric field pair from six diagonal quadratic forms."""
    out = np.empty((*values.shape[1:], 3, 3))
    for i in range(3):
        out[..., i, i] = values[i]
    for k, (i, j) in enumerate(_PAIRS, 3):
        out[..., i, j] = out[..., j, i] = .5*(values[k]-values[i]-values[j])
    return out


class _Fields:
    """First and second field derivatives of the occupied projectors."""

    def __init__(self, mf, curvature_tol, residual_tol):
        td = mf.TDDFT()
        c, energy, occ, _ = _channels(td)
        self.mf = mf
        self.occ = occ
        self.space = [np.where(o[:, None] & ~o[None, :]) for o in occ]
        size = sum(len(i) for i, _ in self.space)
        n, fit = mf.mol.nao, mf.fit
        j, a, b = fit.jmol.nao, fit.amol.nao, fit.bmol.nao
        fit_space = 4*n*n*(j+a) + 3*a*a*b + 8*(a*a+b*b+j*j)
        self.estimated_memory_mb = 8.e-6*(12*size**2+240*len(c)*n**2+fit_space)
        if self.estimated_memory_mb > mf.max_memory:
            raise MemoryError('ADFT: analytical Raman response exceeds max_memory')
        self.c = c[:, None]
        self.p = mf._spins(mf.make_rdm1())
        self.occ0 = np.array([np.diag(x.astype(float)) for x in occ])[:, None]
        self.fock = np.array([np.diag(x) for x in energy])[:, None]
        f = np.asarray(mf.get_fock()).reshape(self.p.shape)
        self.canonical_error = float(abs(self.mo(f[:, None])-self.fock).max())
        if not self.canonical_error <= residual_tol:
            raise ValueError('ADFT Raman: canonical SCF residual exceeds tolerance')
        for e, (i, a) in zip(energy, self.space):
            if np.any(e[a] <= e[i]):
                raise ValueError('ADFT Raman: nonpositive occupied-virtual gap')
        self.lowest, self.chol = np.inf, None
        if size:
            a, b = _matrices(td)
            hess = a+b
            self.lowest = float(np.linalg.eigvalsh(hess)[0])
            if not self.lowest > curvature_tol:
                raise ValueError('ADFT Raman: singular or unstable orbital response')
            self.chol = linalg.cho_factor(hess)
        self.response = mf.gen_response()

    def mo(self, x):
        return _transpose(self.c) @ x @ self.c

    def ao(self, x):
        return self.c @ x @ _transpose(self.c)

    def induced(self, d):
        if self.mf._fac == 2:
            return self.mo(self.response(2*d[0])[None])
        return self.mo(self.response(d))

    def solve(self, source):
        """Return symmetric occupied-virtual and virtual-occupied blocks."""
        change = np.zeros_like(source)
        if self.chol is not None:
            rhs = np.concatenate([block[:, i, a] for block, (i, a) in zip(source, self.space)],
                                 axis=1)
            amplitudes = -linalg.cho_solve(self.chol, rhs.T).T
            start = 0
            for block, (i, a) in zip(change, self.space):
                end = start+len(i)
                block[:, i, a] = block[:, a, i] = amplitudes[:, start:end]
                start = end
        return change

    def first(self, r):
        field = self.mo(np.einsum('dx,xij->dij', _DIRECTIONS, r))
        self.t = self.solve(field)
        self.d1 = self.ao(self.t)
        self.f1 = field+self.induced(self.d1)
        # Check [F,P]' including occupied-occupied and virtual-virtual parts.
        fp1 = self.fock @ self.t+self.f1 @ self.occ0
        self.first_error = float(abs(fp1-_transpose(fp1)).max())
        return self.d1

    def second(self, third):
        # Idempotency fixes diagonal blocks. Only the off-diagonal
        # second response needs a solve with the same orbital Hessian.
        p, t = self.occ0, self.t
        fixed = 2*(1-2*self.occ[:, None, :, None])*(t @ t)
        comm = self.f1 @ t-t @ self.f1
        direct = self.mo(third)
        second = fixed+self.solve(direct+self.induced(self.ao(fixed))-2*comm)
        d2 = self.ao(second)
        f2 = direct+self.induced(d2)
        fp2 = self.fock @ second+2*self.f1 @ t+f2 @ p
        self.second_error = float(abs(fp2-_transpose(fp2)).max())
        # Differentiate W=P F P twice, including the moving occupied field.
        half = second @ self.fock @ p+2*t @ self.f1 @ p
        weighted = half+_transpose(half)+2*t @ self.fock @ t+p @ f2 @ p
        return d2, self.ao(weighted)


def derivative(mf, curvature_tol, residual_tol):
    """Differentiate the analytical gradient twice with respect to the electric field."""
    if not mf.converged:
        raise ValueError('ADFT: converge the SCF before computing Raman derivatives')
    extra = ('with_solvent', 'with_x2c', 'mm_mol', 'field_components', 'electric_field')
    if 'get_hcore' in vars(mf) or any(getattr(mf, attr, None) is not None for attr in extra):
        raise NotImplementedError('ADFT Raman: modified core Hamiltonian or solvent')
    if not all(isinstance(t, Real) and not isinstance(t, bool) and 0 < t < np.inf
               for t in (curvature_tol, residual_tol)):
        raise ValueError('ADFT Raman: invalid response tolerances')
    mol, fac = mf.mol, mf._fac
    response = _Fields(mf, curvature_tol, residual_tol)
    r = mol.intor('int1e_r', comp=3)
    first = response.first(r)
    total1 = fac*first.sum(axis=0)
    fits = mf._solve(response.p)
    gx, third = [], []
    for t, d in zip(first.swapaxes(0, 1), total1):
        fixed, operator = mf.fit.x_kernel_gradient(response.p, fits, t)
        third.append(operator)
        gx.append(fac*fixed+2*mf.fit.j_gradient(d))
    second, w = response.second(np.asarray(third).swapaxes(0, 1))
    if not all(v <= residual_tol for v in (response.first_error, response.second_error)):
        raise RuntimeError('ADFT Raman: field response residual exceeds tolerance')
    total2 = fac*second.sum(axis=0)
    weighted = fac*w.sum(axis=0)
    total = np.asarray(gx)
    for k, d in enumerate(second.swapaxes(0, 1)):
        total[k] += mf._adft_skeleton(response.p, d)
    # The explicit field derivative of h^[R] is the AO position derivative.
    grad = mf.Gradients()
    h1 = grad.hcore_generator(mol)
    for atom in range(mol.natm):
        total[:, atom] += np.einsum('qij,dij->dq', h1(atom), total2)
    owner = _owner(mol)
    total -= 2*np.einsum('qij,dij,Ai->dAq', grad.get_ovlp(mol), weighted, owner)
    ip = mol.intor('int1e_irp', comp=9).reshape(3, 3, mol.nao, mol.nao)
    total -= 4*np.einsum('dx,xqij,dij,Aj->dAq', _DIRECTIONS, ip, total1, owner,
                         optimize=True)
    dalpha = -_tensor(total)
    alpha = -np.einsum('xij,yij->xy', r, total1[:3])
    beta = -_tensor(np.einsum('xij,dij->dx', r, total2))
    translation = float(abs(dalpha.sum(axis=0)).max())
    symmetry = float(np.maximum(abs(alpha-alpha.T).max(), abs(beta-beta.swapaxes(0, 1)).max()))
    # A rigid rotation of the molecule must rotate both field indices of alpha.
    omega = np.cross(np.eye(3)[:, None], np.eye(3)[None]).transpose(0, 2, 1)
    xyz = mol.atom_coords()
    shift = (omega @ (xyz-xyz.mean(axis=0)).T).transpose(0, 2, 1)
    rotation = float(abs(np.einsum('kax,axij->kij', shift, dalpha)
                         - (omega @ alpha-alpha @ omega)).max())
    if not all(v <= residual_tol for v in (translation, rotation, symmetry)):
        raise RuntimeError('ADFT Raman: rigid motion or field symmetry residual exceeds tolerance')
    return dict(derivative=dalpha, polarizability=alpha, hyperpolarizability=beta,
                min_curvature=response.lowest, scf_residual=response.canonical_error,
                first_residual=response.first_error, second_residual=response.second_error,
                translation_residual=translation, rotation_residual=rotation,
                symmetry_residual=symmetry,
                estimated_memory_mb=response.estimated_memory_mb)
