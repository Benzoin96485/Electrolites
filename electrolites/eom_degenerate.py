"""Analytic matrices for isolated, semisimple EOM-CCSD degeneracies.

Use kernel(cc, indices, sector) for real IP, EA or EE clusters. A core
selection projects IP or EE as in cvs_grad. See docs/M3_EOM_DEGENERATE.md.
"""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from . import _charged_roots as roots
from . import _eom_degenerate as dense
from . import cvs, cvs_grad
from . import eom_charged_grad as common


def _subtract_reference(a, ref):
    out = a.copy()
    k = np.arange(len(a))
    out[k, k] -= ref
    return out


@dataclass(frozen=True)
class Result:
    """Rows are bra indices and columns are ket indices in a common basis.

    gradient_matrix[i,j] is the total derivative block in Eh/Bohr. dm1_matrix
    contains the corresponding relaxed one-body response in the full MO basis.
    Its trailing dimensions are (nmo,nmo) for RHF and (2,nmo,nmo) otherwise.
    Both left and right are in full packed Euclidean coordinates, including
    RHF EE, so left @ right.T is the identity. omega = energy - reference_energy.
    """

    sector: str
    spin: str | None
    indices: tuple
    core_columns: tuple | None
    omega: float
    reference_energy: float
    spread: float
    gap: float
    condition: float
    dimension: int
    right: np.ndarray
    left: np.ndarray
    right_residual: np.ndarray
    left_residual: np.ndarray
    gradient_matrix: np.ndarray
    dm1_matrix: np.ndarray
    reference_gradient: np.ndarray
    reference_dm1: np.ndarray
    density_error: np.ndarray

    @property
    def energy(self):
        return self.reference_energy + self.omega

    @property
    def relative_gradient_matrix(self):
        """Gradient of the EOM operator alone, including its relaxation."""
        return _subtract_reference(self.gradient_matrix, self.reference_gradient)

    @property
    def difference_dm1_matrix(self):
        return _subtract_reference(self.dm1_matrix, self.reference_dm1)

    @property
    def mean_gradient(self):
        """Basis-invariant derivative of the mean total energy."""
        return np.trace(self.gradient_matrix, axis1=0, axis2=1) / len(self.indices)

    @property
    def relative_mean_gradient(self):
        return self.mean_gradient - self.reference_gradient

    @property
    def mean_dm1(self):
        return np.trace(self.dm1_matrix, axis1=0, axis2=1) / len(self.indices)

    def directional_matrix(self, direction, *, relative=False):
        """Contract with an (natm,3) Cartesian tangent, without normalizing."""
        a = np.asarray(direction)
        if a.shape != self.reference_gradient.shape or a.dtype.kind not in 'fiu':
            raise ValueError('give a real Cartesian direction with shape (natm,3)')
        if not np.isfinite(a).all():
            raise ValueError('direction must be finite')
        if not isinstance(relative, (bool, np.bool_)):
            raise ValueError('relative must be boolean')
        g = self.relative_gradient_matrix if relative else self.gradient_matrix
        b = np.einsum('ijax,ax->ij', g, a)
        if not np.isfinite(b).all():
            raise ValueError('nonfinite directional EOM derivative')
        return b

    def _split(self, direction, relative):
        a = self.directional_matrix(direction, relative=relative)
        tol = 1e-10 * np.max(abs(np.asarray(direction, dtype=float)))
        # A symmetry-preserving tangent can leave the entire cluster tied.
        # Diagonalizing roundoff in a scalar matrix would test spurious modes.
        mean = np.trace(a)/len(a)
        if np.max(abs(a - np.eye(len(a))*mean)) <= tol:
            return np.full(len(a), mean), None
        w, v = np.linalg.eig(a)
        if max(abs(w.imag)) > tol:
            raise ValueError('the directional EOM slopes are not real')
        if np.linalg.cond(v) > 1e6:
            raise ValueError('ill-conditioned directional EOM eigenvectors')
        order = np.argsort(w.real)
        slopes = w[order].real
        return slopes, None if np.min(np.diff(slopes)) <= 10*tol else v[:, order].real

    def slopes(self, direction, *, relative=False):
        """Increasing real slopes along direction. No branch labels are implied."""
        return self._split(direction, relative)[0]

    def branch_gradients(self, direction, *, relative=False):
        """Limiting gradients for a tangent that splits every branch to first order.

        Returns (m,natm,3), in the order of slopes(direction). Limits can
        depend on direction. A degeneracy persisting to first order has no
        unique branch basis here.
        """
        _, v = self._split(direction, relative)
        if v is None:
            raise ValueError('the direction must split the entire EOM cluster')
        g = self.relative_gradient_matrix if relative else self.gradient_matrix
        return np.einsum('ki,ijax,jk->kax', np.linalg.inv(v), g, v)

    def squared_gap_modes(self, *, rtol=1.e-8, atol=1.e-16):
        """Return signed coefficients and orthonormal Cartesian axes for two roots.

        For a displacement d, the squared first-order splitting equals
        sum_k weights[k] * (axes[k] dot d)**2. A negative coefficient
        identifies a direction with complex first-order eigenvalues. Use
        unweighted Cartesian displacements in bohr. The absolute cutoff
        and returned weights have units (Eh/bohr)**2.
        """
        if len(self.indices) != 2:
            raise ValueError('squared gap modes require exactly two degenerate roots')
        if not all(isinstance(x, Real) and not isinstance(x, bool)
                   and np.isfinite(x) and x >= 0. for x in (atol, rtol)) or rtol >= 1.:
            raise ValueError('require finite atol >= 0 and 0 <= rtol < 1')
        a, b = self.gradient_matrix[0]
        c, d = self.gradient_matrix[1]
        # The discriminant is (a-d)^2 + (b+c)^2 - (b-c)^2. Compress
        # its three vectors before diagonalizing to avoid a (3N)^2 array.
        if not np.isrealobj(self.gradient_matrix) or not np.isfinite(self.gradient_matrix).all():
            raise ValueError('expected finite real derivative matrices')
        x = np.stack((a-d, b+c, b-c), axis=-1).reshape(-1, 3)
        q, r = np.linalg.qr(x)
        h = (r * np.array([1., 1., -1.])) @ r.T
        weights, u = np.linalg.eigh(h)
        # A badly scaled similarity transformation can cause cancellation.
        # Do not resolve signs below the roundoff scale of this factorization.
        noise = 64.*np.finfo(float).eps*np.sum(r*r)
        cutoff = max(atol, rtol*np.max(abs(weights)), noise)
        keep = np.flatnonzero(abs(weights) > cutoff)[::-1]
        axes = (q @ u[:, keep]).T.reshape(len(keep), *a.shape)
        return weights[keep], axes

    def branching_plane(self, *, rtol=1.e-8, atol=1.e-16):
        """Return two positive gap slopes and axes at a real rank-two splitting.

        Equal slopes leave the choice of axes within the plane arbitrary.
        A rank-deficient or indefinite squared gap has no such plane.
        Cutoffs apply to squared slopes as in squared_gap_modes().
        """
        weights, axes = self.squared_gap_modes(rtol=rtol, atol=atol)
        if np.any(weights < 0.):
            raise ValueError('complex first-order slopes in the negative gap modes')
        if len(weights) != 2:
            raise ValueError('a real branching plane requires two independent splitting modes')
        return np.sqrt(weights), axes


def _options(indices, basis):
    try:
        idx = tuple(indices)
    except TypeError as exc:
        raise ValueError('supply the complete sequence of degenerate root indices') from exc
    if (len(idx) < 2 or any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0
                            for i in idx) or any(j != i+1 for i, j in zip(idx, idx[1:]))):
        raise ValueError('give at least two consecutive nonnegative root indices in order')
    if basis is not None:
        s = np.asarray(basis)
        if (s.shape != (len(idx), len(idx)) or s.dtype.kind not in 'fiu'
                or not np.isfinite(s).all()):
            raise ValueError('basis must be a finite real square matrix of the cluster size')
        basis = s.astype(float)
        sv = np.linalg.svd(basis, compute_uv=False)
        if sv[-1] < 1e-4 or sv[0] > 1e4 or sv[0] > 1e4*sv[-1]:
            raise ValueError('singular, ill-scaled or ill-conditioned basis')
    return tuple(map(int, idx)), basis


def _columns(mc, u, sector, spin, core):
    if core is not None:
        if sector == 'EA':
            raise ValueError('CVS is available for IP and EE')
        split = cvs_grad._projector(mc, u, core, None)[0]
        cols = tuple(tuple(map(int, k)) for k, _ in split)
        p = cvs.space(mc, dict(zip(('alpha', 'beta'), cols)) if u else cols[0], sector, spin)
        return p.indices, p.full_size, split, cols
    if sector == 'EE':
        if spin is not None:
            raise ValueError('spin can only select an unrestricted IP or EA sector')
        # The GPU RHF class lacks PySCF's CCSD.vector_size method.
        n = mc.vector_size() if u else mc.t1.size * (mc.t1.size+3) // 2
    elif u:
        n = (mc.EOMIP() if sector == 'IP' else mc.EOMEA()).vector_size()
    else:
        if spin is not None:
            raise ValueError('spin selection requires an unrestricted CC reference')
        n = (mc.t1.size + 1) * mc.t1.shape[0 if sector == 'IP' else 1]
    # Defer full index allocation until the dense memory guard has passed.
    full = int(n)
    k = range(full) if spin is None else roots.indices(mc, u, sector, spin)
    return k, full, None, None


def _matrices(backend, mc, eris, gpu, u, sector, core, sub, dual, jr1, tol):
    """Differentiate each ordered bilinear L_i J R_j, including its CC source."""
    g0, d0, e0 = backend.response(mc, eris, u, None, None, None, 0., tol)
    g0, d0 = np.asarray(g0), np.asarray(d0)
    if not (np.isrealobj(g0) and np.isrealobj(d0) and np.isrealobj(e0)):
        raise ValueError('complex EOM reference response')
    if not np.isfinite(e0) or abs(e0) > 1e-6 or not np.isfinite(g0).all():
        raise RuntimeError('invalid reference EOM response')
    count = mc.mol.nelectron
    if not np.isfinite(d0).all() or abs(np.trace(d0, axis1=-2, axis2=-1).sum()-count) > 1e-6:
        raise RuntimeError('invalid reference EOM density')
    m = len(dual)
    g = np.empty((m, m, *g0.shape))
    d = np.empty((m, m, *d0.shape))
    err = np.empty((m, m))

    def unpack(v):
        return v if gpu and sector in ('EE', 'SF') else roots.unpack(mc, u, sector, v)

    for j in range(m):
        r = unpack(sub.right[j])
        for i in range(m):
            # The response routine always differentiates E_CC + L_i J R_j.
            # omega in the source is the *ket* eigenvalue, including for i != j.
            de, dm, error = backend.response(
                mc, eris, u, sector, r, unpack(dual[i]), sub.omega, tol, jr1=jr1[j], core=core
            )
            if not (np.isrealobj(de) and np.isrealobj(dm) and np.isrealobj(error)):
                raise ValueError('complex EOM subspace response')
            g[i, j], d[i, j], err[i, j] = de, dm, error
            if i != j:
                g[i, j] -= g0
                d[i, j] -= d0
                # The backend reports the error against E_corr+omega.
                # The off-diagonal target before subtraction is E_corr.
                err[i, j] += sub.omega

    trace = np.trace(d, axis1=-2, axis2=-1)
    if u:
        trace = trace.sum(axis=-1)
    expected = np.eye(m)*(count + {'IP': -1, 'EA': 1, 'EE': 0, 'SF': 0}[sector])
    if not np.isfinite(g).all() or not np.isfinite(d).all() or not np.isfinite(err).all():
        raise RuntimeError('nonfinite EOM subspace response')
    if np.max(abs(trace-expected)) > 1e-6 or np.max(abs(err)) > 1e-6:
        raise RuntimeError('EOM subspace density failed trace or energy reconstruction')
    return g, d, g0, d0, err


def kernel(cc, indices, sector='IP', *, spin=None, core=None, basis=None, z_tol=1e-10):
    """Return derivative matrices of an isolated degenerate EOM-CCSD subspace.

    Supply all consecutive zero-based indices in increasing energy order.
    For unrestricted IP and EA, spin optionally selects net alpha or beta.
    For CVS-IP and CVS-EE give occupied core columns as in cvs_grad.kernel.
    basis is an optional real nonsingular matrix S to rotate right columns
    by S and left rows by inv(S) before solving the responses.

    This direct solver builds the full (optionally projected) Jacobian and
    checks the complete spectrum. Storage scales quadratically in its dimension.
    """
    indices, basis = _options(indices, basis)
    sector, _, _ = common._options(
        sector, None, None, spin, None, 1e-12, z_tol, True, sectors=('IP', 'EA', 'EE')
    )
    mc, u, gpu = common._reference(cc)
    kept, full, split, cols = _columns(mc, u, sector, spin, core)
    if gpu:
        from . import _charged_device as backend, eom_gpu

        eris = None
        solve = eom_gpu._on_pool(dense.solve)
    else:
        from . import _charged_host as backend

        eris = mc.ao2mo()
        solve = dense.solve
    sub, dual, jr1, rn, ln = solve(mc, eris, u, gpu, sector, indices, kept, full, basis, split)
    blocks = _matrices(backend, mc, eris, gpu, u, sector, split, sub, dual, jr1, z_tol)
    return Result(sector, spin, indices, cols, sub.omega, float(mc.e_tot), sub.spread, sub.gap,
                  sub.condition, len(kept), sub.right, sub.left, rn, ln, *blocks)
