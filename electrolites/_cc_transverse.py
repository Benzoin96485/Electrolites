"""Spin-flip CCSD response at a collinear reference. See M6_CC_TRANSVERSE.md."""
from math import comb

import numpy as np

from . import cc_magnetic as mag
from . import cc_polarizability as cp
from ._population import host


def flip(w, x):
    """Spatial AO operators times Pauli x over alpha and beta spin orbitals."""
    xp = w.xp
    a, b = w.index
    c, d = w.c
    v = c.T @ xp.asarray(x) @ d
    out = xp.zeros((len(x), len(w.eps), len(w.eps)))
    out[:, a[:, None], b] = v
    out[:, b[:, None], a] = v.transpose(0, 2, 1)
    return out


def budget(w, n_fields):
    """Explicit storage estimate, including the already resident magnetic state."""
    no, nv = w.cc.no, w.cc.nv
    a, b = np.bincount(w.spin[w.nf:w.no], minlength=2)
    v, u = np.bincount(w.spin[w.no:], minlength=2)
    rows = int(a*u+b*v+(comb(a, 2)+comb(b, 2))*u*v+a*b*(comb(u, 2)+comb(v, 2)))
    regular = a*v+b*u+comb(a, 2)*comb(v, 2)+comb(b, 2)*comb(u, 2)+a*b*u*v
    double = comb(a, 2)*comb(u, 2)+comb(b, 2)*comb(v, 2)
    n = len(w.eps)
    words = ((30 if w.xp is np else 36)*n**4 + 12*(no*nv)**2
             + 14*max(rows, regular, double)**2
             + 10*n_fields*(n*n+rows+n_fields))
    return float(8.e-6*words)


class Excitations:
    """One representative i<j,a<b per antisymmetric double, labelled by -delta M."""

    def __init__(self, w, sector=1):
        self.cc, self.xp = w.cc, w.xp
        no, nv = w.cc.no, w.cc.nv
        z = w.spin[None, w.no:]-w.spin[w.nf:w.no, None]
        i, j = np.triu_indices(no, 1)
        a, b = np.triu_indices(nv, 1)
        zz = z[i[:, None], a]+z[j[:, None], b]
        p, q = np.where(abs(z) == sector)
        k, r = np.where(abs(zz) == sector)
        self.s = tuple(w.xp.asarray(t) for t in (p, q))
        self.d = tuple(w.xp.asarray(t) for t in (i[k], j[k], a[r], b[r]))
        self.weights = w.xp.asarray(np.r_[z[p, q], zz[k, r]])
        self.n1 = len(p)
        self.size = len(self.weights)

    def pack(self, x):
        return self.xp.concatenate([x[0][self.s], x[1][self.d]])

    def unpack(self, x):
        a, b = self.xp.zeros_like(self.cc.t1), self.xp.zeros_like(self.cc.t2)
        a[self.s] = x[:self.n1]
        i, j, k, r = self.d
        v = x[self.n1:]
        b[i, j, k, r] = b[j, i, r, k] = v
        b[j, i, k, r] = b[i, j, r, k] = -v
        return a, b

    def jacobian(self, bias=0.):
        xp = self.xp
        mat = xp.empty((self.size, self.size))
        e = xp.zeros(self.size)
        for i in range(self.size):
            e[i] = 1.
            mat[:, i] = self.pack(cp._jacobian(self.cc, self.unpack(e)))
            e[i] = 0.
        k = xp.arange(self.size)
        mat[k, k] += bias*self.weights
        return mat


def orbital_matrix(w, bias):
    """Spin-flipping part of the real GHF orbital Hessian."""
    j = w.flip % w.no
    b = w.no+w.flip//w.no
    a, i = b[:, None], j[:, None]
    h = w.V[a, j, i, b]+w.V[a, b, i, j]
    k = w.xp.arange(len(j))
    sign = w.xp.asarray(w.spin)
    h[k, k] += w.eps[b]-w.eps[j]+bias*(sign[b]-sign[j])
    return h


def _check(value, limit, label):
    if not value <= limit:
        raise RuntimeError(f'{label} residual {value:.3g} exceeds {limit:.3g}')


def _minimum(xp, a):
    return float(xp.linalg.svd(a, compute_uv=False)[-1]) if len(a) else np.inf


def _regular_inverse(xp, mat, tol, label):
    smallest = _minimum(xp, mat)
    if not smallest > tol:
        raise ValueError(f'singular {label}, smallest singular value {smallest:.3g} Eh')
    result = xp.linalg.solve(mat, xp.eye(len(mat)))
    return result, smallest


def _residual(xp, a, x, b):
    return float(xp.linalg.norm(a @ x+b)/xp.maximum(xp.linalg.norm(b), 1.))


def _imaginary(w, x):
    return tuple(mag._derivative(w.xp, y) for y in x)


class Response:
    """One paired linear solve for all spatial operators in the Pauli x channel."""

    def __init__(self, w, bias, uniform, projected, regular, pole_tol, check_tol, *, anchor=False):
        self.w, self.xp, self.f, self.relaxed = w, w.xp, w.F, w.relaxed and not projected
        self.limit = check_tol
        self.residual = self.null_error = 0.
        self.anchor = anchor
        self.info = {}
        self.vectors = vec = Excitations(w)
        self.a = mat = vec.jacobian(bias)
        xp = w.xp
        if bias:
            self.f = w.F+xp.diag(xp.asarray(w.spin-.5)*bias)
        if projected:
            self._project(uniform, pole_tol)
        elif anchor:
            self._tangent(uniform, pole_tol)
        else:
            self.inverse, sv = _regular_inverse(xp, mat, pole_tol, 'spin-flip CCSD Jacobian')
            self.info.update(cc_min_singular=sv)
        self._other_sectors(bias, projected, pole_tol)
        if self.relaxed:
            self._orbitals(uniform, bias, regular, pole_tol)

    def _other_sectors(self, bias, projected, pole_tol):
        """Enforce isolation outside the directly responding sector too."""
        w, xp = self.w, self.xp
        for sector, name in ((0, 'conserving'), (2, 'double_flip')):
            vec = Excitations(w, sector)
            if not vec.size:
                continue
            sv = xp.linalg.svd(vec.jacobian(bias), compute_uv=False)
            # The M=-1 partner of a complete triplet lives in the
            # double-flip block. A single spin perturbation cannot reach it.
            allowed = int(projected and sector == 2 and w.mol.spin == 2)
            if int(xp.count_nonzero(sv <= pole_tol)) != allowed:
                raise ValueError(f'unexpected degeneracy in the {name} CCSD block')
            self.info['cc_'+name+'_min'] = float(sv[-1-allowed]) if len(sv) > allowed else np.inf
        if w.relaxed and len(w.vo):
            hf = _minimum(xp, mag._hessian(w, 1))
            if not hf > pole_tol:
                raise ValueError('singular collinear orbital Hessian')
            self.info['hf_conserving_min'] = hf

    def _project(self, uniform, pole_tol):
        """Group inverse at the single certified spin partner (complete CCSD only)."""
        xp, a, w = self.xp, self.a, self.w
        u, s, vh = xp.linalg.svd(a)
        gap = float(s[-2]) if len(s) > 1 else np.inf
        if float(s[-1]) > pole_tol or gap <= pole_tol:
            raise ValueError('require exactly one isolated spin-flip partner at zero')
        right, left = vh[-1], u[:, -1]
        dual = float(left @ right)
        if not abs(dual) > 1.e-7:
            raise ValueError('defective CCSD zero mode')
        projector = xp.outer(right, left)/dual
        q = xp.eye(len(a))-projector
        self.inverse = xp.linalg.solve(a+projector, q)
        sx = self.vectors.pack(cp._source(w.cc, w.cc.operator(uniform)))
        err = float(xp.linalg.norm(q @ sx))
        _check(err, self.limit, 'global spin partner')
        self.info.update(cc_min_singular=float(s[-1]), partner_defect=err,
                         cc_next_singular=gap,
                         partner_biorthogonality=abs(dual))

    def _tangent(self, uniform, pole_tol):
        """Border the right/left CC equations by the two uniform-spin images."""
        w, xp, vec = self.w, self.xp, self.vectors
        y = cp._source(w.cc, w.cc.operator(uniform))
        right = vec.pack(y)
        # eta_mu = <L|[Ubar,tau_mu]|0>. Restore the second term of
        # the commutator to obtain <L|Ubar|mu>.
        cc = cp._SpinOrbital(xp, w.F+1j*mag._STEP*uniform, w.V,
                             *(x.astype(complex) for x in w.t), *w.l)
        eta = _imaginary(w, mag._stationarity(cc, *w.l))
        left = vec.pack((eta[0]+w.ein('ijab,jb->ia', w.l[1], y[0]), eta[1]))
        norm = float(left @ right)
        if not norm > 1.e-8:
            raise ValueError('null or defective projected spin rotation')

        def complement(v):
            u = v/xp.linalg.norm(v)
            u[0] += 1 if float(u[0]) >= 0. else -1
            return xp.eye(len(u))[:, 1:]-2*xp.outer(u, u[1:])/(u @ u)

        self.right_basis = cr = complement(left)
        self.left_basis = cl = complement(right)
        inv, sv = _regular_inverse(xp, cl.T @ self.a @ cr, pole_tol,
                                   'constrained spin-flip CCSD Jacobian')
        self.inverse = cr @ inv @ cl.T
        self.info.update(cc_min_singular=_minimum(xp, self.a),
                         cc_constrained_min=sv, spin_overlap=norm,
                         right_rotation_defect=float(xp.linalg.norm(self.a @ right)),
                         left_rotation_defect=float(xp.linalg.norm(left @ self.a)))

    def _orbitals(self, uniform, bias, regular, pole_tol):
        w, xp = self.w, self.xp
        a = orbital_matrix(w, bias)
        self.orb = a
        val = xp.linalg.eigvalsh(a)
        self.info.update(hf_min_curvature=float(val[0]),
                         hf_min_absolute=float(xp.min(abs(val))))
        if regular:
            # z is the uniform y rotation, s is the uniform x source.
            # The symmetric bordered inverse solves on s-orthogonal rotations.
            s = self._vo(uniform)
            spin = xp.asarray(w.spin)
            d = (spin[w.no:, None]-spin[None, :w.no]).ravel()[w.flip]
            z = d*s
            self.null_error = float(xp.linalg.norm(a @ z))
            _check(self.null_error, self.limit, 'HF spin rotation')
            _check(abs(float(z @ s)-w.mol.spin), self.limit, 'HF spin overlap')
            aug = xp.zeros((len(a)+1, len(a)+1))
            aug[:-1, :-1] = a
            aug[-1, :-1] = aug[:-1, -1] = s
            inv, gap = _regular_inverse(xp, aug, pole_tol, 'bordered orbital Hessian')
            self.oinv, self.constraint = inv[:-1, :-1], s
            self.info.update(hf_rotation_defect=self.null_error, hf_bordered_min=gap)
        else:
            self.constraint = None
            self.oinv, _ = _regular_inverse(xp, a, pole_tol, 'spin-flip orbital Hessian')

    def _vo(self, matrix):
        w = self.w
        return matrix[w.no:, :w.no].ravel()[w.flip]

    def _orbital_solve(self, matrix, left=False):
        w, xp = self.w, self.xp
        rhs = self._vo(matrix)
        x = -self.oinv @ rhs
        r = self.orb @ x+rhs
        if self.constraint is not None:
            s = self.constraint
            # Project the multiplier residual. A constrained reference
            # also admits a uniform reaction force in the right equation.
            if left or self.anchor:
                r -= s*((s @ r)/(s @ s))
            self.residual = max(self.residual, abs(float(s @ x))/max(1., float(xp.linalg.norm(x))))
        self.residual = max(self.residual, float(xp.linalg.norm(r))/max(1., float(xp.linalg.norm(rhs))))
        out = xp.zeros((len(w.spin)-w.no)*w.no)
        out[w.flip] = x
        return out.reshape(-1, w.no)

    def derivative(self, op):
        """First derivative of the full spin-orbital density along one real x field."""
        w, xp, f = self.w, self.xp, self.f
        vec, no = self.vectors, w.no
        eps = 1j*mag._STEP
        v = w.V
        if self.relaxed:
            x = self._orbital_solve(op)
            k = xp.zeros_like(w.F)
            k[no:, :no], k[:no, no:] = x, -x.T
            op = op+f @ k-k @ f+mag._induced(w, k @ w.occ-w.occ @ k)
            v = w.V+eps*mag._rotate(w, w.V, -k, k)
        h = f+eps*op

        def perturbed(t):
            return cp._SpinOrbital(xp, h, v, *t, *w.l)

        if self.relaxed:
            ground = tuple(x.astype(complex) for x in w.t)
            xi = vec.pack(_imaginary(w, cp._residual(perturbed(ground))))
        else:
            xi = vec.pack(cp._source(w.cc, w.cc.operator(op)))
        tx = -self.inverse @ xi
        t = tuple(x+eps*y for x, y in zip(w.t, vec.unpack(tx)))
        eta = vec.pack(_imaginary(w, mag._stationarity(perturbed(t), *w.l)))
        lx = -self.inverse.T @ eta
        if self.anchor:
            cr, cl = self.right_basis, self.left_basis
            errors = (_residual(xp, cl.T @ self.a, tx, cl.T @ xi),
                      _residual(xp, cr.T @ self.a.T, lx, cr.T @ eta))
        else:
            errors = (_residual(xp, self.a, tx, xi), _residual(xp, self.a.T, lx, eta))
        self.residual = max(self.residual, *errors)
        lam = tuple(x+eps*y for x, y in zip(w.l, vec.unpack(lx)))
        small, g = _imaginary(w, mag._densities(w.ein, xp, *t, *lam))
        d = .5*(small+small.T)
        if self.relaxed:
            big = w.G+eps*.5*(g+mag._swap(g))
            m = mag._derivative(xp, mag._orbital_gradient(w, w.D+eps*d, big, h, v))
            z = self._orbital_solve(m, left=True)
            d[no:, :no] += z
            d[:no, no:] += z.T
            total = w.D+w.occ
            d += k @ total-total @ k
        return d

    def kernel(self, operators):
        xp = self.xp
        densities = xp.stack([self.derivative(op) for op in operators])
        _check(self.residual, self.limit, 'spin-flip response')
        a = operators.reshape(len(operators), -1) @ densities.reshape(len(operators), -1).T
        reciprocity = float(xp.max(abs(a-a.T)))/max(1., float(xp.max(abs(a))))
        _check(reciprocity, self.limit, 'spin-flip reciprocity')
        self.info.update(residual=self.residual, reciprocity=reciprocity,
                         excitations=self.vectors.size)
        return host(.5*(a+a.T))
