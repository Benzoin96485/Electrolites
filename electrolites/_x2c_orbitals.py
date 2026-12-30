"""Real occupied-virtual orbital rotations for the projected Coulomb model."""
from . import _x2c_eri as eri


class Rotations:
    """Spin-resolved orbital gradient and its symmetric Jacobian."""
    def __init__(self, ints, coeff, occ):
        self.ints = ints
        self.xp = xp = ints._maps.xp
        self.restricted = coeff.ndim == 2
        if self.restricted:
            coeff, occ = coeff[None], occ[None]
        self.coeff = coeff
        self.n = ints.mol.nao
        self.pairs = []
        self.dim = 0
        for c, pop in zip(coeff, occ, strict=True):
            i = c[:, pop > 0]
            a = c[:, pop == 0]
            size = i.shape[1]*a.shape[1]
            self.pairs.append((i, a, slice(self.dim, self.dim+size)))
            self.dim += size
        d = xp.stack([i @ i.T for i, _, _ in self.pairs])
        j, k = ints.get_jk(d)
        self.f = ints.hcore + (2. if self.restricted else 1.)*j.sum(axis=0) - k
        self.energy = (.5*float(xp.sum((ints.hcore+self.f)*d))
                       * (2. if self.restricted else 1.) + ints.mol.energy_nuc())
        self.grad = self.project(self.f)
        self.norm = float(xp.linalg.norm(self.grad))*(2. if self.restricted else 1.)

    def project(self, matrices):
        xp = self.xp
        m = [a.T @ f @ i for f, (i, a, _) in zip(matrices, self.pairs, strict=True)]
        return xp.concatenate([v.reshape(*v.shape[:-2], -1) for v in m], axis=-1)

    def response(self, vectors):
        """Jacobian applied to rows of spin-concatenated (virtual,occupied) vectors."""
        xp = self.xp
        densities, diagonal = [], []
        for f, (i, a, sl) in zip(self.f, self.pairs, strict=True):
            t = vectors[:, sl].reshape(len(vectors), a.shape[1], i.shape[1])
            part = a @ t @ i.T
            densities.append(part + part.swapaxes(-1, -2))
            delta = (a.T @ f @ a) @ t - t @ (i.T @ f @ i)
            diagonal.append(delta.reshape(len(vectors), -1))
        j, k = eri.jk(self.ints.eri, self.ints._exchange, xp.stack(densities))
        dv = (2. if self.restricted else 1.)*j.sum(axis=0) - k
        return xp.concatenate(diagonal, axis=1) + self.project(dv)

    def jacobian(self):
        xp, n, dim = self.xp, self.n, self.dim
        if not dim:
            raise RuntimeError('empty occupied-virtual rotation space')
        budget = 1.e6*self.ints.max_memory
        fixed = 8*(5*dim*dim + 2*self.ints.eri.size + sum(x.size for x in self.ints._half))
        per = 8*(26*n*n+6*dim)
        if budget < fixed+per:
            raise MemoryError('dense orbital Newton step exceeds max_memory')
        block = max(1, min(128, int((budget-fixed)//per)))
        h = xp.empty((dim, dim))
        for k in range(0, dim, block):
            stop = min(dim, k+block)
            h[k:stop] = self.response(xp.eye(stop-k, dim, k=k))
        if not float(xp.max(abs(h-h.T))) < 2.e-9*max(1., float(xp.max(abs(h)))):
            raise ArithmeticError('asymmetric projected orbital Jacobian')
        return .5*(h+h.T)

    def move(self, vector):
        """Exponentiate the real skew orbital generator using its thin SVD."""
        xp = self.xp
        result = []
        for i, a, sl in self.pairs:
            z = vector[sl].reshape(a.shape[1], i.shape[1])
            if z.size:
                u, s, vt = xp.linalg.svd(z, full_matrices=False)
                x, y = i @ vt.T, a @ u
                i = i + (x*(xp.cos(s)-1.)+y*xp.sin(s)) @ vt
                a = a + (y*(xp.cos(s)-1.)-x*xp.sin(s)) @ u.T
            result.append(xp.hstack((i, a)))
        return result[0] if self.restricted else xp.stack(result)

    def canonical(self):
        """Canonicalize within each occupied and virtual space only."""
        xp = self.xp
        energies, coeffs = [], []
        for f, (i, a, _) in zip(self.f, self.pairs, strict=True):
            e, c = [], []
            for span in (i, a):
                if span.shape[1]:
                    eps, u = xp.linalg.eigh(span.T @ f @ span)
                    e.append(eps)
                    c.append(span @ u)
            energies.append(xp.concatenate(e))
            coeffs.append(xp.hstack(c))
        if self.restricted:
            return energies[0], coeffs[0]
        return xp.stack(energies), xp.stack(coeffs)


def polish(ints, coeff, occ, tol, grad_tol, max_cycle):
    """Local Newton solve for a nearly stationary determinant after DIIS."""
    xp = ints._maps.xp
    current = Rotations(ints, xp.asarray(coeff), xp.asarray(occ))
    if not current.norm < 1.e-3:
        raise RuntimeError('DIIS iterate outside the local orbital Newton regime')
    for step in range(1, max_cycle+1):
        spectrum, u = xp.linalg.eigh(current.jacobian())
        keep = abs(spectrum) > max(1., float(xp.max(abs(spectrum))))*1.e-12
        delta = -u[:, keep] @ ((u[:, keep].T @ current.grad)/spectrum[keep])
        delta *= .2/max(.2, float(xp.linalg.norm(delta)))
        previous = current
        for _ in range(8):
            current = Rotations(ints, previous.move(delta), xp.asarray(occ))
            if current.norm < max(previous.norm, grad_tol):
                break
            delta *= .5
        else:
            raise RuntimeError('orbital Newton step did not decrease the SCF residual')
        if current.norm < grad_tol and abs(current.energy-previous.energy) < tol:
            eps, coeff = current.canonical()
            return current.energy, eps, coeff, step
    raise RuntimeError(f'orbital Newton did not converge, final |g| = {current.norm:.4g}')
