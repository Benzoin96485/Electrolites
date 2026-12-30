"""Signed reduced resolvent of a stable real restricted TDHF/TDDFT root."""
import numpy as np
from pyscf import lib

from ._population import array_module
from .soc_td import _diagonalize


def matrices(mf, singlet, o, v, gap, solvent):
    """Construct A and B in (ai,bj) order even for squared-frequency solvers.

    Work directly with the nonsymmetric density response. A solvent-bearing
    SCF was unwrapped by _td_reference, so the transition (not static)
    reaction field is added here once, in the charge channel only.
    """
    xp = array_module(o)
    response = mf.gen_response(singlet=singlet, hermi=0)
    n, no = gap.size, o.shape[1]
    a = xp.diag(gap.ravel())
    b = xp.empty_like(a)
    batch = 16 if xp is np and getattr(mf, '_eri', None) is None else 32
    for i, j in lib.prange(0, n, batch):
        k = xp.arange(i, j)
        dm = (2*v[:, k//no].T[:, :, None])*o[:, k % no].T[:, None, :]
        f = response(dm)
        if solvent is not None and singlet:
            f += solvent.response(dm, transition=True)
        a[i:j] += (v.T @ f @ o).reshape(j-i, n)
        b[i:j] = (v.T @ f.swapaxes(1, 2) @ o).reshape(j-i, n)
    return a, b


class Spectrum:
    """Stable, real symplectic eigenbasis anchored to the supplied TD state."""

    def __init__(self, a, b, energy, x, y, min_gap, root_tol):
        xp = array_module(a)
        n = len(a)
        x, y = x.ravel(), y.ravel()
        sx = a @ x+b @ y-energy*x
        sy = b @ x+a @ y+energy*y
        residual = float(xp.maximum(abs(sx+sy).max(), abs(sx-sy).max()))/np.sqrt(2.)
        if not residual <= root_tol:
            raise RuntimeError(f'TD eigenvector residual {residual:.3g} exceeds {root_tol:.3g}')
        w, u, v = _diagonalize(a, b, False, n, xp, 1.e-8)
        projection = x @ u-y @ v
        k = int(xp.argmax(abs(projection)))
        keep = xp.arange(n) != k
        gap = float(w[0]+w[k])
        if n > 1:
            gap = min(gap, float(xp.min(abs(w[k]-w[keep]))))
        if gap < max(min_gap, 1.e-9):
            raise ValueError('degenerate or insufficiently isolated full TD root')
        # An indefinite-metric overlap can be greater than one. Test the
        # full expansion against a unit column in both signed sectors.
        phase = xp.sign(projection[k])
        projection[k] -= phase
        error = max(float(xp.linalg.norm(projection)), float(xp.linalg.norm(x @ v-y @ u)))
        if abs(w[k]-energy) > root_tol or not error < 5.e-4 or not phase:
            raise ValueError('inconsistent root in the complete full TD spectrum')
        u[:, k] *= phase
        v[:, k] *= phase
        self.a, self.b = a, b
        self.w, self.x, self.y = w, u, v
        self.rank, self.keep, self.gap, self.input_residual = k, keep, gap, residual

    def solve(self, rx, ry):
        """Solve (H - omega eta) du = -r + eta u domega in the tangent space.

        Each source row is H' (x,y), with H the symmetric *energy* matrix.
        The partners (Y,X) have norm -1. They contribute even for the
        selected mode and for one-pair systems.
        """
        xp = array_module(self.a)
        w, u, v, k, keep = self.w, self.x, self.y, self.rank, self.keep
        shape = rx.shape
        rx, ry = rx.reshape(-1, len(w)), ry.reshape(-1, len(w))
        plus = rx @ u+ry @ v
        minus = rx @ v+ry @ u
        dw = plus[:, k].copy()
        plus[:, k] = 0.
        if len(w) > 1:
            plus[:, keep] /= w[k]-w[keep]
        minus /= -(w[k]+w)
        dx = plus @ u.T+minus @ v.T
        dy = plus @ v.T+minus @ u.T
        sx = dx @ self.a+dy @ self.b-w[k]*dx+rx-xp.outer(dw, u[:, k])
        sy = dx @ self.b+dy @ self.a+w[k]*dy+ry+xp.outer(dw, v[:, k])
        tangent = dx @ u[:, k]-dy @ v[:, k]
        residual = xp.max(xp.stack([abs(z).max() for z in (sx, sy, tangent)]))
        return dx.reshape(shape), dy.reshape(shape), dw, float(residual)


def orbital_blocks(mf, singlet, solvent):
    """Build both energy blocks in the current reference orbital order."""
    xp = array_module(mf.mo_coeff)
    c, e, occ = mf.mo_coeff, xp.asarray(mf.mo_energy), xp.asarray(mf.mo_occ)
    gap = e[occ == 0, None]-e[occ > 0]
    if not xp.all(gap > 0):
        raise ValueError('a positive reference orbital gap is required')
    return matrices(mf, singlet, c[:, occ > 0], c[:, occ == 0], gap, solvent)


def refine(mf, singlet, amps, solvent, min_gap, root_tol):
    """Validate the input, then differentiate the same dense eigenpair throughout."""
    xp, occ, energy, plus, minus, _ = amps
    a, b = orbital_blocks(mf, singlet, solvent)
    x, y = (plus+minus)/np.sqrt(2.), (plus-minus)/np.sqrt(2.)
    spectrum = Spectrum(a, b, energy, x, y, min_gap, root_tol)
    k = spectrum.rank
    x, y = [m[:, k].reshape(plus.shape)/np.sqrt(2.) for m in (spectrum.x, spectrum.y)]
    return spectrum, (xp, occ, float(spectrum.w[k]), x+y, x-y, False)
