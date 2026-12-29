"""Atomic model densities for the ZORA potential of van Wuellen (1998).

The article defines each density by an atomic ZORA Kohn-Sham calculation (BP86,
spherical, neutral) and a Coulomb-norm fit to normalised s Gaussians with exponents
of at least 0.1. It prints no coefficients. This module repeats both steps on a radial
grid. The results are stored in data/zora_model_density.json:

    python -m electrolites._zora_density      # writes the table again

They are not the densities of ORCA or of any other program. See docs/M6_DKH_ZORA.md.
"""
import functools
import json
from importlib.resources import files

import numpy as np
import scipy.linalg
from pyscf import lib
from pyscf.data import elements
from pyscf.dft import libxc
from scipy.special import erf, gamma, gammainc, gammaincc

TABLE = files('electrolites') / 'data' / 'zora_model_density.json'
MAX_Z = 103
SMALLEST = .1                     # smallest exponent of the fit, as in the article
RATIO = 1.6
FIT_ERROR = 1e-9                  # hartree, Coulomb norm; the article reports 1e-4
STEEPEST = (3e4, 3e3, 3e2, 1e2)   # largest orbital exponents over Z^2, by l


class RadialAtom:
    """Spherical spin-restricted Kohn-Sham atom in even-tempered Gaussians.

    The ZORA kinetic energy uses the Coulomb and LDA potential of the actual density.
    """

    def __init__(self, z, xc='b88,p86', light_speed=lib.param.LIGHT_SPEED, ratio=1.9,
                 smallest=.015, points=1200):
        self.z, self.xc, self.c = z, xc, light_speed
        self.occupation = [n for n in elements.CONFIGURATION[z] if n]
        x = np.linspace(np.log(1e-7 / z), np.log(60.), points)
        self.r = r = np.exp(x)
        self.w = w = r**3 * (x[1] - x[0])            # trapezoid for r^2 dr
        self.shells = []
        for k in range(len(self.occupation)):
            n = int(np.ceil(np.log(STEEPEST[k] * z**2 / smallest) / np.log(ratio)))
            a = smallest * ratio**np.arange(n + 1)
            norm = np.sqrt(2 * (2 * a)**(k + 1.5) / gamma(k + 1.5))[:, None]
            f = norm * r**k * np.exp(-a[:, None] * r**2)
            df = (k / r - 2 * a[:, None] * r) * f
            p = a[:, None] + a
            y = p[:, :, None] * r**2
            # potential of the radial product r^2k exp(-p r^2)
            v = (gammainc(k + 1.5, y) * gamma(k + 1.5) / (2 * p[:, :, None]**(k + 1.5) * r)
                 + gammaincc(k + 1., y) * gamma(k + 1.) / (2 * p[:, :, None]**(k + 1.)))
            v *= norm[:, :, None] * norm[None, :, :]
            self.shells.append((k, f, df, (f * w) @ f.T, v))

    def density(self, dms):
        """rho, d rho/dr and the Coulomb potential of the electrons."""
        rho = sum(np.einsum('ig,ij,jg->g', f, d, f) for d, (_, f, _, _, _) in
                  zip(dms, self.shells)) / (4 * np.pi)
        slope = sum(2 * np.einsum('ig,ij,jg->g', f, d, df) for d, (_, f, df, _, _) in
                    zip(dms, self.shells)) / (4 * np.pi)
        coulomb = sum(np.einsum('ij,ijg->g', d, v) for d, (*_, v) in zip(dms, self.shells))
        return rho, slope, coulomb

    def screening(self, rho, coulomb):
        """Electronic part of the potential in the ZORA kinetic energy."""
        return coulomb + libxc.eval_xc('lda,vwn', rho, deriv=1)[1][0]

    def fock(self, dms):
        """Fock matrices with the kinetic energy of the same density, and the energy."""
        r, w, nuc = self.r, self.w, -self.z / self.r
        rho, slope, coulomb = self.density(dms)
        zero = np.zeros_like(rho)
        gga = libxc.xc_type(self.xc) == 'GGA'
        args = np.array([rho, slope, zero, zero]) if gga else rho
        exc, vxc = libxc.eval_xc(self.xc, args, deriv=1)[:2]
        kinetic = self.c**2 / (2 * self.c**2 - nuc - self.screening(rho, coulomb))
        out, energy = [], 4 * np.pi * np.sum(w * rho * (nuc + .5 * coulomb + exc))
        for d, (k, f, df, _, _) in zip(dms, self.shells):
            t = (df * w * kinetic) @ df.T + (f * w * kinetic * k * (k + 1) / r**2) @ f.T
            h = t + (f * w * (nuc + coulomb + vxc[0])) @ f.T
            if gga:
                x = (f * w * 2 * vxc[1] * slope) @ df.T
                h = h + x + x.T
            out.append(h)
            energy += np.sum(t * d)
        return out, energy

    def run(self, tol=1e-9, max_cycle=200):
        """Occupy the lowest shells of the ground configuration; returns self."""
        diis = lib.diis.DIIS()
        diis.space = 8
        half = [scipy.linalg.inv(np.linalg.cholesky(s)) for *_, s, _ in self.shells]

        def fill(focks):
            dms = []
            for n, h, x, (k, *_) in zip(self.occupation, focks, half, self.shells):
                c = x.T @ np.linalg.eigh(x @ h @ x.T)[1]
                occ = np.clip(n - (4 * k + 2) * np.arange(c.shape[1]), 0, 4 * k + 2)
                dms.append((c * occ) @ c.T)
            return dms
        # start from a screened nucleus
        v = -(1 + (self.z - 1) * np.exp(-self.r * self.z**(1 / 3))) / self.r
        dms = fill([(df * self.w) @ df.T / 2 + (f * self.w * (
            k * (k + 1) / (2 * self.r**2) + v)) @ f.T for k, f, df, _, _ in self.shells])
        for _ in range(max_cycle):
            focks, self.energy = self.fock(dms)
            error = [x @ (h @ d @ s - s @ d @ h) @ x.T for x, h, d, (*_, s, _) in
                     zip(half, focks, dms, self.shells)]
            self.residual = max(abs(e).max() for e in error)
            if self.residual < tol * self.z**2:
                self.dms = dms
                self.rho, _, self.coulomb = self.density(dms)
                return self
            vec = diis.update(np.hstack([h.ravel() for h in focks]),
                              np.hstack([e.ravel() for e in error]))
            sizes = np.cumsum([h.size for h in focks])[:-1]
            dms = fill([m.reshape(h.shape) for m, h in zip(np.split(vec, sizes), focks)])
        raise RuntimeError(f'atomic calculation of Z={self.z} not converged '
                           f'({self.residual:.1e})')


def fit(atom, tol=FIT_ERROR, ratio=RATIO):
    """(exponents, charges, error): rho = sum_i q_i (a_i/pi)^1.5 exp(-a_i r^2).

    Minimises (rho - fit | rho - fit) with sum q = Z over 0.1 ratio^k. Steeper functions
    are added until the error is below ``tol`` or stops falling, which is the limit
    set by the smallest exponent for diffuse valence shells.
    """
    w = 4 * np.pi * atom.w * atom.rho
    own = np.sum(w * atom.coulomb)
    error = np.inf
    for n in range(4, 60):
        last, a = error, SMALLEST * ratio**np.arange(n)
        m = np.zeros((n + 1, n + 1))
        m[:n, :n] = 2 / np.sqrt(np.pi) * np.sqrt(a[:, None] * a / (a[:, None] + a))
        m[n, :n] = m[:n, n] = 1
        b = np.append(erf(np.sqrt(a)[:, None] * atom.r) / atom.r @ w, atom.z)
        q = np.linalg.solve(m, b)[:n]
        error = own - 2 * q @ b[:n] + q @ m[:n, :n] @ q
        if error < tol or last - error < tol:
            break
    return a, q, error


@functools.cache
def table():
    """Stored charges by atomic number."""
    data = json.loads(TABLE.read_text())
    return {int(z): (data['smallest'] * data['ratio']**np.arange(len(q)),
                     np.array(q)) for z, q in data['charges'].items()}


def main():
    charges = {}
    for z in range(1, MAX_Z + 1):
        a, q, error = fit(RadialAtom(z).run())
        print(f'{elements.ELEMENTS[z]:2s} {len(a):3d} functions, error {error:.1e} Eh, '
              f'largest charge {abs(q).max():.1f}', flush=True)
        charges[z] = [round(x, 10) for x in q]
    TABLE.write_text(json.dumps(dict(
        description='Fitted atomic ZORA/BP86 densities, sum_i q_i (a_i/pi)^1.5 exp(-a_i r^2), '
                    'a_i = smallest * ratio^i, atomic units. Generated by _zora_density.py.',
        smallest=SMALLEST, ratio=RATIO, charges=charges), separators=(',', ':')) + '\n')


if __name__ == '__main__':
    main()
