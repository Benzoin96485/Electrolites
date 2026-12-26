"""Valence s,p NDDO integrals and their analytic Cartesian derivatives.

The resonance overlaps use prolate spheroidal moments of Slater functions.
The two-center interaction uses local point multipoles and differentiates
their tensor rotation without differentiating a choice of transverse axes.
See docs/M6_NDDO.md for references and units.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import exp, sqrt

import numpy as np
from scipy.optimize import brentq

from ._ndo_slater import overlap_sp
from .nddo_params import BORON_AM1, PAIR_REPULSION, Parameters


@dataclass(frozen=True)
class Atom:
    symbol: str
    n: int
    core: int
    p: Parameters
    method: str
    ev: float
    bohr: float
    profile: str

    @property
    def nbf(self):
        return 1 if self.symbol == 'H' else 4

    @property
    def shells(self):
        return tuple((self.n, z, 1.) for z in (self.p.zs, self.p.zp)[:1 if self.nbf == 1 else 2])


@lru_cache(maxsize=128)
def one_center(atom):
    """Cartesian one-center integrals in (s,x,y,z) order."""
    p = atom.p
    g = np.zeros((4, 4, 4, 4))
    g[0, 0, 0, 0] = p.gss
    for i in range(1, atom.nbf):
        g[i, i, 0, 0] = g[0, 0, i, i] = p.gsp
        g[i, i, i, i] = p.gpp
        for j in range(i):
            if j:
                g[j, j, i, i] = g[i, i, j, j] = p.gp2
            h = .5*(p.gpp-p.gp2) if j else p.hsp
            g[i, j, i, j] = g[j, i, i, j] = h
            g[i, j, j, i] = g[j, i, j, i] = h
    return g/atom.ev


@lru_cache(maxsize=128)
def _charges(atom):
    """Local two-center charge representation W[orbital pair, point].

    The length rho on each point is half the soft core at coincident
    identical sites. Dipole and quadrupole lengths are fixed by the
    one-center exchange integrals.
    """
    p, ev, n = atom.p, atom.ev, atom.n
    xyz, rho, weights = [], [], []

    def add(i, j, w, r, position):
        mat = np.zeros((4, 4))
        mat[i, j] = mat[j, i] = w
        xyz.append(position)
        rho.append(r)
        weights.append(mat.ravel())

    zero = np.zeros(3)
    add(0, 0, 1., .5*ev/p.gss, zero)
    if atom.nbf > 1:
        weights[0] = np.eye(4).ravel()
        d = ((2*n+1)*(4*p.zs*p.zp)**(n+.5)
             / ((p.zs+p.zp)**(2*n+2)*sqrt(3)))
        q = sqrt((4*n*n+6*n+2)/20)/p.zp

        def dipole(s):
            return .5*(1/s-1/sqrt(s*s+4*d*d))

        def quadrupole(s):
            return .25*(1/s-2/sqrt(s*s+4*q*q)+1/sqrt(s*s+8*q*q))

        hsp = max(p.hsp, 1e-7)/ev
        hpp = max((p.gpp-p.gp2)/2, .1 if atom.profile == 'mopac' else 1e-8)/ev
        rd = .5*brentq(lambda r: dipole(r)-hsp, 1e-8, 1e5)
        rq = .5*brentq(lambda r: quadrupole(r)-hpp, 1e-8, 1e5)
        for i, u in enumerate(np.eye(3), 1):
            add(i, i, -.5, rq, zero)
            for a in (-1, 1):
                add(i, 0, a*.5, rd, a*d*u)
                add(i, i, .25, rq, 2*a*q*u)
                for j, v in enumerate(np.eye(3)[:i-1], 1):
                    for b in (-1, 1):
                        add(i, j, a*b*.25, rq, q*(a*u+b*v))
    return np.array(xyz), np.array(rho), np.array(weights).T


@lru_cache(maxsize=256)
def _pair(a, b):
    x, r, u = _charges(a)
    y, s, v = _charges(b)
    delta = y[None, :, :] - x[:, None, :]
    transverse = (r[:, None]+s)**2 + (delta[:, :, 1:]**2).sum(axis=2)
    return delta[:, :, 0], transverse, u, v


def _eri(a, b, r):
    offsets, widths, u, v = _pair(a, b)
    z = r + offsets
    kernel = 1/np.sqrt(widths+z*z)
    eri = u @ kernel @ v.T
    deriv = u @ (-z*kernel**3) @ v.T
    # The two perpendicular pi directions are interchangeable. Complete
    # their shear integral by axial invariance of the rank-four tensor.
    for g in (eri, deriv):
        shear = .5*(g[10, 10]-g[10, 15])
        g[11, 11] = g[11, 14] = g[14, 11] = g[14, 14] = shear
    return eri, deriv


def _gaussians(a, b):
    if a.method == 'AM1' and a.symbol == 'B' and a.profile == 'mopac':
        other = 'halogen' if b.symbol in ('F', 'Cl', 'Br', 'I') else b.symbol
        if other in BORON_AM1:
            return BORON_AM1[other]
    return a.p.gaussians


def _nuclear(a, b, r, gamma, dgamma):
    """MNDO repulsion and the extra AM1/PM3 Gaussian terms.

    r and returned derivatives are in atomic units. Empirical exponents
    and Gaussian centers use angstroms.
    """
    u = r*a.bohr
    if a.profile == "mopac":
        bond = PAIR_REPULSION[a.method].get(tuple(sorted((a.symbol, b.symbol))))
        if bond is not None:
            alpha, x = bond
            term = 2*x*exp(-alpha*u)
            factor = a.core*b.core
            return (factor*gamma*(1+term),
                    factor*(dgamma*(1+term)-a.bohr*alpha*term*gamma))
    scale, deriv = 1., 0.
    extra = dextra = 0.
    for left, right in ((a, b), (b, a)):
        alpha = left.p.alpha
        term = exp(-alpha*u)
        if left.symbol in ('N', 'O') and right.symbol == 'H':
            scale += u*term
            deriv += (1-alpha*u)*term
        else:
            scale += term
            deriv -= alpha*term
        for k, width, center in _gaussians(left, right):
            term = k*exp(-width*(u-center)**2)/u
            extra += term
            dextra -= term*(1/u+2*width*(u-center))
    factor = a.core*b.core
    value = gamma*scale + extra/a.ev
    slope = dgamma*scale + a.bohr*(gamma*deriv+dextra/a.ev)
    return factor*value, factor*slope


def pair(a, b, vector, gradient=False):
    """Transform the local interaction to the lab. Vector points A -> B.

    Return the four-index integrals, resonance integrals and core energy
    or their derivatives with respect to the displacement vector.
    """
    r = np.linalg.norm(vector)
    if not np.isfinite(r) or r < 1e-8:
        raise ValueError('NDDO: nonfinite or coincident nuclei')
    axis = vector/r
    second = np.cross(axis, np.eye(3)[abs(axis).argmin()])
    second /= np.linalg.norm(second)
    rot = np.eye(4)
    rot[1:, 1:] = [axis, second, np.cross(axis, second)]
    two = np.kron(rot, rot)
    eri, deri = _eri(a, b, r)
    en, den = _nuclear(a, b, r, eri[0, 0], deri[0, 0])
    eri = two.T @ eri @ two
    ov, dov = overlap_sp(a.n, b.n, (a.p.zs, a.p.zp), (b.p.zs, b.p.zp), r)
    beta_a = np.array([a.p.betas, *([a.p.betap]*3)])
    beta_b = np.array([b.p.betas, *([b.p.betap]*3)])
    factor = (beta_a[:, None]+beta_b)/(2*a.ev)
    h = factor*(rot.T @ ov @ rot)
    if not gradient:
        return eri.reshape(4, 4, 4, 4), h, en

    radial = two.T @ deri @ two
    dh = factor*(rot.T @ dov @ rot)
    de, dh1 = [], []
    # A minimal rotation carries the bond axis into its differential.
    # The free rotation about it cancels for an axially symmetric tensor.
    for i in range(3):
        omega = np.zeros((4, 4))
        omega[i+1, 1:] += axis/r
        omega[1:, i+1] -= axis/r
        both = np.kron(omega, np.eye(4)) + np.kron(np.eye(4), omega)
        de.append(axis[i]*radial + both @ eri + eri @ both.T)
        dh1.append(axis[i]*dh + omega @ h + h @ omega.T)
    return np.array(de).reshape(3, 4, 4, 4, 4), np.array(dh1), den*axis
