"""Derive the Ahlrichs DZ basis sets of B-Ne from their definition.

    python benchmarks/dz_basis.py [FILE]

Schaefer, Horn and Ahlrichs, J. Chem. Phys. 97, 2571 (1992), define the DZ sets
{5111/31} as the minimum of the atomic restricted HF energy with respect to all
exponents and contraction coefficients. The article prints the energies and not
the shells. This script repeats the minimization, starting from the split
valence sets {511/31} of the Basis Set Exchange, and compares the energies.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.optimize
from pyscf import gto, lib
from scipy.special import gamma

# Table I, ground states 2P, 3P, 4S, 3P, 2P, 1S
ENERGY_SV = {'B': -24.497559, 'C': -37.641143, 'N': -54.332925, 'O': -74.713746,
             'F': -99.279690, 'Ne': -128.376407}
ENERGY_DZ = {'B': -24.522830, 'C': -37.676346, 'N': -54.379482, 'O': -74.773732,
             'F': -99.354519, 'Ne': -128.467528}
F2 = {1: 0, 2: 5, 3: 15, 4: 15, 5: 20, 6: 30}   # E(p^n) = n(n-1)/2 F0 - c F2/25


def shells(x):
    """PySCF shells from the logarithms of exponents and of coefficient ratios."""
    es, cs = np.exp(x[:8]), np.exp(np.append(0., x[8:12]))
    ep, cp = np.exp(x[12:16]), np.exp(np.append(0., x[16:18]))
    return ([[0, *map(list, zip(es[:5], cs))]] + [[0, [e, 1.]] for e in es[5:]]
            + [[1, *map(list, zip(ep[:3], cp))], [1, [ep[3], 1.]]])


def contract(v, *t):
    return np.einsum('ijkl,ia,jb,kc,ld->abcd', v, *t, optimize=True)


class Atom:
    """Restricted HF of 1s2 2s2 2p^n with one 2p radial function, closed-form integrals."""

    def __init__(self, basis, z):
        self.n = n = z - 4
        t, ovlp, hcore, es, norms = [], [], [], [], []
        for am in (0, 1):
            block = [np.array(b[1:]) for b in basis if b[0] == am]
            e = np.concatenate([b[:, 0] for b in block])
            q = e[:, None] + e
            g = gamma(am + 1.5)/2
            norm = np.sqrt((2*e)**(am + 1.5)/g)
            nn = np.outer(norm, norm)
            s = g/q**(am + 1.5)*nn
            h = s*(2*am + 3)*np.outer(e, e)/q - z*gamma(am + 1)/2/q**(am + 1)*nn
            c = scipy.linalg.block_diag(*[b[:, 1:] for b in block])
            t.append(c)
            ovlp.append(c.T@s@c)
            hcore.append(c.T@h@c)
            es.append(e)
            norms.append(norm)
        self.ovlp, self.hcore = ovlp, hcore
        (s, p), (ns, np_) = es, norms
        ts, tp = t
        nss, npp, nsp = np.outer(ns, ns), np.outer(np_, np_), np.outer(ns, np_)
        # Slater integrals of multipole k: a = exponents of electron 1, b = of electron 2
        c0 = gamma(1.5)/4
        a, b = (s[:, None] + s)[:, :, None, None], s[:, None] + s
        self.jss = contract(c0/(a*b*np.sqrt(a + b))*np.multiply.outer(nss, nss), ts, ts, ts, ts)
        b = p[:, None] + p
        u = a + b
        f0 = c0*(1/(a*b*b*u**.5) + .5/(a*b*u**1.5))
        self.jsp = contract(f0*np.multiply.outer(nss, npp), ts, ts, tp, tp)
        a, b = (s[:, None] + p)[:, :, None, None], s[:, None] + p
        g1 = gamma(2.5)/4/(a*b*(a + b)**1.5)
        self.ksp = contract(g1*np.multiply.outer(nsp, nsp), ts, tp, ts, tp)/3
        a, b = (p[:, None] + p)[:, :, None, None], p[:, None] + p
        u = a + b
        f0 = c0*(1/(a*a*b*b*u**.5) + .5*(1/(a*a*b) + 1/(a*b*b))/u**1.5 + .75/(a*b*u**2.5))
        f2 = gamma(3.5)/4/(a*b*u**2.5)/25
        self.vpp = contract(((n - 1)/n*f0 - 2*F2[n]/n**2*f2)*np.multiply.outer(npp, npp),
                            tp, tp, tp, tp)

    def fock(self, ds, dp):
        """Fock matrices of the s and p shells, and the energy."""
        hs, hp = self.hcore
        vss = np.einsum('abcd,cd->ab', self.jss, ds) - .5*np.einsum('acbd,cd->ab', self.jss, ds)
        vsp = np.einsum('abij,ij->ab', self.jsp, dp) - .5*np.einsum('aibj,ij->ab', self.ksp, dp)
        vps = np.einsum('abij,ab->ij', self.jsp, ds) - .5*np.einsum('aibj,ab->ij', self.ksp, ds)
        vpp = np.einsum('ijkl,kl->ij', self.vpp, dp)
        e = np.sum(ds*(hs + .5*vss + vsp)) + np.sum(dp*(hp + .5*vpp))
        return hs + vss + vsp, hp + vps + vpp, e

    def energy(self, cs, cp):
        """Energy of given occupied orbitals after orthonormalization."""
        ss, sp = self.ovlp
        ds = 2*cs@np.linalg.solve(cs.T@ss@cs, cs.T)
        dp = self.n*cp@np.linalg.solve(cp.T@sp@cp, cp.T)
        return self.fock(ds, dp)[2]

    def scf(self):
        """Energy and occupied orbitals."""
        ss, sp = self.ovlp
        fs, fp = self.hcore
        diis = lib.diis.DIIS()
        for _ in range(300):
            cs = scipy.linalg.eigh(fs, ss)[1][:, :2]
            cp = scipy.linalg.eigh(fp, sp)[1][:, :1]
            ds, dp = 2*cs@cs.T, self.n*cp@cp.T
            fs, fp, e = self.fock(ds, dp)
            error = np.append((fs@ds@ss - ss@ds@fs).ravel(), (fp@dp@sp - sp@dp@fp).ravel())
            if abs(error).max() < 1e-10:
                return e, cs, cp
            f = diis.update(np.append(fs.ravel(), fp.ravel()), error)
            fs, fp = f[:fs.size].reshape(fs.shape), f[fs.size:].reshape(fp.shape)
        raise RuntimeError('atomic SCF did not converge')


def gradient(x, z, h=2e-3):
    """Derivative of the SCF energy. Fixed orbitals suffice because the energy is variational."""
    _, cs, cp = Atom(shells(x), z).scf()
    out = np.zeros(x.size)
    for i in range(x.size):
        for m, w in ((1, 8.), (-1, -8.), (2, -1.), (-2, 1.)):
            y = x.copy()
            y[i] += m*h
            out[i] += w*Atom(shells(y), z).energy(cs, cp)/(12*h)
    return out


def split_valence(table):
    """The s and p shells of def2-SV(P), which are the SV sets of the article."""
    return {z: [[am, *prims] for am, prims in table[str(z)] if am < 2] for z in range(5, 11)}


def start(sv, factor):
    """Initial DZ parameters: SV set with the five inner s exponents enlarged."""
    inner, s1, s2, p1, p2 = (np.array(b[1:]) for b in sv)
    return np.concatenate([
        np.log(np.concatenate([factor*inner[:, 0], [inner[-1, 0], s1[0, 0], s2[0, 0]]])),
        np.log(inner[1:, 1]/inner[0, 1]), np.log(np.append(p1[:, 0], p2[0, 0])),
        np.log(p1[1:, 1]/p1[0, 1])])


def optimize(args):
    """Trust-region Newton minimization with numerical derivatives."""
    z, sv, factor = args

    def value(x):
        return Atom(shells(x), z).scf()[0]

    def grad(x):
        return gradient(x, z)

    def hess(x):
        h = np.array([(grad(x + d) - grad(x - d))/2e-3 for d in 1e-3*np.eye(18)])
        return .5*(h + h.T)
    x = scipy.optimize.minimize(value, start(sv, factor), jac=grad, hess=hess, method='trust-exact',
                                options=dict(gtol=1e-6, maxiter=300, initial_trust_radius=.3)).x
    for _ in range(3):                    # the energy is flat to rounding, the gradient is not
        x = x - np.linalg.solve(hess(x), grad(x))
    return z, factor, x, value(x), abs(grad(x)).max(), np.linalg.eigvalsh(hess(x))[0]


def report(name, label, e, ref, note=''):
    print(f'{name:2s} {label:3s} E {e:.8f} article {ref:.6f} difference {e-ref:9.1e}{note}', flush=True)


def derive(table):
    """DZ shells of B-Ne as {z: [[l, [[exponent, coefficient], ...]], ...]}."""
    sv = split_valence(table)
    for z in sv:                                     # test of the energy function
        name = gto.mole._symbol(z)
        report(name, 'SV', Atom(sv[z], z).scf()[0], ENERGY_SV[name])
    result = {}
    jobs = [(z, sv[z], f) for z in sv for f in (1.7, 2.2)]
    with ProcessPoolExecutor(12) as pool:
        for z, factor, x, e, g, w in pool.map(optimize, jobs):
            name = gto.mole._symbol(z)
            spread = abs(x - result[z]).max() if z in result else 0.
            result.setdefault(z, x)
            report(name, 'DZ', e, ENERGY_DZ[name], f' start {factor} gradient {g:.0e} lowest '
                   f'curvature {w:.1e} parameter change {spread:.0e}')
    return {str(z): [[am, [[float(f'{e:.9g}'), float(f'{c:.9g}')] for e, c in prims]]
                     for am, *prims in shells(x)] for z, x in result.items()}


if __name__ == '__main__':
    path = Path(__file__).parents[1]/'electrolites'/'data'/'basis_3c.json'
    out = derive(json.loads(path.read_text())['sets']['def2-SV(P)'])
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out))
