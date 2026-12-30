"""Check GPU Coulomb transformations against scalar and four-index controls.

python -m benchmarks.eri_sp --legacy
"""
import argparse
import json

import numpy as np
from pyscf import gto
from scipy.special import hyp1f1


def pair_case(delta=.0006, scale=1.):
    """Two nearly coincident Gaussian products on well-separated nuclei."""
    a = 1.+delta
    xyz = np.array([1.2, -.7, .85])*scale
    basis = {'H1': [[0, [1., 1.]], [0, [a, 1.]], [1, [a, 1.]]],
             'H2': [[0, [1., 1.]]]}
    mol = gto.M(atom=[('H1', np.zeros(3)), ('H2', xyz)], unit='Bohr', basis=basis, verbose=0)
    p, q = a+1., 2.
    u, v = xyz/p, xyz/q
    rho = p*q/(p+q)
    return mol, a, u, v, rho, rho*np.sum((u-v)**2)


def primitive(delta, omega=0., scale=1., *, limit=False):
    """Independent normalized (s_A s_B|s_A s_B) and (p_A s_B|s_A s_B)."""
    mol, a, u, v, rho, x = pair_case(delta, scale)
    r2 = mol.atom_coord(1) @ mol.atom_coord(1)
    p, q = a+1., 2.
    w = (2.*np.pi**2.5 / (p*q*np.sqrt(p+q))
         * (2./np.pi)**3 * a**.75 * np.exp(-(a/p+1./q)*r2))

    def value(theta):
        z = theta*x
        f0 = 1. if limit else hyp1f1(.5, 1.5, -z)
        f1 = 1./3 if limit else hyp1f1(1.5, 2.5, -z)/3.
        l1 = 2*np.sqrt(a)*(u*f0-theta*rho/p*(u-v)*f1)
        return w*np.sqrt(theta)*np.r_[f0, l1]

    if omega == 0.:
        return value(1.)
    lr = value(omega**2/(omega**2+rho))
    return lr if omega > 0. else value(1.)-lr


def transform(mol, omega=0., *, legacy=False):
    import cupy as cp
    from gpu4pyscf.scf import int4c2e
    from electrolites import fastmp2

    if legacy:
        # Reassemble the half-weighted within-pair permutations.
        x = int4c2e.get_int4c2e(mol, omega=omega)
        x = x + x.swapaxes(0, 1)
        return cp.asnumpy(x+x.swapaxes(2, 3))
    u = cp.eye(mol.nao)
    return cp.asnumpy(fastmp2.get_int4c2e_ovpq(mol, u, u, u, u, omega=omega))


def probe(delta, omega=0., *, legacy=False, scale=1.):
    mol, *_, x = pair_case(delta, scale)
    # Contractions are sorted on angular momentum. A contributes two
    # s functions and one Cartesian p shell. B contributes the final s.
    ref = primitive(delta, omega, scale)
    approx = primitive(delta, 0., scale, limit=x < 3.e-7)
    with mol.with_range_coulomb(omega):
        cpu = mol.intor('int2e')
    row = dict(delta=delta, scale=scale, argument=x, omega=omega,
               exact=ref.tolist(), cpu=cpu[1:5, 5, 0, 5].tolist())
    for tag in (['local', 'legacy'] if legacy else ['local']):
        tensor = transform(mol, omega, legacy=(tag == 'legacy'))
        y = tensor[1:5, 5, 0, 5]
        row[tag] = dict(value=y.tolist(), error=float(abs(y-ref).max()),
                        full_error=float(abs(tensor-cpu).max()),
                        limit_error=float(abs(y-approx).max()))
    return row


def lithium_hydride(omega, *, legacy=False):
    from pyscf import scf

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)
    c = mf.mo_coeff
    with mol.with_range_coulomb(omega):
        ref = mol.intor('int2e')
    row = dict(omega=omega, reference=float(ref[0, 0, 0, 0]))
    for tag in (['local', 'legacy'] if legacy else ['local']):
        values = transform(mol, omega, legacy=(tag == 'legacy'))
        error = values-ref
        mo = np.einsum('ijkl,ip,jq,kr,ls->pqrs', error, c[:, :2], c, c, c, optimize=True)
        row[tag] = dict(value=float(values[0, 0, 0, 0]), ao=float(abs(error).max()),
                        above=float((abs(error) > 1.e-11).sum()), mo=float(abs(mo).max()))
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--legacy', action='store_true')
    args = p.parse_args()
    for d in (0., .0001, .0003, .0006, .001, .0012, .0014, .002, .02, .2, 2., 8.):
        print(json.dumps(probe(d, legacy=args.legacy)))
    for w in (0., .4, -.4):
        print(json.dumps(lithium_hydride(w, legacy=args.legacy)))
        if w:
            print(json.dumps(probe(.0006, w, legacy=args.legacy)))
