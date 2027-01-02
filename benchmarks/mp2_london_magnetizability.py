"""Check the London energy with polynomial phases and ordinary real AO integrals."""
import argparse
from itertools import product
import json

import numpy as np
from pyscf import df, gto, scf
from scipy.linalg import solve

from .mp2_magnetizability import MODELS, POINT, differentiate, energy, mag, ri, system


def _powers(l):
    return [(x, y, l-x-y) for x in range(l, -1, -1) for y in range(l-x, -1, -1)]


def _basis(m):
    """Expand each AO set to Cartesian shells with l, l+1 and l+2."""
    out = m.copy()
    out.cart = True
    out._bas = np.vstack([m._bas]*3)
    out._bas[:, gto.ANG_OF] += np.repeat(np.arange(3), m.nbas)
    return out


def _rotation(m):
    return np.eye(m.nao) if m.cart else m.cart2sph_coeff(normalized='sp')


def _coeff(m, aug, field, origin=0.):
    """Expand exp(-i B·(R×r)/2) to second order about each AO center."""
    return _polynomial(m, aug, -.5j*np.cross(field, m.atom_coords()-origin))


def _polynomial(m, aug, factor):
    """Cartesian blocks for 1, f·(r-R), and half its square about each center."""
    rotation = _rotation(m)
    loc, n = aug.ao_loc_nr(), m.nbas
    c = np.zeros((aug.nao, loc[n]), dtype=complex)
    c[:loc[n]] = np.eye(loc[n])
    for sh in range(n):
        l, atom = m.bas_angular(sh), m.bas_atom(sh)
        coeff = lambda z: np.sqrt((2*z+1)/(4*np.pi)) if z < 2 else 1.
        for k in (1, 2):
            source, target = _powers(l), _powers(l+k)
            a, b = loc[sh], loc[k*n+sh]
            block = np.zeros((len(target), len(source)), dtype=complex)
            for axes in product(range(3), repeat=k):
                amp = np.prod(factor[atom, list(axes)])/k
                delta = np.bincount(axes, minlength=3)
                for i, xyz in enumerate(source):
                    j = target.index(tuple(xyz+delta))
                    block[j, i] += amp*coeff(l)/coeff(l+k)
            for j in range(m.bas_nctr(sh)):
                c[b:b+len(target), a:a+len(source)] = block
                a += len(source)
                b += len(target)
    return np.split(c @ rotation, loc[[n, 2*n]])


def _exact(aug):
    """Ordinary real quartets with up to two extra coordinate factors."""
    n = aug.nbas//3
    blocks = {}
    for indices in product(range(3), repeat=4):
        if sum(indices) <= 2:
            shells = tuple(y for x in indices for y in (x*n, x*n+n))
            blocks[indices] = aug.intor('int2e', aosym='s1', shls_slice=shells)

    def perturb(coeff):
        total = 0
        for (i, j, k, l), eri in blocks.items():
            total += np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, coeff[i].conj(), coeff[j],
                               coeff[k].conj(), coeff[l], optimize=True)
        return total
    return perturb


def _fit(m, aug, basis, omega=0.):
    aux = df.addons.make_auxmol(m, basis)
    with aug.with_range_coulomb(omega), aux.with_range_coulomb(omega):
        metric = aux.intor('int2c2e')
        rot = _rotation(aux)
        aux.cart = True
        raw = df.incore.aux_e2(aug, aux) @ rot

    def perturb(coeff):
        c = np.vstack(coeff)
        b = np.einsum('pqP,pi,qj->ijP', raw, c.conj(), c, optimize=True)
        b = b.reshape(-1, len(metric))
        return (b @ solve(metric, b.T, assume_a='pos')).reshape((m.nao,)*4)
    return perturb


def london(mf, auxbasis, frozen, *, field_ecp=None, evaluate=energy):
    """Rebuild all integral matrices at each field without GIAO operators."""
    m = mf.mol
    aug = _basis(m)
    s = aug.intor('int1e_ovlp')
    if bool(m.has_ecp()) != (field_ecp is not None):
        raise ValueError('supply an independent field_ecp only for ECP calculations')
    if field_ecp is not None:
        h = aug.intor('int1e_kin')+aug.intor('int1e_nuc')
    else:
        h = scf.hf.get_hcore(aug)
    angular = aug.intor('int1e_cg_irxp', comp=3, hermi=2)
    rr = aug.intor('int1e_rr', comp=9).reshape(3, 3, aug.nao, aug.nao)
    fit = getattr(mf, 'with_df', None)
    if fit is None or mf.only_dfj or auxbasis is None:
        exact = _exact(aug)
    j = _fit(m, aug, fit.auxbasis) if fit is not None else exact
    k = j if fit is not None and not mf.only_dfj else exact
    g = _fit(m, aug, auxbasis) if auxbasis else exact

    def perturb(field):
        coeff = _coeff(m, aug, field)
        c = np.vstack(coeff)
        a = -.5j*np.einsum('i,ipq->pq', field, angular)
        b = .125*((field @ field)*np.einsum('iipq->pq', rr)
                  -np.einsum('i,j,ijpq->pq', field, field, rr))
        gj = j(coeff)
        gk = k(coeff) if k is not j else gj
        v = g(coeff) if g is not j else gj
        core = c.conj().T @ (h+a+b) @ c
        if field_ecp is not None:
            core += field_ecp(m, field)
        return evaluate(mf, core, c.conj().T @ s @ c, gj, gk, v, frozen)
    return perturb


def check(model='scs', label='water', frozen=1, *, step=.006, gpu=False):
    method, auxbasis, os, ss = MODELS[model]
    mf = ri.solve(system(label), method=method)
    kw = dict(frozen=frozen, origin=POINT, auxbasis=auxbasis, c_os=os, c_ss=ss)
    x = mag.kernel(mf.to_gpu() if gpu else mf, **kw, gauge='london')
    zero, v, y = differentiate(london(mf, auxbasis, frozen), step)
    e = os*zero[1]+ss*zero[2]
    err = dict(model=model, label=label, frozen=frozen, gpu=gpu, step=step,
               e_corr=float(abs(e-x['e_corr'])), residual=x['response_residual'],
               asymmetry=x['asymmetry'])
    corr = os*y[1]+ss*y[2]
    for key, actual in [('scf', y[0]), ('corr', corr), ('total', y[0]+corr)]:
        err[key] = ri.maximum(np.einsum('vi,ij,vj->v', v, x[key], v)-actual)
    return err


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=MODELS, default='scs')
    p.add_argument('--label', default='water')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    print(json.dumps(check(args.model, args.label, args.frozen, gpu=args.gpu), allow_nan=False))
