"""Independent whole-space audit of the doublet DOMO/SOMO pair density.

This is an initial-guess diagnosis, separate from the CC property driver.
The DLPNO pair builder, HFLD and its NEV-PNO code are not used.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from pyscf import df, gto, lo

from benchmarks.dlpno_hfc import ARCHIVE, CASES, mean_field
from electrolites.dlpno.ref_uhf import qro
from electrolites.dlpno.reference_cpu import minimum_boys
from electrolites.dlpno.setup import count_frozen_core


def _parity(mol, coeff):
    """Resolve reflection through a coordinate plane in the spherical AO basis."""
    axes = np.where(np.max(abs(mol.atom_coords()), axis=0) < 1e-12)[0]
    if len(axes) != 1:
        return None
    blocks = []
    for shell in range(mol.nbas):
        angular = mol.bas_angular(shell)
        cart = [(x, y, angular-x-y) for x in range(angular, -1, -1)
                for y in range(angular-x, -1, -1)]
        sign = (-1.)**np.asarray(cart)[:, axes[0]]
        transform = gto.cart2sph(angular)
        reflection = np.linalg.lstsq(transform, sign[:, None]*transform, rcond=None)[0]
        blocks.extend([reflection]*mol.bas_nctr(shell))
    op = coeff.T @ mol.intor('int1e_ovlp') @ block_diag(*blocks) @ coeff
    np.testing.assert_allclose(op @ op, np.eye(len(op)), atol=1e-8, rtol=0)
    return op


def _loss(g, t, y, left=None):
    """E(projected) - E(full) with both factors projected independently."""
    x = left if left is not None else y
    return float(np.sum((x.T @ g @ y)*(x.T @ t @ y))-np.sum(g*t))


def _pair(k, eps, fa, fb, fvir, fia, cut):
    """ip external external (Viab) energy and two UMP2 spin channels."""
    g = k[:-1, :-1]
    fi = .5*(fa[0]+fb[0])
    t = g/(fi+fa[1]-np.add.outer(eps, eps))
    sf = (k[-1, :-1]-fia)/(fi-eps)
    plus, minus = t+t.T, t-t.T
    d = .5*plus @ plus.T + (2/3)*np.outer(sf, sf)
    w, q = np.linalg.eigh(d)
    keep = w >= cut if cut > 0 else np.ones(len(w), bool)
    y = q[:, keep]
    e = np.sum((2*g-g.T)*t)
    singlet = .25*_loss(g+g.T, plus, y)
    triplet = .75*_loss(g-g.T, minus, y)
    loss = _loss(2*g-g.T, t, y)
    # A diagnostic rescue. Take the span of the kept directions and
    # the antisymmetric amplitude without assigning it a density weight.
    more = np.column_stack([y, minus])
    u, sv, _ = np.linalg.svd(more, full_matrices=False)
    z = u[:, sv > np.finfo(float).eps*max(more.shape)*sv[0]]
    ea, eb = fvir
    aa = (g-g.T)/(sum(fa)-np.add.outer(ea, ea))
    ba = k[:, :-1]/(fb[0]+fa[1]-np.add.outer(eb, ea))
    trace = float(w[keep].sum()/w.sum()) if w.sum() else 1.
    record = dict(rank=int(keep.sum()), dimension=len(w), trace=trace,
                  viab=float(e), loss=loss, singlet=singlet, triplet=triplet,
                  aug_rank=z.shape[1], augmented=_loss(2*g-g.T, t, z),
                  aa=.5*_loss(g-g.T, aa, y),
                  ab=_loss(k[:, :-1], ba, y, block_diag(y, 1.)))
    return record, y


def projection(mf, cut=1e-11, *, mode='spin_blocks', separate=True, core_ratio=.01, with_spaces=False):
    """Audit a complete virtual RI basis, with both spin Focks from the QRO determinant.

    The core ratio is an explicit control printed by the ordinary native
    DLPNO-CCSD calculation. It does not set a production threshold.
    """
    if not np.isfinite([cut, core_ratio]).all() or min(cut, core_ratio) < 0.:
        raise ValueError('Expected a nonnegative cutoff and core ratio')
    mol = mf.mol
    c, nd, ns = qro(mf, qro_fock=mode)
    if ns != 1 or nd == 0:
        raise ValueError('Expected a doublet with doubly occupied orbitals')
    na = nd+ns
    dm = np.stack([c[:, :n] @ c[:, :n].T for n in (na, nd)])
    f = mf.get_hcore()+mf.get_veff(mol, dm)
    occ = c[:, :na].copy()
    nc = count_frozen_core(mol) if separate else 0
    for sl in (slice(0, nc), slice(nc, nd)):
        block = c[:, sl]
        if block.shape[1] > 1:
            seed = lo.Boys(mol, block).get_init_guess('atomic')
            occ[:, sl] = minimum_boys(mol, block @ seed)[0]
    v = c[:, na:]
    eps, u = np.linalg.eigh(v.T @ f.mean(axis=0) @ v)
    v = v @ u
    cv = np.column_stack((v, c[:, nd]))
    # Direct RI metric solves and ordinary MO transforms.
    aux = df.addons.make_auxmol(mol, df.autoaux(mol))
    b = df.incore.aux_e2(mol, aux)
    bia = np.einsum('mnP,mi,na->iPa', b, occ, cv, optimize=True)
    pp = np.linalg.solve(aux.intor('int2c2e'), bia[nd])
    fo = np.array([np.diag(occ.T @ ff @ occ) for ff in f])
    fv = np.diag(v.T @ f[0] @ v), np.diag(cv.T @ f[1] @ cv)
    data = [_pair(bia[i].T @ pp, eps, fo[0, [i, nd]], fo[1, [i, nd]], fv,
                  occ[:, i] @ f[0] @ v, cut*(core_ratio if i < nc else 1.))
            for i in range(nd)]
    pairs, spaces = zip(*data)
    reflection = _parity(mol, np.column_stack((occ, v)))
    parity = None
    if reflection is not None:
        even = round(.5*(v.shape[1]+np.trace(reflection[na:, na:])))
        parity = dict(occupied=np.diag(reflection)[:na].tolist(), even=even, odd=v.shape[1]-even)
    totals = {k: sum(p[k] for p in pairs)
              for k in ('viab', 'loss', 'singlet', 'triplet', 'aa', 'ab', 'augmented')}
    record = dict(pairs=pairs, parity=parity, **totals)
    if with_spaces:
        return record, occ, v, spaces
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('molecules', nargs='*', default=list(CASES))
    p.add_argument('--cut', type=float, default=1e-11)
    p.add_argument('--core-ratio', type=float, default=.01)
    p.add_argument('--mix-core', action='store_true')
    p.add_argument('--qro-fock', default='spin_blocks', choices=('average', 'spin_blocks'))
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    native = json.loads(ARCHIVE.read_text()) if ARCHIVE.exists() else {}
    result = {}
    for name in args.molecules:
        r = result[name] = projection(mean_field(name), args.cut, mode=args.qro_fock,
                                      core_ratio=args.core_ratio, separate=not args.mix_core)
        print(name, 'ranks', [q['rank'] for q in r['pairs']], r['parity'])
        print('Losses (microhartree)', {k: r[k]*1e6 for k in
                                       ('loss', 'singlet', 'triplet', 'aa', 'ab', 'augmented')})
        if name in native and args.cut == 1e-11:
            ref = native[name]['1e-11']
            print('Native Viab, AA, AB, BB (microhartree)',
                  np.array([ref['viab_loss'], *ref['ump2_loss']])*1e6)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
