"""Separate spin-conserving UCCSD transition and Lambda domain errors."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf.cc import uccsd_rdm

from electrolites import local_uee_pair as ee, local_ueom_pair_dyson as dy
from .local_uee_pair import CASES, _case, _max


DATA = Path(__file__).parent / 'data' / 'local_uee_pair_density.json'


def _canonical(cc, roots, bra=None):
    """Polarize the full tensor UCCSD one-body density independently."""
    unpack = cc.vector_to_amplitudes
    row = (cc.amplitudes_to_vector(cc.l1, cc.l2) if bra is None else
           bra.space.expand(bra.lam))
    lam, l2 = unpack(row)
    left, right = (roots.space.expand(v) for v in (roots.left, roots.right))
    c = -right @ row

    def combine(x, y, q):
        return tuple(a+q*b for a, b in zip(x, y))

    def scale(x, q):
        return tuple(q*a for a in x)

    def gamma(t1, t2, a, b):
        oo, ov, vo, vv = uccsd_rdm._gamma1_intermediates(cc, t1, t2, a, b)
        return np.stack([np.block([[oo[s], ov[s]], [vo[s], vv[s]]]) for s in (0, 1)])

    base = gamma(cc.t1, cc.t2, scale(lam, 0.), scale(l2, 0.))
    fwd, rev = [], []
    for x, r, r0 in zip(left, right, c):
        a, b = unpack(r)
        z = (np.einsum('ijab,jb->ia', l2[0], a[0])+np.einsum('ijab,jb->ia', l2[1], a[1]),
             np.einsum('ijab,jb->ia', l2[2], a[1])+np.einsum('ijab,ia->jb', l2[1], a[0]))
        plus, minus = (gamma(combine(cc.t1, a, k), combine(cc.t2, b, k), lam, l2)
                       for k in (1., -1.))
        z0 = gamma(cc.t1, cc.t2, combine(z, lam, r0), scale(l2, r0))
        fwd.append(.5*(plus-minus)+z0-base)
        rev.append(gamma(cc.t1, cc.t2, *unpack(x))-base)
    return np.stack(fwd, axis=1), np.stack(rev, axis=1)


def _transition(p, cc, roots, bra):
    x = p.absorption(roots, bra=bra)
    a, b = _canonical(cc, roots, bra)
    exact = _canonical(cc, roots)
    fwd, rev = x.dm_0k, x.dm_k0
    error = max(_max(a-fwd), _max(b-rev))
    trace = max(_max(np.trace(dm, axis1=-1, axis2=-2)) for dm in (a, b))
    dense = max(_max(u-v) for u, v in zip(exact, (fwd, rev)))
    if max(error, trace) > 1e-8 or (bra.full_residual < 1e-8 and dense > 1e-8):
        raise RuntimeError('inconsistent spin-conserving transition')
    return dict(dim=roots.space.size, bra_dim=bra.space.size,
                energy=roots.energies.round(11).tolist(), residual=_max(roots.full_residual),
                lambda_residual=_max(bra.full_residual), trace=trace, same_bra_error=error,
                dense_bra_error=dense, f=x.f.round(13).tolist(),
                mu_0k=x.mu_0k.round(11).tolist(), mu_k0=x.mu_k0.round(11).tolist())


def case(name):
    ref, control, info = _case(name)
    print(name, info['basis'], flush=True)
    cc = control if name == 'limit' else control.cc
    p = ee.Problem(ref, mode='projected')
    domains = dict(full=p.full_space())
    if name != 'limit':
        domains['local'] = p.local_space()
    bras = {k: dy.solve_lambda(ref, sp, mode='projected', tol=1e-10)
            for k, sp in domains.items()}
    out = {}
    for k, sp in domains.items():
        roots = p.solve(sp, 2, left=True, tol=1e-9, check_full=True, max_cycle=160, max_space=60)
        for key, bra in bras.items():
            row = _transition(p, cc, roots, bra)
            print(name, k, key, row['f'], row['same_bra_error'], flush=True)
            out[k+'_'+key] = row
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    data = {}
    for name in args.cases:
        data[name] = case(name)
        if args.out:
            args.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        else:
            archive = json.loads(DATA.read_text())[name]
            for key, row in data[name].items():
                for field in ('dim', 'bra_dim', 'energy', 'f'):
                    np.testing.assert_allclose(row[field], archive[key][field], atol=1e-8, rtol=0.)
