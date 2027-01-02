"""Check fitted DKH hyperfine response with complex fields and displaced SCFs."""
import argparse
import json

from benchmarks import dkh_hfc_field as field, dkh_hfc_grad as grad


CASES = ('hf1', 'hf2', 'pbe0', 'cam', 'fixed', 'cpcm', 'cpcm-cam', 'one-electron')


def fields(xc, only):
    return field.check('dkh2', xc, 1 if xc == 'hf' else 2, basis='sto-3g',
                       fit=True, only_dfj=only)


def displacements(label, only):
    return grad.check(steps=(1,), fit=True, only_dfj=only, **grad.CASES[label])


def cutoff(label):
    """Suppress just the metric subspace rotation in a diagnostic calculation."""
    from unittest.mock import patch

    import numpy as np
    from electrolites import _dkh_hfc_ri as ri, dkh_hfc, efg_hfc

    options = dict(fit=True, **grad.CASES[label])
    mf = grad.solve(**options)
    sites = [0, 2]
    params = dict(atoms=sites, directions=grad.sc.ref.DIRECTION)
    factors = ri._factors
    result = dict(case=label)

    def frozen(m, b, rank, xp):
        if rank is None or rank == len(m):
            return factors(m, b, rank, xp)
        w, u = np.linalg.eigh(m)
        result.update(size=len(w), rank=rank, low=float(w[-rank-1]), high=float(w[-rank]))
        v = u[:, -rank:]
        x = (v.T @ b)/w[-rank:, None]

        def tangent(db, left):
            return v.T @ db - .5*(v.T @ (left+left.T) @ v) @ x
        return x, tangent

    def slope():
        return dkh_hfc.gradients(mf, **params, conv_tol=1.e-12)['dA_spin'][:, 0]

    spin = np.array([row['dA'][0] for row in efg_hfc.hfc_grad(mf, **params, tol=1.e-12)])
    full = slope()
    with patch.object(ri, '_factors', frozen):
        fixed = slope()
    loc = np.unravel_index(abs(full-spin).argmax(), full.shape)
    result.update(site=sites[loc[0]], component='xyz'[loc[1]]+'xyz'[loc[2]],
                  full=float(full[loc]), fixed=float(fixed[loc]), spin=float(spin[loc]),
                  spin_max=float(abs(full-spin).max()),
                  fixed_max=float(abs(fixed-spin).max()))
    values = {}
    for h in (.002, .001, .0005):
        for t in (-2*h, -h, h, 2*h):
            if t not in values:
                displaced = grad.solve(t, **options)
                values[t] = np.array([row['A'] for row in efg_hfc.hfc(displaced, sites)])
        deriv = (8*(values[h]-values[-h])-values[2*h]+values[-2*h])/(12*h)
        result[str(h)] = dict(value=float(deriv[loc]), full_max=float(abs(deriv-full).max()),
                              spin_max=float(abs(deriv-spin).max()))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=(*CASES, 'fields', 'cutoff'))
    args = parser.parse_args()
    if args.case == 'cutoff':
        for label in ('cam', 'cpcm-cam'):
            print(json.dumps(cutoff(label)), flush=True)
        return
    for only in (False, True):
        if args.case in (None, 'fields'):
            for xc in ('hf', 'pbe0', 'camb3lyp'):
                print(json.dumps(dict(only_dfj=only, **fields(xc, only))), flush=True)
        if args.case != 'fields':
            for label in ([args.case] if args.case else CASES):
                print(json.dumps(dict(case=label, only_dfj=only,
                                      **displacements(label, only))), flush=True)


if __name__ == '__main__':
    main()
