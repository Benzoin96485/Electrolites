"""Probe the LiH adiabatic PBE0 pole studied in arXiv:2211.09885, Fig. 3.

python -m benchmarks.td_esa_pole --level 3
"""
import argparse
import json

from pyscf import dft, gto
from scipy.optimize import brentq

from electrolites import ops, soc_td
from electrolites._population import host


def solve(distance, level, gpu):
    mol = gto.M(atom=f'Li 0 0 0; H 0 0 {distance:.12f}', unit='Angstrom',
                basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='pbe0')
    if gpu:
        mf = mf.to_gpu()
    mf.grids.level = level
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    return soc_td._solve_channels(mf, 4, False, 'dense', 1e-9, 80, None,
                                   singlet_only=True)[0][0]


def detuning(td):
    w = host(td.e)
    return float(w[3]-2*w[0])


def scan(level, gpu, pole_tol=1e-5):
    resonance = brentq(lambda d: detuning(solve(d, level, gpu)), 2.45, 2.75, xtol=1e-7)
    for offset in (-.05, -.01, -.001, 0., .001, .01, .05):
        td = solve(resonance+offset, level, gpu)
        raw = ops.transient(td, 1, method='unrelaxed')
        row = dict(level=level, backend=raw['backend'], distance=resonance+offset,
                   detuning=detuning(td), raw_dipole=float(abs(raw['dipole'][-1, 2])),
                   pole_tol=pole_tol)
        try:
            qr = ops.transient(td, 1, method='quadratic', pole_tol=pole_tol)
        except ValueError as exc:
            if ('quadratic response pole near 1->4' not in str(exc)
                    or abs(row['detuning']) > pole_tol):
                raise
            row['rejected'] = True
        else:
            if abs(row['detuning']) <= pole_tol:
                raise RuntimeError('resonant pair was accepted')
            row.update(rejected=False, dipole=float(abs(qr['dipole'][-1, 2])),
                       residual=float(qr['response_residual'][-1]))
        yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--level', type=int, default=3)
    args = parser.parse_args()
    if args.gpu:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk')
    for record in scan(args.level, args.gpu):
        print(json.dumps(record, allow_nan=False), flush=True)
