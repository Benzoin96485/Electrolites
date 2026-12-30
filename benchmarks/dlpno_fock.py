"""Check DLPNO gradients at a degenerate virtual Fock matrix.

Run this file directly to use a different checkout on PYTHONPATH. Both
drivers also expose the local virtual spectra on the old tree.

python benchmarks/dlpno_fock.py --molecule bh3 ch3 --rotate --gpu
python benchmarks/dlpno_fock.py --level mp2 --complete --slope --delta 0 1e-7 .05
"""
import argparse
import json

import numpy as np
from pyscf import gto, scf

from electrolites.dlpno.local import LocalDLPNO
from electrolites.dlpno.reference_cpu import CPUUDLPNO

SYSTEMS = {
    'bh3': ('B', 1.19, 0., 0, 0),
    'ch3': ('C', 1.079, 0., 1, 0),
    'nh3p': ('N', 1.02, 0., 1, 1),
    'nh3': ('N', .94, -.38, 0, 0),
}
TURN = np.linalg.qr(np.array([[.3, 1., .2], [-.7, .4, .9], [.5, -.2, .8]]))[0]
DIRECTION = np.array([.6, .5, .3])
OPTIONS = dict(auxbasis='cc-pvdz-ri', E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-11,
               MIN_TNOS=1, verbose=0)
COMPLETE = dict(T_CUT_PNO=0., T_CUT_PNO_MP2=0., T_CUT_PAIRS=0., T_CUT_ITER=0.)


def geometry(name, delta=0.):
    """C3 axis along z. Break the symmetry by displacing a single H in bohr."""
    _, r, z, _, _ = SYSTEMS[name]
    a = np.arange(3)*(2*np.pi/3)
    x = np.zeros((4, 3))
    x[1:] = np.array([r*np.sin(a), r*np.cos(a), np.full(3, z)]).T/.529177210903
    x[1] += delta*DIRECTION
    return x


def solve(name, x, level='mp2', basis='6-31g', complete=False):
    symbol, _, _, spin, charge = SYSTEMS[name]
    mol = gto.M(atom=list(zip(symbol+'HHH', x)), unit='bohr', basis=basis, spin=spin,
                charge=charge, verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol)
    mf.set(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=100).kernel()
    if not mf.converged:
        raise RuntimeError('unconverged SCF')
    options = dict(OPTIONS, triples=level if level in ('t0', 't1') else None)
    if complete:
        options.update(COMPLETE)
    if spin:
        driver = CPUUDLPNO(mf, reference='qro', ensure_minimum=True, **options)
    else:
        driver = LocalDLPNO(mf, pao_screen='component', lmo_cut=0., pao_cut=0., **options)
    if level == 'mp2':
        driver.stop_after = 'mp2'
    driver.kernel()
    return driver


def gradient(driver, level='mp2', device=False):
    opts = dict(level='mp2') if level == 'mp2' else {}
    if device:
        opts.update(backend='cupy')
        if driver.mol.spin:
            opts.update(integral_backend='local')
    return driver.nuc_grad_method(**opts).kernel()


def spread(g):
    """Compare forces mapped by the actual threefold point-group action."""
    c, s = np.cos(2*np.pi/3), np.sin(2*np.pi/3)
    r = np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]])
    return float(np.max(abs(np.roll(g[1:], -1, axis=0)-g[1:] @ r.T)))


def local_gaps(driver):
    """Smallest same-spin Fock gaps within a single PNO or TNO block."""
    if driver.mol.spin:
        npair = len(driver.pl)
        pairs = [*driver.ea[:npair], *driver.eb[:npair]]
        triples = [*driver.ea[npair:], *driver.eb[npair:]]
    else:
        pairs, triples = driver.e_pno, getattr(driver, 'e_tno', ())

    def smallest(blocks):
        return min((float(np.min(np.diff(np.sort(x)))) for x in blocks
                    if x is not None and len(x) > 1), default=None)

    return dict(min_pno_gap=smallest(pairs), min_tno_gap=smallest(triples))


def evaluate(name, level='mp2', basis='6-31g', delta=0., complete=False,
             slope=False, rotate=False, gpu=False):
    """Compare an asymmetric displacement to a derivative at the center."""
    x = geometry(name, delta)

    def calculate(y):
        return solve(name, y, level, basis, complete)

    base = calculate(x)
    g = gradient(base, level)
    energy = np.atleast_2d(base.mf.mo_energy)
    occ = np.atleast_2d(base.mf.mo_occ)
    gap = min(np.min(np.diff(e[o == 0])) for e, o in zip(energy, occ))
    row = dict(system=name, level=level, basis=basis, delta=delta, complete=complete,
               total=float(base.e['tot']), min_scf_virtual_gap=float(gap),
               translation=float(np.max(abs(g.sum(axis=0)))), analytic=float(g[1] @ DIRECTION),
               gradient=g.tolist(), **local_gaps(base))
    if delta == 0:
        row['spread'] = spread(g)
    if gpu:
        other = gradient(base, level, device=True)
        row['device_max'] = float(np.max(abs(g-other)))
        if delta == 0:
            row['device_spread'] = spread(other)
    if rotate:
        other = calculate(x @ TURN.T)
        row['rotation'] = float(np.max(abs(gradient(other, level)-g @ TURN.T)))
        row['rotation_energy'] = float(other.e['tot']-base.e['tot'])
    if slope:
        # Four independently converged total energies. The displacement
        # vector intentionally has a symmetry-breaking component.
        def value(h):
            y = x.copy()
            y[1] += h*DIRECTION
            return float(calculate(y).e['tot'])
        a, b = [(value(h)-value(-h))/(2*h) for h in (2e-3, 1e-3)]
        row.update(fd_2e3=a, fd_1e3=b, fd_extrapolated=(4*b-a)/3,
                   error=row['analytic']-(4*b-a)/3)
    return row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument('--molecule', choices=SYSTEMS, nargs='+', default=['bh3', 'ch3'])
    parser.add_argument('--level', choices=('mp2', 'ccsd', 't0', 't1'), nargs='+', default=['mp2'])
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--delta', type=float, nargs='+', default=[0.])
    parser.add_argument('--complete', action='store_true',
                        help='zero the pair, iterative and PNO occupation thresholds. '
                             'Other controls including TNO cuts stay in force.')
    for flag in ('slope', 'rotate', 'gpu'):
        parser.add_argument('--'+flag, action='store_true')
    args = parser.parse_args()
    for name in args.molecule:
        for level in args.level:
            for delta in args.delta:
                print(json.dumps(evaluate(name, level, args.basis, delta, args.complete, args.slope,
                                          args.rotate, args.gpu), allow_nan=False), flush=True)
