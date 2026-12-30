"""Synchronized CPU and GPU gradient timings, excluding reference SCF.

Use OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m benchmarks.stda_grad [CASE ...] [--repeat 2]
python -m benchmarks.stda_grad --directional   # CPU reoptimized SCF checks
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import dft, gto, scf

from benchmarks.stda_solvent import MOLECULES
from electrolites import stda, stda_grad

PYRIDINE = """N  .00  1.39  .01
C  1.18   .71 -.01
C  1.20  -.69  .03
C   .02 -1.40 -.03
C -1.21  -.71  .04
C -1.16   .70 -.02
H  2.09  1.29  .02
H  2.13 -1.24 -.04
H   .05 -2.47  .07
H -2.12 -1.21 -.01
H -2.11  1.27  .04"""
CASES = {
    'h2s': (MOLECULES['h2s'][2], 0, 12., 1.e-4),
    'ph2': (MOLECULES['ph2'][2], 1, 13., 1.e-3),
    'pyridine': (PYRIDINE, 0, 10., 1.e-4),
    'pyridine-full': (PYRIDINE, 0, np.inf, 1.e-4),
}


def reference(atom, spin):
    mol = gto.M(atom=atom, basis='def2-svp', spin=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc='pbe0')
    mf.grids.level = 1
    mf.small_rho_cutoff = 0.
    return mf.run(conv_tol=1.e-12, conv_tol_grad=5.e-8)


def benchmark(mf, ethresh, pthresh, repeat):
    import cupy as cp
    opts = dict(ethresh=ethresh, pthresh=pthresh, tda=False, grid_block=2048)
    if np.isfinite(ethresh):
        opts.update(mo_window=2.4*ethresh)
    rows, timings = [], {}
    for backend, ref in (('cpu', mf), ('gpu', mf.to_gpu())):
        elapsed = []
        for _ in range(repeat+1):
            cp.cuda.get_current_stream().synchronize()
            start = perf_counter()
            out = stda_grad.analyze(ref, **opts)
            cp.cuda.get_current_stream().synchronize()
            elapsed.append(perf_counter()-start)
        rows.append(out)
        timings[backend] = dict(first_s=elapsed[0], timed_s=elapsed[1:],
                               median_s=float(np.median(elapsed[1:])))
    cpu, gpu = rows
    for key in ('configurations', 'primary'):
        np.testing.assert_array_equal(gpu[key], cpu[key])
    diff = float(abs(gpu['gradient']-cpu['gradient']).max())
    if diff > 2.e-7:
        raise RuntimeError(f'gradient error {diff:.4g} Eh/bohr')
    return dict(nao=mf.mol.nao, primary=int(cpu['primary'].sum()), selected=len(cpu['primary']),
                weak=cpu['nweak'], max_gradient_error=diff, max_density_error=float(abs(
                    gpu['density'].get()-cpu['density']).max()), timings=timings)


def directional(spin, xc):
    """Fresh orbital solutions at the center and two displaced geometries."""
    mol = gto.M(atom='O .02 .01 .1; H -.03 .86 -.52; H .04 -.71 -.64', charge=spin,
                spin=spin, basis='6-31g', verbose=0)
    vec = np.random.default_rng(7).normal(size=(3, 3))
    vec /= np.linalg.norm(vec)
    h = .0004

    def solve(dx):
        m = mol.set_geom_(mol.atom_coords()+vec*dx, unit='Bohr', inplace=False)
        if xc:
            mf = (dft.UKS if spin else dft.RKS)(m, xc=xc)
            mf.grids.level = 1
            mf.small_rho_cutoff = 0.
        else:
            mf = (scf.UHF if spin else scf.RHF)(m)
        return mf.run(conv_tol=1.e-13, conv_tol_grad=2.e-9, max_cycle=100)

    center, left, right = map(solve, (0., -h, h))
    choices = [(np.inf, 1.e-4, True, None, True), (14., 1.e-4, True, 32., True),
               (11., 1.e-3, True, 50., True), (16., 3.e-5, False, 32., True)]
    if not spin:
        choices.append((14., 3.e-4, True, 35., False))
    errors = []
    for tda in (True, False):
        for et, pt, shift, win, singlet in choices:
            opts = dict(tda=tda, singlet=singlet, ethresh=et, pthresh=pt,
                        pt_shift=shift, mo_window=win, block_size=4)
            out = stda_grad.analyze(center, **opts)
            energies = []
            for mf in (left, right):
                row = stda.analyze(mf, nroots=1, multipoles=False, **opts)
                for key in ('configurations', 'primary'):
                    np.testing.assert_array_equal(row[key], out[key])
                energies.append(row['energy'][0])
            de = (energies[1]-energies[0])/(2*h)
            dg = (right.e_tot-left.e_tot)/(2*h)
            errors.append([np.sum(vec*out['excitation_gradient'])-de, np.sum(vec*out['gradient'])-de-dg])
    return dict(count=len(errors), max_errors=abs(np.array(errors)).max(axis=0).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*', help=', '.join(CASES))
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--directional', action='store_true')
    args = parser.parse_args()
    if args.repeat < 1 or set(args.names)-CASES.keys():
        parser.error('use a positive repeat count and known cases')
    if args.directional:
        for xc in (None, 'pbe0', 'pbe', 'cam-b3lyp'):
            for spin in (0, 1):
                print(xc or 'HF', spin, json.dumps(directional(spin, xc)), flush=True)
        return
    import cupy as cp
    print(cp.cuda.runtime.getDeviceProperties(0)['name'], flush=True)
    scf = {}
    for name in args.names or CASES:
        atom, spin, ethresh, pthresh = CASES[name]
        if atom not in scf:
            scf[atom] = reference(atom, spin)
        row = benchmark(scf[atom], ethresh, pthresh, args.repeat)
        print(name, json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
