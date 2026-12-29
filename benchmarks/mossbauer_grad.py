"""Displace aqueous triplet [FeO4]2- for the calibrated 57Fe derivative check.

    python -m benchmarks.mossbauer_grad
    python -m benchmarks.mossbauer_grad --compute --gpu --output /scratch/example.json

The analytic CPU and GPU responses start from an equivalent tightly
converged CPU SCF. Displacements recompute the entire SCF including the XC grid and cavity.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import dft

from benchmarks import mossbauer_water as water
from benchmarks.efg_hfc_grad import TightDIIS
from electrolites import mossbauer as mb

DATA = Path(__file__).with_name('data')/'mossbauer_grad.json'
DIRECTION = np.array([[.42, .21, -.17], [-.61, .12, .19], [.04, -.27, .11],
                      [.2, -.04, -.12], [-.05, -.02, -.01]])
SPIN = np.array([.1, .3, .8])
STEPS = (.002, .001, .0005)
KEYS = {'rho0': 'drho0', 'V': 'dV', 'isomer_shift_mm_s': 'd_isomer_shift_mm_s',
        'dEQ_mm_s': 'd_dEQ_mm_s', 'abs_dEQ_mm_s': 'd_abs_dEQ_mm_s', 'field_t': 'd_field_t'}


def _refine(e, c, h, s):
    """Clean up the generalized eigenvectors after diagonalizing the stiff Fe core.

    In the current metric M and Fock matrix F, the first-order correction to
    eigenvector j along i is (F_ij - e_j M_ij) / (e_j - e_i). In close blocks
    only correct the metric. Apply to the benchmark SCF, never globally.
    """
    gap = e[None, :]-e[:, None]
    separate = abs(gap) > 1.e-5*np.maximum(1., abs(e[:, None])+abs(e[None, :]))
    for _ in range(2):
        metric = c.T @ (s @ c)
        f = c.T @ (h @ c)
        correction = np.divide(f-metric*e, gap, out=.5*(np.eye(len(e))-metric),
                               where=separate)
        c = c+c @ correction
    return np.diag(c.T @ (h @ c)).copy(), c


def reference(h, dm):
    """Start every finite difference from the same inexpensive vacuum density."""
    inp = water.deck('fe6o4', 'cp', json.loads(water.base.DATA.read_text()))
    mol = water.base.molecule(inp, mb.romelt_basis())
    mol.set_geom_(mol.atom_coords()+h*DIRECTION, unit='Bohr')
    return tight_reference(mol, dm)


def tight_reference(mol, dm):
    """Use a tightly converged aqueous B3LYP5 SCF for finite differences."""
    mf = mb.configure_grid(mb.romelt_water(dft.UKS(mol, xc='B3LYP5')))
    mf.chkfile = None
    mf.small_rho_cutoff = 0.
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-11, 2.e-10, 60
    mf.direct_scf_tol = 1.e-15
    mf.DIIS, mf.diis_space = TightDIIS, 16
    original = mf._eigh

    def eig(h, s, overwrite=False, x=None):
        return _refine(*original(h, s, overwrite=False, x=x), h, s)

    mf._eigh = eig
    mf.kernel(dm0=dm)
    del mf._eigh, mf.DIIS
    if not mf.converged:
        raise RuntimeError('unconverged aqueous B3LYP5 SCF')
    return mf


def _observables(site):
    return {key: np.asarray(site[key]).tolist() for key in (*KEYS, 'principal')}


def displaced(mf, h):
    site, = mb.analyze(mf, geometry='TPSS', calibration=mb.romelt(), spin=SPIN)
    return dict(_observables(site), energy_Eh=mf.e_tot, h=h)


def analytic(mf, gpu=False):
    row, = mb.gradients(mf.to_gpu() if gpu else mf, geometry='TPSS',
                        calibration=mb.romelt(), spin=SPIN)
    full = {k: row[k].tolist() for k in (*KEYS.values(), 'dA')}
    return dict(site=_observables(row), backend=row['backend'], solvent=row['solvent'],
                residual=row['response_residual'], **full)


def slopes(data, backend):
    row = data[backend]
    return {k: np.einsum('ax...,ax->...', row[d], data['direction']) for k, d in KEYS.items()}


def difference(data, key, h):
    plus, minus = [np.asarray(data['displaced'][str(x)][key]) for x in (h, -h)]
    return (plus-minus)/(2*h)


def extrapolate(data, key, h=STEPS[-1]):
    return (4*difference(data, key, h)-difference(data, key, 2*h))/3


def spectral_slopes(data, backend, powder=False, order=24):
    """Compare all bins to spectra built independently from displaced static observables."""
    grid = np.linspace(-4., 2., 601)
    beam = dict(direction=[0., 0., 1.], polarization=np.array([1., 1j, 0.])/np.sqrt(2.),
                temperature=.001)
    if powder:
        beam.update(applied_field_t=[1., 1.5, -.9], order=order)
    widths = dict(gaussian_fwhm_mm_s=.07)

    def profile(h):
        row = data['displaced'][str(h)]
        sticks = (mb.powder if powder else mb.lines)(row, **beam)
        return mb.spectrum(sticks, grid, **widths)

    row = data[backend]
    site = dict(row['site'], **{k: row[k] for k in ('dV', 'd_field_t', 'd_isomer_shift_mm_s')})
    a = mb.spectrum_gradient(site, grid, **beam, **widths)
    slope = np.einsum('ixk,ix->k', a['derivative'], data['direction'])
    fd = [(profile(step)-profile(-step))/(2*step) for step in STEPS]
    rich = [(4*right-left)/3 for left, right in zip(fd, fd[1:])]
    return slope, np.array([max(abs(q-slope)) for q in fd+rich])


def report(data, scan=False):
    for side in ('cpu', 'gpu'):
        if side not in data:
            continue
        print(side, data[side]['solvent'], 'CPKS residual', data[side]['residual'])
        for k, g in slopes(data, side).items():
            values = [difference(data, k, h) for h in STEPS]
            values.extend(extrapolate(data, k, h) for h in STEPS[1:])
            print(k, 'max difference for 3 steps, then 2 extrapolations',
                  np.array([np.max(abs(x-g)) for x in values]))
        for powder in (False, True):
            slope, errors = spectral_slopes(data, side, powder)
            print('powder' if powder else 'oriented', 'maximum slope', max(abs(slope)),
                  'errors', errors)

        if scan:
            previous = None
            for order in (4, 6, 10, 16, 24, 32):
                slope, errors = spectral_slopes(data, side, powder=True, order=order)
                change = None if previous is None else max(abs(previous-slope))
                print('order', order, 'maximum change', change, 'vs extrapolation', errors[-1])
                previous = slope


def compute(gpu):
    inp = water.deck('fe6o4', 'cp', json.loads(water.base.DATA.read_text()))
    _, dm = water.guess('fe6o4', inp)
    center = reference(0., dm)
    data = dict(direction=DIRECTION.tolist(), spin=SPIN.tolist(), displaced={})
    data['cpu'] = analytic(center)
    if gpu:
        data['gpu'] = analytic(center, gpu=True)
    for h in STEPS:
        for shift in (h, -h):
            data['displaced'][str(shift)] = displaced(reference(shift, dm), shift)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compute', action='store_true', help='rerun analytic and displacement SCFs')
    p.add_argument('--gpu', action='store_true', help='also run the analytic response on device')
    p.add_argument('--output', type=Path)
    p.add_argument('--scan', action='store_true', help='check angular convergence on the full grid')
    args = p.parse_args()
    data = compute(args.gpu) if args.compute else json.loads(DATA.read_text())
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    report(data, args.scan)


if __name__ == '__main__':
    main()
