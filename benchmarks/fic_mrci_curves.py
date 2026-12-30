"""Spectroscopic constants of HF and N2 (Sivalingam et al. 2016, Tables VI, VII).

All-electron def2-TZVP on grids inferred from the figures, plus a 10 A
reference. The paper says "ninth order". Report both nine coefficients
and a ninth-degree fit, alongside the dependence on mass and endpoint.

    python -m benchmarks.fic_mrci_curves [run] [--check-outputs DIR]

With "run" recompute uncontracted MRCI for HF. The optional DIR contains
ORCA 7 FIC-MRCI runs, e.g. HF-ae-0.90/c.out and N2-ae-1.10/c.out.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name('data') / 'fic_mrci_curves.json'
BOHR, CM, EV, AMU = .529177210903, 219474.63, 27.211386, 1822.888486
MASS = {'exact': {'HF': 1.00782503*18.99840316/20.00622819, 'N2': 14.0030740/2},
        'integer': {'HF': 19/20, 'N2': 7.}}
FITS = (('nine coeff.', 8, 'integer', 0., 9.),
        ('ninth degree', 9, 'integer', 0., 9.),
        ('isotope masses', 8, 'exact', 0., 9.),
        ('local', 8, 'exact', .75, 1.35))


def constants(r, e, mu, degree, e_inf):
    """Re (Angstrom), D0 (eV), omega_e and omega_e x_e (1/cm) of a polynomial fit."""
    r, e = np.asarray(r), np.asarray(e)
    if (len(r) <= degree or e.shape != r.shape or r.ndim != 1 or
            not np.isfinite(e).all() or not np.isfinite(r).all() or
            not (np.diff(r) > 0).all() or not mu > 0):
        raise ValueError('need a finite increasing grid, enough energies and a positive mass')
    c = np.polynomial.Polynomial.fit(r, e, degree)
    x = c.deriv().roots()
    x = x[(abs(x.imag) < 1e-9) & (x.real > min(r)) & (x.real < max(r))].real
    x = x[c.deriv(2)(x) > 0]
    if not len(x):
        raise ValueError('no stable minimum inside the fit interval')
    # A long-range polynomial can oscillate. Track the stationary point
    # nearest the lowest grid energy, never a spurious outer well.
    x = x[np.argmin(abs(x - r[e.argmin()]))]
    k2, k3, k4 = (c.deriv(n)(x)*BOHR**n for n in (2, 3, 4))
    mu, x0 = mu*AMU, x/BOHR
    w = np.sqrt(k2/mu)
    wx = (5/4*(k3*x0/3/k2)**2 - k4*x0**2/12/k2)*1.5/(2*mu*x0**2)
    return x, (e_inf - c(x) - w/2 + wx/4)*EV, w*CM, wx*CM


def hf_references(distances):
    """Converged singlet CASSCF roots, propagated outwards from 0.9 A."""
    from pyscf import fci, gto, mcscf, scf
    pivot = int(np.argmin(abs(np.asarray(distances)-.9)))
    for group in (range(pivot, len(distances)), range(pivot, -1, -1)):
        mo = last = None
        for j in group:
            r = distances[j]
            mol = gto.M(atom=f'F 0 0 0; H 0 0 {r}', basis='def2-tzvp', verbose=0)
            mf = scf.RHF(mol)
            if mo is None:
                mf.kernel()
                if not mf.converged:
                    raise RuntimeError(f'HF at {r} A: starting SCF did not converge')
            else:
                # project_init_guess needs a complete target basis. A new
                # restricted SCF is unreliable at dissociation.
                mf.mo_energy, mf.mo_coeff = mf.eig(mf.get_hcore(), mf.get_ovlp())
            mc = mcscf.CASSCF(mf, 5, 8)
            mc.fcisolver = fci.direct_spin0.FCISolver(mol)
            # Compressed HF has a very soft inactive-active rotation.
            if r < .8:
                mc = mc.newton()
            mc.conv_tol, mc.max_cycle_macro = 1e-10, 300
            mc.kernel(None if mo is None else mcscf.project_init_guess(mc, mo, prev_mol=last))
            if not (mc.converged and np.all(mc.fcisolver.converged)):
                raise RuntimeError(f'HF at {r} A: singlet reference did not converge')
            mo, last = mc.mo_coeff, mol
            if j != pivot or group.step == 1:
                yield j, mc


def uncontracted(distances, backend='cpu'):
    """Uncontracted MRCI of HF, CAS(8,5), all electrons."""
    from electrolites import mrci
    out = np.full(len(distances), np.nan)
    for j, mc in hf_references(distances):
        z = mrci.kernel(mc, 5, 8, {0: 1}, conv_tol=1.e-7, max_cycle=240, backend=backend)
        if not z.converged:
            raise RuntimeError(f'HF at {distances[j]} A: MRCI residual {z.states[0].residual}')
        out[j] = z.e_tot[0]
        print(f'HF {distances[j]:g} {mc.e_tot:.12f} {out[j]:.12f} '
              f'{z.states[0].residual:.2e}', flush=True)
    return out


def check_outputs(folder, case):
    """Re-extract all-electron, converged FIC energies without interpolation."""
    mol = case['molecule']
    files = {}
    for f in Path(folder).glob(mol+'-ae-*/c.out'):
        d = float(f.parent.name.split('-')[-1])
        if d in files and d in case['r']:
            raise ValueError(f'ambiguous paths for {mol} {d} A')
        files[d] = f
    nel, norb, atoms = (8, 5, 'FH') if mol == 'HF' else (6, 6, 'NN')
    delta = []
    for d, e in zip(case['r'], case['e'], strict=True):
        if d not in files:
            raise FileNotFoundError(f'no output for {mol} {d} A')
        f = files[d]
        out = f.read_text(errors='replace')
        inp = ' '.join(re.findall(r'^\s*\|\s*\d+>\s*(.*)$', out, re.M)).lower()
        pair = re.search(r'xyz\s+0\s+1\s+' + atoms[0].lower() +
                         r'\s+0\s+0\s+0\s+' + atoms[1].lower() +
                         r'\s+0\s+0\s+([.\d]+)', inp)
        values = re.findall(r'FINAL SINGLE POINT ENERGY\s+([-+.\dEe]+)', out)
        if not (len(values) == 1 and 'Program Version 7.0.0' in out
                and 'ORCA TERMINATED NORMALLY' in out
                and re.search(r'CAS-SCF (?:ENERGY|GRADIENT)\s+HAS CONVERGED', out)
                and 'Calculation CONVERGED' in out
                and re.search(r'Correlation treatment\s+\.\.\. FIC-MRCI', out)
                and re.search(r'Frozen core treatment type\s+\.\.\. 0\b', out)
                and all(word in inp for word in ('def2-tzvp', 'd3tpre 0 d4tpre 0',
                                                 f'nel {nel} norb {norb} mult 1 nroots 1'))
                and pair and float(pair[1]) == d):
            raise ValueError(f'unexpected model, geometry or convergence in {f}')
        delta.append(abs(float(values[0])-e))
    if not max(delta) <= 5.1e-10:  # archive rounded to 9 decimal places
        raise ValueError(f'{mol} changed by {max(delta):.4g} Eh')
    return len(delta), max(delta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=['run'])
    parser.add_argument('--gpu', action='store_true', help='GPU MRCI solve for run')
    parser.add_argument('--check-outputs', type=Path)
    args = parser.parse_args()
    for case in json.loads(DATA.read_text()):
        r, e, name = np.array(case['r']), np.array(case['e']), case['molecule']
        if args.check_outputs and case['method'] == 'FIC-MRCI':
            count, error = check_outputs(args.check_outputs, case)
            print(f'{name}: {count} ORCA outputs, max energy difference {error:.3e} Eh')
        if args.action and case['method'] == 'UC-MRCI':
            new = uncontracted(r, 'gpu' if args.gpu else 'cpu')
            error = abs(new - e).max()
            print('largest change of the stored energies: %.1e Eh' % error)
            if not error < 1.e-7:
                raise ArithmeticError('the converged UC-MRCI curve changed')
            e = new
        print(name, case['method'])
        print('  %-14s Re %.4f  D0 %.2f  we %.1f  wexe %.1f' % ('published', *case['published']))
        for label, degree, mass, lo, hi in FITS:
            s = (r > lo) & (r < hi)
            c = np.polynomial.Polynomial.fit(r[s], e[s], degree)
            rms = np.sqrt(np.mean((c(r[s]) - e[s])**2))*1.e3
            re_, d0, w, wx = constants(r[s], e[s], MASS[mass][name], degree, e[-2])
            d10 = d0 + EV*(e[-1]-e[-2])
            print(f'  {label:14s} Re {re_:.4f}  D0(4A) {d0:.5f}  D0(10A) {d10:.5f}  '
                  f'we {w:.1f}  wexe {wx:.1f}  RMS {rms:.5f} mEh')
