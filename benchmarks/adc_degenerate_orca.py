"""Diagnostic of the fitted NH3 EE pair against ORCA 7 and adcc.

    python -m benchmarks.adc_degenerate_orca --run NEW_DIR --orca /absolute/path/to/orca
    python -m benchmarks.adc_degenerate_orca --read DIR
    python -m benchmarks.adc_degenerate_orca --archive [--orca-only]
    python -m benchmarks.adc_degenerate_orca --audit-adcc

Compare two four-point stencils. The optional asymmetric control
targets a reproducible ORCA shift. It is never used in ADC production.
The adcc root-count audit is CPU-only and requires no ORCA installation.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from pyscf.data.nist import BOHR

from electrolites import adc_degenerate
from .adc_degenerate import Model, molecule, probe
from .adc_df import ao_fit, fitted_reference
from .radc_cvs import external_states


ARCHIVE = Path(__file__).with_name('data')/'adc_degenerate_orca7.json'
POINTS = (0, 1, -1, 2, -2, 4, -4)
STEP = 5.e-4


def _orca(path, mol, exe, saved):
    from .adc_ri_orca import _validate, extract, molecule as deck

    atoms = '; '.join(mol.atom_symbol(i)+' '+' '.join(f'{v:.14f}' for v in xyz*BOHR)
                      for i, xyz in enumerate(mol.atom_coords()))
    text = deck('cc-pVDZ', atoms, 0, 6)
    if saved is not None:
        _validate(saved, text)
        return saved
    if exe:
        path.mkdir(parents=True)
        (path/'calc.inp').write_text(text)
        with (path/'calc.out').open('w') as fp:
            run = subprocess.run([str(exe.resolve()), 'calc.inp'], cwd=path,
                                 stdout=fp, stderr=subprocess.STDOUT)
        (path/'status').write_text(str(run.returncode))
    return extract(path, text)


def data(path=None, exe=None, save=None):
    from .adc_ri_orca import EV

    mol = molecule('NH3', 'cc-pvdz')
    direction = probe(mol)[0]
    saved, rows, records = None, [], {}
    if path is None:
        document = json.loads(ARCHIVE.read_text())
        saved = document['cases']
        if document['version'] != '7.0.0' or set(saved) != {f'point{k:+d}' for k in POINTS}:
            raise ValueError('incorrect ORCA source or point list')
    for k in POINTS:
        key = f'point{k:+d}'
        geom = mol.set_geom_(mol.atom_coords()+k*STEP*direction, unit='Bohr', inplace=False)
        row = _orca(path/key if path else None, geom, exe, saved[key] if saved else None)
        if row['exit'] or not row['normal'] or not row['converged'] or row['threshold'] != 1.e-8:
            raise RuntimeError(f'incomplete or loose ORCA calculation in {key}')
        records[key] = row
        rows.append((k, geom, np.r_[row['total'], np.sort(row['ev'])/EV]))
    if save:
        with save.open('x') as fp:
            json.dump(dict(version='7.0.0', cases=records), fp, indent=2, allow_nan=False)
            fp.write('\n')
    return rows, direction


def _ordered(mf, eri, standard):
    """Predict just the displaced roots, with no assignment at an exact tie."""
    from .adc_ri_control import parts, roots

    a = Model('NH3', 'ee').solve(fitted_reference(mf, eri), nroots=3)
    es = a._adc_es
    np.testing.assert_allclose(es.E, standard[:3], atol=2.e-9, rtol=0.)
    eris = a.transform_integrals()
    singles = es.get_imds(eris=eris)
    cis, occ, vir, q = parts(mf, eris)
    full = occ+vir+q
    np.testing.assert_allclose(singles, cis+.5*(full+full.T), atol=1.e-10, rtol=0.)
    return roots(es, eris, singles+.5*(q-q.T))[0]


def _difference(energies, h):
    """Root 1 and root 2 in zero-based indexing. Use the reversed negative pair."""
    rows = energies[:, 2:4].copy()
    rows[[1, 3]] = rows[[1, 3], ::-1]
    x = np.stack([rows+energies[:, :1], rows], axis=1)
    return (8*(x[0]-x[1])-(x[2]-x[3]))/(12*h)


def audit_adcc():
    """Count below the sixth singlet at C3v without using any Ritz vectors."""
    import adcc
    from electrolites.radc_count import below

    model = Model('NH3', 'ee')
    mol = molecule('NH3', 'cc-pvdz')
    mf = model.reference(mol)[0]
    eri = ao_fit(mol)
    parent = model.solve(fitted_reference(mf, eri), nroots=3)
    thresholds = [.36, .362, .572, .573, .577, .578]
    counts = below(parent, thresholds)['count']
    np.testing.assert_array_equal(counts, [1, 3, 5, 6, 6, 8])
    lo, hi = thresholds[2:4]
    for _ in range(24):
        mid = .5*(lo+hi)
        count = below(parent, mid, tolerance=1.e-13)['count'][0]
        if count == 5:
            lo = mid
        elif count == 6:
            hi = mid
        else:
            raise ArithmeticError('inconsistent Schur count')
    print(json.dumps(dict(thresholds=thresholds, counts=counts.tolist(), sixth=[lo, hi])),
          flush=True)

    def emit(states, n, guesses=None):
        if not states.converged or len(states.excitation_energy) != n:
            raise RuntimeError('incomplete adcc result')
        e = np.sort(states.excitation_energy)
        print(json.dumps(dict(n=n, guesses=guesses, roots=e.tolist(), sixth_shift=e[5]-.5*(lo+hi),
                              below_573=int(np.sum(e < .573)))), flush=True)

    states = external_states(mf, core=0, nroots=6, eri=eri)
    emit(states, 6)
    for n, guesses in ((8, None), (10, None), (12, None), (6, 24)):
        result = adcc.adc2(states.matrix, n_singlets=n, n_guesses=guesses, conv_tol=1.e-9,
                           output=None)
        emit(result, n, guesses)


def check(cases, direction, ordered=True):
    from electrolites.radc_count import below

    model = Model('NH3', 'ee', True)
    rows = []
    for k, geom, orca in cases:
        mf = model.reference(geom)[0]
        eri = ao_fit(geom)
        state = external_states(mf, core=0, nroots=6, eri=eri)
        e = np.sort(state.excitation_energy)
        energy = mf.e_tot+state.ground_state.energy_correction(2)
        standard = np.r_[energy, e]
        control = dict(k=k, adcc=standard.tolist(), orca=orca.tolist())
        rows.append([standard[:4], orca[:4]])
        if not k:
            a = model.solve(mf, gpu=True, nroots=6)
            cuts = .5*(e[[0, 2]]+e[[1, 3]])
            counts = below(a, cuts)['count']
            np.testing.assert_array_equal(counts, [1, 3])
            r = adc_degenerate.kernel(a, (1, 2))
            np.testing.assert_allclose(r.omega, e[1:3], atol=2.e-9, rtol=0.)
            np.testing.assert_allclose(r.reference_energy, energy, atol=2.e-9, rtol=0.)
            analytic = np.stack([r.slopes(direction), r.slopes(direction, relative=True)])
            control.update(counts=counts.tolist(), cuts=cuts.tolist(), analytic=analytic.tolist())
        elif ordered:
            asymmetric = np.r_[energy, _ordered(mf, eri, e)]
            control.update(ordered=asymmetric.tolist())
            rows[-1].append(asymmetric)
        for spectrum in (e, orca[1:]):
            np.testing.assert_array_equal([np.sum(spectrum < x) for x in cuts], counts)
        print(json.dumps(control, allow_nan=False), flush=True)
    for ell in (0, 1):
        h = (ell+1)*STEP
        data = np.stack(rows[1+2*ell:5+2*ell])
        slopes = [_difference(x, h) for x in data.transpose(1, 0, 2)]
        if abs(slopes[0]-analytic).max() > 5.e-7:
            raise AssertionError('adcc slopes differ from the analytic response')
        result = dict(h=h, adcc=slopes[0].tolist(), orca=slopes[1].tolist(),
                      shift=(slopes[1]-analytic).tolist())
        if ordered:
            result.update(residual=(slopes[1]-slopes[2]).tolist())
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--run', type=Path)
    action.add_argument('--read', type=Path)
    action.add_argument('--archive', action='store_true')
    action.add_argument('--audit-adcc', action='store_true')
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--orca-only', action='store_true')
    parser.add_argument('--skip-ordered', action='store_true')
    args = parser.parse_args()
    if bool(args.run) != bool(args.orca):
        parser.error('use --orca with --run')
    if args.save and not (args.run or args.read):
        parser.error('use --save with --run or --read')
    if args.orca_only and args.audit_adcc:
        parser.error('choose either the adcc or ORCA audit')
    if args.audit_adcc:
        audit_adcc()
    else:
        cases, direction = data(args.run or args.read, args.orca, args.save)
        if args.orca_only:
            spectra = np.stack([e for k, geom, e in cases])
            for i in (1, 2):
                h = i*STEP
                slopes = _difference(spectra[2*i-1:2*i+3], h)
                print(json.dumps(dict(h=h, orca=slopes.tolist()), allow_nan=False))
        else:
            check(cases, direction, not args.skip_ordered)
