"""Scalar-ECP ORCA 7 atomic response at static, real and imaginary frequencies."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import atomic_dynamic, multipole_ecp
from benchmarks._orca_property import read_array
from benchmarks.velocity_response import run_orca
from electrolites import atomic_response, multipole

DATA = atomic_dynamic.DATA.with_name('atomic_response_ecp_orca7.json')
FREQUENCIES = {'stat': 0., 'real': .08, 'imag': .08j}


def inputs():
    template = next(atomic_dynamic.inputs())[1].split('* xyz')[0]
    template = template.replace('VeryTightSCF', 'ExtremeSCF NoSOSCF')
    template = template.replace('1e-9', '1e-11').replace('1e-10', '1e-11')
    for name, (charge, spin, atoms) in multipole_ecp.SYSTEMS.items():
        xyz = atoms.replace('; ', '\n')
        header = template.replace('! RHF', '! UHF') if spin else template
        for tag in FREQUENCIES:
            axis = {'stat': '', 'real': 'Freq_r 0.08 ', 'imag': 'Freq_i 0.08 '}[tag]
            deck = header.replace('Freq_r 0.08 ', axis)
            yield f'{name}-{tag}', deck + f'* xyz {charge} {spin+1}\n{xyz}\n*\n'


def scan():
    """Static response on denser and unpruned ORCA grids."""
    for key, deck in inputs():
        for g in {'rbh-stat': ('6.5', '14', '32', '64'), 'hi-stat': ('14',),
                  'teh2p-stat': ('14',)}.get(key, ()):
            yield f'{key}-{g}', deck.replace('6.5 Z_Tol', f'{g} GridPruning 0 Z_Tol')


def collect(root, cases):
    data = {}
    for key, deck in cases:
        path = root/key
        out = (path/'s.out').read_text()
        name, tag = key.split('-')[:2]
        _, _, atoms = multipole_ecp.SYSTEMS[name]
        labels = [s.split()[0] for s in atoms.split(';')]
        n = len(labels)
        freq = re.findall(r'\b(real|imag) frequency\s*:\s*(\S+)', out)
        converged = (re.search(r'\s3/\s*3 done\)', out) if tag == 'stat' else
                     'All 3 RPA Linear Equations CONVERGED Below 1.000e-11' in out)
        if (not converged or (path/'s.inp').read_text() != deck or not all(
                s in out for s in ('Program Version 7.0.0', 'SCF CONVERGED AFTER',
                                   'replacing 28 core electrons', 'ORCA TERMINATED NORMALLY'))
                or freq != ([] if tag == 'stat' else [(tag, '0.080')])):
            raise ValueError(f'check input, ECP, frequency or convergence at {key}')
        prop = (path/'s.property.txt').read_text()
        hirsh = prop.split('$SCF_Hirshfeld_Population_Analysis')[1].split('$End')[0]
        iso = read_array(prop, 'atomicPolarIso', n, 1)
        panel = out.split('ATOMIC POLARIZABILITIES')[1].split('Sum polar.')[0]
        rows = re.findall(r'^\s*(\d+)-(\w+)\s*:\s*(.+?)\s*iso=', panel, re.M)
        if [(int(i), s) for i, s, _ in rows] != list(enumerate(labels)):
            raise ValueError(f'check {key} atom order')
        parts = np.array([row.split() for _, _, row in rows], float)
        if parts.shape != (n, 6):
            raise ValueError(f'check {key} polarizability columns')
        np.testing.assert_allclose(parts[:, :3].mean(axis=1), iso, atol=6.e-10, rtol=0)
        data[key] = dict(
            input=deck, points=int(re.search(r'Total number of grid points\s+\.\.\.\s+(\d+)', out)[1]),
            energy=float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', out)[1]),
            charges=read_array(hirsh, 'AtomicCharges', n, 1).tolist(),
            dipole=read_array(prop, 'atomicDipole', n, 3).tolist(),
            quadrupole=read_array(prop, 'atomicQuad', n, 6).tolist(),
            polarizability=parts.tolist(),
            molecular_dipole=read_array(prop, 'dipoleTotal', 3, 1).tolist(),
            molecular_quadrupole=read_array(prop, 'quadTotal', 6, 1).tolist(),
            analytic=read_array(prop, 'rawCartesian', 3, 3).tolist())
    return data


def _max(x):
    return float(np.max(np.abs(x)))


def _quad(q):
    return q[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def orca_sum(key, row):
    """Check additivity of the original ORCA data within one calculation."""
    q = multipole_ecp.SYSTEMS[key.split('-')[0]][0]
    a = np.asarray(row['analytic'])[[0, 1, 2, 1, 2, 2], [0, 1, 2, 0, 0, 1]]
    return dict(charge=_max(sum(row['charges'])-q),
                dipole=_max(np.sum(row['dipole'], 0)-row['molecular_dipole']),
                quadrupole=_max(np.sum(row['quadrupole'], 0)-row['molecular_quadrupole']),
                alpha=_max(np.sum(row['polarizability'], 0)-a))


def errors(mf, r, row):
    """Keep atomic, molecular and sum errors separate."""
    m = multipole.moments(mf, origin=r['origin'])
    mu, q = m['dipole'], m['quadrupole']
    return dict(
        atomic=dict(charge=_max(r['charges']-row['charges']), dipole=_max(r['dipole']-row['dipole']),
                    quadrupole=_max(_quad(r['quadrupole'])-row['quadrupole']),
                    alpha=_max(r['orca_components']-row['polarizability'])),
        molecular=dict(energy=abs(float(mf.e_tot)-row['energy']), dipole=_max(mu-row['molecular_dipole']),
                       quadrupole=_max(q-row['molecular_quadrupole']),
                       alpha=_max(r['analytic']-row['analytic'])),
        sums=dict(charge=abs(r['charge_error']), dipole=_max(r['dipole'].sum(0)-mu),
                  quadrupole=_max(_quad(r['quadrupole']).sum(0)-q),
                  dq=_max(r['charge_response_error']), alpha=_max(r['quadrature_error']),
                  dquad=_max(r['quadrupole_error'])))


def tail_metric(x, row):
    """Compare the six printed α components against componentwise intervals."""
    bounds = x['polarizability_bounds'][:, [0, 1, 2, 1, 2, 2], [0, 1, 2, 0, 0, 1]]
    lo, hi = bounds[..., 0], bounds[..., 1]
    v = np.asarray(row['polarizability'])
    return dict(width=_max(hi-lo), excess=float(max(0., (lo-v).max(), (v-hi).max())))


def radial_scan():
    from pyscf.dft import gen_grid, radi

    for name in ('rbh', 'hi', 'teh2p'):
        mf = multipole_ecp.reference(name, '')
        for level in (3, 5, 7):
            for method in ('treutler', 'gauss_chebyshev', 'mura_knowles', 'becke'):
                grid = gen_grid.Grids(mf.mol)
                grid.level = level
                grid.radi_method = getattr(radi, method)
                grid.build(with_non0tab=False)
                x = atomic_response.analyze(mf, grids=grid, freq=.08)
                print(name, level, method, x['ngrid'], abs(x['charge_error']),
                      _max(x['charge_response_error']), _max(x['quadrature_error']),
                      _max(x['quadrupole_error']), x['orca_components'][0, 2], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-orca', type=Path)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--write', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--radial-scan', action='store_true')
    parser.add_argument('--level', type=int, default=5)
    args = parser.parse_args()
    if args.radial_scan:
        return radial_scan()
    cases = [*inputs(), *scan()]
    if args.run_orca:
        run_orca(args.run_orca, {k: dict(input=d) for k, d in cases})
    root = args.collect or args.run_orca
    data = collect(root, cases) if root else json.loads(DATA.read_text())
    if args.write:
        args.write.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        return
    if args.gpu:
        import electrolites
        electrolites.enable('atomic_response')
    for name in multipole_ecp.SYSTEMS:
        mf = multipole_ecp.reference(name, '', gpu=args.gpu)
        for axis, freq in FREQUENCIES.items():
            for model in ('orca7', 'valence_hf'):
                r = atomic_response.analyze(mf, level=args.level, proatoms=model, freq=freq,
                                            tail_bounds=model == 'orca7')
                for label, row in data.items():
                    if label.split('-')[:2] != [name, axis]:
                        continue
                    comparison = errors(mf, r, row)
                    if model == 'orca7':
                        comparison['tail'] = tail_metric(r, row)
                    print(label, model, json.dumps(comparison), flush=True)
    for key, row in data.items():
        print(key, row['points'], 'ORCA sums', orca_sum(key, row))


if __name__ == '__main__':
    main()
