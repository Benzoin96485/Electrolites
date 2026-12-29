"""Predict the same eight aqueous isomer shifts with disjoint training sites.

Run python -m benchmarks.mossbauer_transfer from the repository root.
Only archived densities are needed. The printed Table 1 fits have seen
test compounds, so they play no role in this comparison.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks import mossbauer_chloride as chloride, mossbauer_water as water
from benchmarks.mossbauer import SITES
from electrolites import mossbauer as mb


def standards():
    return {(m, b): mb.romelt(m, fe_basis=water.IRON[b]) for m, b in chloride.CASES}


def split(fits, *, omit_feno6=False):
    """Match sample identity and measured shifts before splitting."""
    common = set.intersection(*(set(f.regression.names) for f in fits.values()))
    if not common.issuperset(SITES):
        raise ValueError('all eight targets must have SI data in every series')
    if omit_feno6:
        common.remove('feno6')
    training = sorted(common.difference(SITES))
    sites = [*training, *SITES]
    shifts = None
    for f in fits.values():
        r = f.regression
        y = [r.shift[r.names.index(k)] for k in sites]
        if shifts is not None and not np.array_equal(y, shifts):
            raise ValueError('experimental shifts differ between series')
        shifts = y
    return training, dict(zip(sites, shifts))


def densities(method, basis, fit, water_data, chloride_data):
    """Use the stabilized high-spin Fe(II) chloride on all three backends."""
    records = {}
    for k in SITES:
        if k == 'fe2cl4':
            row = chloride_data[f'{method}-{basis}']
            if not all(row[s]['stable'] for s in ('cpu', 'gpu')) or row['orca']['stability_min'][-1] <= 0:
                raise ValueError('check the final chloride solution')
            values = (row['orca'], row['cpu']['after'], row['gpu']['after'])
        else:
            if method == 'B3LYP5':
                row = water_data['cases'][f'{k}.{basis}']
            else:
                row = water_data['controls'][f'{k}.{method}.{basis}.water']
            values = (row, row['cpu'], row['gpu'])
            if any(mb.Protocol(**v['protocol']) != fit.protocol for v in values[1:]):
                raise ValueError(f'protocol mismatch for {k}')
        records[k] = dict(zip(('orca', 'cpu', 'gpu'), (v['rho0'] for v in values)))
        records[k]['si'] = fit.regression.density[fit.regression.names.index(k)]
    return records


def evaluate(fits, water_data, chloride_data, *, omit_feno6=False):
    """All reported shifts are in mm/s. Extrapolations are retained and marked."""
    training, shifts = split(fits, omit_feno6=omit_feno6)
    result = {}
    for (m, b), source in fits.items():
        r = source.regression
        x = [r.density[r.names.index(k)] for k in training]
        y = [shifts[k] for k in training]
        fit = mb.fit(x, y, names=training, center=source.center, protocol=source.protocol,
                     reference=source.reference, source='Matched subset of '+source.source)
        lo, hi = fit.density_range
        rows = densities(m, b, source, water_data, chloride_data)
        predictions = {}
        for backend in ('si', 'orca', 'cpu', 'gpu'):
            rho = np.array([rows[k][backend] for k in SITES])
            pred = fit.predict(rho, extrapolate='allow')
            errors = pred-np.array([shifts[k] for k in SITES])
            predictions[backend] = dict(shift=dict(zip(SITES, pred)),
                                        mae=np.mean(abs(errors)), rmse=np.sqrt(np.mean(errors**2)),
                                        outside=[k for k, v in zip(SITES, rho) if not lo <= v <= hi])
        result[f'{m}-{b}'] = dict(alpha=fit.alpha, beta=fit.beta, center=fit.center,
                                  density_range=fit.density_range, density=rows,
                                  predictions=predictions)
    return dict(training=training, targets=SITES, experimental=shifts, results=result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--water', type=Path, default=water.DATA)
    p.add_argument('--chloride', type=Path, default=chloride.DATA)
    p.add_argument('--omit-feno6', action='store_true', help='omit the flagged S36 training row everywhere')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    data = evaluate(standards(), json.loads(args.water.read_text()),
                    json.loads(args.chloride.read_text()), omit_feno6=args.omit_feno6)
    print('Training sites', *data['training'])
    print('Protocol       MAE (SI, ORCA, CPU, GPU) in mm/s            CPU extrapolations')
    for key, v in data['results'].items():
        out = v['predictions']
        print(f'{key:12s}', *(f'{x["mae"]:10.6f}' for x in out.values()), *out['cpu']['outside'])
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
