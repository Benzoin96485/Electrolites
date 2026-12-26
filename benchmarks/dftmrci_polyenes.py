"""R2016 spin-adapted polyenes against GRaCI, including selection controls.

    python benchmarks/dftmrci_polyenes.py --inputs DIR
    # Run GRaCI separately per subdirectory with the settings documented
    # in docs/M5_DFT_MRCI.md. Emit checkpoints and calc.out in each.
    python benchmarks/dftmrci_polyenes.py --extract DIR
    python benchmarks/dftmrci_polyenes.py
    python benchmarks/dftmrci_polyenes.py --case c8_6_0_1 --gpu
"""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np

from electrolites import dftmrci as ci
if __package__:
    from .dftmrci_graci import REVISION, _native, _read, _template
else:
    from dftmrci_graci import REVISION, _native, _read, _template


DATA = Path(__file__).with_name('data') / 'dftmrci_polyenes.json'
# Carbon count, half-filled CAS size, S, number of reference iterations.
CASES = ('c4_6_0_1', 'c4_8_0_1', 'c4_10_0_1', 'c6_6_0_1', 'c6_6_1_1',
         'c6_8_0_1', 'c8_6_0_1', 'c8_8_0_1', 'c4_6_0_2', 'c4_8_0_2',
         'c6_6_0_2', 'c6_6_1_2')
TIGHT = ('c4_8_0_1', 'c4_10_0_1', 'c6_8_0_1', 'c8_8_0_1')
GROUPS = {'standard': CASES, 'reference_tight': TIGHT, 'no_deflation': ('c4_6_0_2',)}


def geometry(n):
    """Alternating 1.34 and 1.464 Å. Last H displaced 0.04 Å out of plane."""
    atoms = []
    x = y = 0.
    for i in range(n):
        atoms.append(f'C {x:.7f} {y:.7f} 0')
        atoms.append(f'H {x:.7f} {y + (-1)**i * 1.08:.7f} 0')
        if i in (0, n-1):
            sign = -1 if i == 0 else 1
            atoms.append(f'H {x + sign*np.sqrt(.75)*1.08:.7f} {y + sign*.54:.7f} '
                         f'{0 if i == 0 else .04}')
        d = 1.34 if i % 2 == 0 else 1.464
        x += np.sqrt(.75)*d
        y += (-1)**(i+1)*.5*d
    return '; '.join(atoms)


def _params(key):
    return tuple(map(int, key[1:].split('_')))


def _text(key, group):
    n, k, spin, cycles = _params(key)
    extra = '\n diag_iter = 120'
    if cycles > 1 and group != 'no_deflation':
        extra += '\n diag_deflate = True'
    return _template(geometry(n), spin, 6, k, k, 1., 'r2016', cycles=cycles, extra=extra)


def _extract(folder, key, group):
    row = _read(folder, _text(key, group))
    out = (folder/'calc.out').read_text()
    row['refs'] = list(map(int, re.findall(r'Number of configurations in the reference space: (\d+)', out)))
    row['ref_csf'] = list(map(int, re.findall(r'Number of CSFs in the reference space: (\d+)', out)))
    row['active'] = int(re.findall(r'Total number of active MOs:\s*(\d+)', out)[-1])
    row['configurations'] = int(re.findall(r'Total \|\s*(\d+)', out)[-1])
    row['min_ref_norm'] = list(map(float, re.findall(r'Minimum norm in the reference space: ([0-9.]+)', out)))
    # Each Davidson table ends in the residual and number of converged roots.
    residuals = re.findall(r'\s+(\d\.\d+E[+-]\d+)\s+6\s*\*+\s*All roots converged', out)
    row['residuals'] = list(map(float, residuals))
    assert len(row['refs']) == _params(key)[-1] == len(row['min_ref_norm'])
    assert row['residuals'] and len(row['e_tot']) == 6 and len(row['f']) == 5
    return row


def extract(root):
    rec = dict(revision=REVISION, epshij=1e-12)
    for group, keys in GROUPS.items():
        rec[group] = {key: _extract(root/group/key, key, group) for key in keys}
    DATA.write_text(json.dumps(rec, indent=2)+'\n')


def _errors(result, mu, f, ref):
    arrays = (result.e_ref, result.e_tot, f, mu)
    keys = ('e_ref', 'e_tot', 'f', 'mu')
    return {name: float(np.max(abs(computed-ref[name]))) for name, computed in zip(keys, arrays)}


def replay(cases=CASES, *, gpu=False):
    records = json.loads(DATA.read_text())
    assert records['revision'] == REVISION and records['epshij'] == 1e-12
    measurements = {}
    cache = {}
    for key in cases:
        n, k, spin, steps = _params(key)
        if n not in cache:
            cache[n] = _native(geometry(n))
        data = cache[n]
        row = records['standard'][key]
        nmo = int(np.count_nonzero(data.mo_energy < 1.))
        assert nmo == row['nmo'] and abs(data.e_tot-row['scf']) < 1e-8
        opts = None if steps == 1 else ci.Refinement(criterion='csf', max_cycles=steps)
        start = time.perf_counter()
        result = ci.kernel(data, k, k, nmo=nmo, max_rank=8, nroots=6, spin=spin,
                           refinement=opts, max_det=100_000, engine='links',
                           backend='gpu' if gpu else 'cpu')
        elapsed = time.perf_counter()-start
        mu = np.abs([result.dipole(0, i) for i in range(1, 6)]).T
        f = result.oscillator_strength()[1:]
        props = time.perf_counter()-start-elapsed
        errors = _errors(result, mu, f, row)
        history = result.history or (result,)
        weights = [float(min(item.reference_weight)) for item in history]
        matched = [float(min(item.matched_weight)) for item in history[1:]]
        print(f'{key:11} {len(result.space.active):3} MO {result.ndet:6} det {result.ncsf:6} CSF '
              f'{elapsed:6.2f} s  E {errors["e_tot"]:.2e}  f {errors["f"]:.2e} '
              f' |mu| {errors["mu"]:.2e}  min weight {weights[-1]:.4f}', flush=True)
        assert result.ncsf == row['ncsf'] and len(result.configs) == row['configurations']
        assert [item.nref for item in history] == row['refs']
        assert len(result.space.active) == row['active']
        np.testing.assert_allclose(np.sqrt(weights), row['min_ref_norm'], atol=5.1e-5, rtol=0)
        assert not matched or min(matched) > .99
        assert max(result.residuals) < 1e-9 and errors['e_ref'] < 1e-7
        assert errors['e_tot'] < 1e-8 and max(errors['f'], errors['mu']) < 1e-6
        for group in ('reference_tight', 'no_deflation'):
            if key not in records[group]:
                continue
            other = records[group][key]
            diff = _errors(result, mu, f, other)
            assert row['ncsf'] == other['ncsf'] and row['refs'] == other['refs']
            if group == 'reference_tight':
                assert max(other['residuals']) <= 1e-10
                assert max(diff['e_ref'], diff['e_tot']) < 1e-8
                assert max(diff['f'], diff['mu']) < 1e-6
            else:
                assert other['residuals'][-1] > 1e-4 and row['residuals'][-1] <= 1e-10
                assert diff['f'] > 1e-4 and errors['f'] < 1e-6
            errors[group] = diff
        matrix = result.space.matrix
        measurements[key] = dict(ndet=result.ndet, ncsf=result.ncsf, nnz=matrix.nnz,
                                 csr_bytes=sum(x.nbytes for x in
                                               (matrix.data, matrix.indices, matrix.indptr)),
                                 solver_seconds=elapsed, property_seconds=props,
                                 residual=float(max(result.residuals)), errors=errors,
                                 min_weight=weights, min_matched_weight=matched)
        del result, matrix, history
    return measurements


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--case', action='append', choices=CASES)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--measure', type=Path)
    args = parser.parse_args()
    if args.inputs:
        for group, keys in GROUPS.items():
            for key in keys:
                dest = args.inputs/group/key
                dest.mkdir(parents=True, exist_ok=False)
                (dest/'calc.inp').write_text(_text(key, group))
    elif args.extract:
        extract(args.extract)
    else:
        results = replay(args.case or CASES, gpu=args.gpu)
        if args.measure:
            args.measure.write_text(json.dumps(results, indent=2)+'\n')
