"""Can rounding alone reconcile the published fits and deletions on S58–S60?

Run python -m benchmarks.mossbauer_loo --si path/to/ic801535v_si_001.pdf.
Without the PDF, report the archived diagnostics. No alternative coefficients
enter any calibration. See docs/M3_MOSSBAUER_WATER.md for the inequalities.
"""
import argparse
from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path

from benchmarks import mossbauer_literature as lit


DATA = Path(__file__).with_name('data')/'mossbauer_loo.json'


def _radius(s):
    """Half the last displayed place. Keep trailing zeroes if printed."""
    return F(1, 2*10**len(s.partition('.')[2]))


def _interval(s):
    half = _radius(s)
    return F(s)-half, F(s)+half


def _term(x, y, pivot, slope, offset, weight):
    """Extrema of g(x)*(weight*y - slope*x - offset) on a rectangle."""
    values = []
    for v in y:
        b = weight*v-offset
        if pivot is None:
            values.extend(b-slope*u for u in x)
        else:
            values.extend((u-pivot)*(b-slope*u) for u in x)
            if slope:
                u = (b/slope+pivot)/2
                if x[0] < u < x[1]:
                    values.append((u-pivot)*(b-slope*u))
    return min(values), max(values)


def check(raw, fits, center, *, moment=False):
    """Enclose an OLS normal equation, or its difference across two deletions.

    raw maps site names to printed (density, shift) strings, fits maps
    omitted sites (None for full data) to printed (slope, intercept) strings.
    Extremes use exact fractions, including the pivot and all printed decimals.
    """
    if not 1 <= len(fits) <= 2 or (len(fits) > 1 and None in fits):
        raise ValueError('supply one fit or a pair of single deletions')
    if any(k is not None and k not in raw for k in fits):
        raise ValueError('unknown omitted site')
    n = len(raw) if None in fits else len(raw)-1
    if n < 2:
        raise ValueError('insufficient rows for a linear fit')
    data = [(k, tuple(v-center for v in _interval(x)), _interval(y))
            for k, (x, y) in raw.items()]
    pivot = sum(F(x)-center for x, _ in raw.values())/len(raw) if moment else None
    # With fixed data the test is affine in the reported coefficients.
    # Move each to an endpoint. With these fixed, sites separate exactly.
    options = [list(product(_interval(a), _interval(b))) for a, b in fits.values()]
    extrema = []
    for corner in product(*options):
        lo = hi = F(0)
        for k, x, y in data:
            slope = offset = weight = 0
            for sign, omit, (a, b) in zip((1, -1), fits, corner):
                if k != omit:
                    slope += sign*a
                    offset += sign*b
                    weight += sign
            left, right = _term(x, y, pivot, slope, offset, weight)
            lo += left
            hi += right
        extrema.extend((lo/n, hi/n))
    lower, upper = min(extrema), max(extrema)
    return dict(lower=float(lower), upper=float(upper), excluded=not lower <= 0 <= upper)


def _fits(pages):
    """Map the S58 nonrelativistic, S59 and S60 coefficients to the raw series."""
    for page, text in enumerate(pages, 58):
        method = None
        for line in text.splitlines():
            cols = line.split()
            if not cols:
                continue
            if page == 60:
                if cols[0].startswith(('B3LYP/', 'TPSS/', 'TPSSh/')):
                    key, basis = cols[0].split('/')
                    method = lit._method(key)
                if not cols[0].lower().startswith('fe'):
                    continue
                omit, beta, alpha, c, _, _ = cols
                omit, geom, ligand = omit.lower(), 'TPSS', 'TZVP'
            else:
                if len(cols) not in (6, 7) or not cols[-3].isdigit():
                    continue
                if len(cols) == 7:
                    method = lit._method(cols.pop(0))
                basis, alpha, beta, c, _, _ = cols
                if page == 58 and basis == 'TZVPa':
                    # No unambiguous matching subset for this second ZORA table.
                    continue
                ligand = 'DEF2-TZVPP' if basis.startswith('def2-') else 'TZVP'
                if ligand == 'DEF2-TZVPP':
                    basis = 'CP(PPP)'
                else:
                    alpha, beta = beta, alpha
                geom = 'TPSS' if page == 58 else 'BP86'
                omit = None
            iron = {'TZVPa': 'ZORA-TZVP', 'ZORA': 'ZORA-TZVP',
                    'TZVPb': 'NR/recontracted'}.get(basis, basis)
            if not F(alpha) < 0 < F(beta):
                raise ValueError(f'check S{page} coefficient order')
            yield page, (geom, method, iron, ligand), int(c), omit, (alpha, beta)


def analyze(si):
    from pypdf import PdfReader

    pdf = PdfReader(si)
    raw = lit.read_tables((p.extract_text(extraction_mode='layout') for p in pdf.pages[34:57]),
                          as_strings=True)
    grouped = {}
    for page, key, c, omit, coeff in _fits(
            p.extract_text(extraction_mode='layout') for p in pdf.pages[57:60]):
        sample = grouped.setdefault((page, key, c), {})
        if omit in sample:
            raise ValueError(f'duplicate fit on S{page}')
        sample[omit] = coeff
    result, candidates = {}, {}
    for (page, key, c), sample in grouped.items():
        rows = raw[key]
        label = f'S{page} {key[1]} {key[2]} {key[3]}'
        if page == 60:
            if set(sample) != {'fe2cl4', 'fe3poro2', 'fe4mac'}:
                raise ValueError('check the three omissions on S60')
            for i, j in combinations(sample, 2):
                pair = {i: sample[i], j: sample[j]}
                result[f'{label} {i} {j}'] = dict(
                    mean=check(rows, pair, c), moment=check(rows, pair, c, moment=True))
            # One hypothesis, tested against every Fe(IV) entry in the table.
            # Passing both tests cannot identify the molecule actually omitted.
            candidates[label] = [
                k for k in rows if k.startswith('fe4') and not any(
                    check(rows, {i: sample[i], k: sample['fe4mac']}, c, moment=m)['excluded']
                    for i in ('fe2cl4', 'fe3poro2') for m in (False, True))]
        else:
            result[label] = dict(mean=check(rows, sample, c))
    if [sum(k.startswith(f'S{p} ') for k in result) for p in [58, 59, 60]] != [9, 15, 15]:
        raise ValueError('unexpected number of checks on S58–60')
    return dict(tests=result, compatible_fe4=candidates)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--si', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = analyze(args.si) if args.si else json.loads(DATA.read_text())
    for k, tests in result['tests'].items():
        for kind, t in tests.items():
            if t['excluded']:
                print(k, kind, 'interval', t['lower'], t['upper'])
    for k, names in result['compatible_fe4'].items():
        print(k, 'Fe(IV) omissions still possible in these tests', names)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    elif args.si and result != json.loads(DATA.read_text()):
        raise ValueError('the recomputed checks differ from the archive')


if __name__ == '__main__':
    main()
