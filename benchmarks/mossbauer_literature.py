"""Audit the Römelt et al. tables against local copies of the article and SI.

    python -m benchmarks.mossbauer_literature ic801535v.pdf ic801535v_si_001.pdf

Only this reproduction command needs pypdf. No PDF is distributed.
"""
import argparse
import re
import warnings

import numpy as np

from electrolites import mossbauer as mb
from electrolites._mossbauer_data import TABLE1


def _method(text):
    key = text.upper()
    return {'BP': 'BP86', 'B3LYP': 'B3LYP5'}.get(key, key)


def table1(text):
    """Read the printed 15 rows on p. 785 independently of the calibration code."""
    pattern = re.compile(
        r'^\s*(?:(\w+)\s+)?(CP\(PPP\)|TZVPa?)\s+'
        r'(-\d\.\d+)\s+(\d\.\d+)\s+(\d{2})\s+(\d{3})\s+(\d\.\d+)\s+(\d\.\d+)')
    data = {}
    method = None
    for line in text.splitlines():
        match = pattern.match(line)
        if match:
            name, basis, alpha, beta, high, low, r2, sd = match.groups()
            if name:
                method = _method(name)
            key = method, 'ZORA-TZVP' if basis == 'TZVPa' else basis
            if key in data:
                raise ValueError(f'duplicate Table 1 row {key}')
            data[key] = (float(alpha), float(beta), int(high+low), float(r2), float(sd))
    if data != TABLE1:
        raise ValueError(f'check Table 1 extraction: {set(data.items()) ^ set(TABLE1.items())}')
    return data


def read_tables(pages, *, as_strings=False):
    """S35–S57, keeping all measured values, including the anomalous ones."""
    tables = {}
    aliases = {'feno605': 'feno6', 'fesme2': 'fesme'}
    for i, text in enumerate(pages, 35):
        for line in text.splitlines():
            heading = ''.join(line.split()).upper()
            if 'TZ' in heading:
                geom = 'TPSS' if i < 49 else 'BP86'
                method = _method(heading.split('/')[0])
                lig = 'DEF2-TZVPP' if 'DEF2' in heading else 'TZVP'
                if 'PPP' in heading:
                    fe = 'CP(PPP)'
                elif 'RECONTRACTED' in heading:
                    fe = 'NR/recontracted'
                elif 'ZORA' in heading:
                    fe = 'ZORA-TZVP'
                else:
                    fe = 'TZVP'
                key = geom, method, fe, lig
                if key in tables:
                    raise ValueError(f'duplicate SI table {key}')
                table = tables[key] = {}
            elif heading.startswith('FE'):
                name, rho, shift = line.lower().replace(',', '.').replace('−', '-').split()
                name = aliases.get(name, name)
                if shift == '--' and name == 'fe3cl6':
                    continue
                if name in table:
                    raise ValueError(f'duplicate SI entry {name} on S{i}')
                table[name] = (rho, shift) if as_strings else (float(rho), float(shift))
    if len(tables) != 39:
        raise ValueError(f'expected 39 SI series, found {len(tables)}')
    return tables


def solve(values, center):
    x, y = np.array(list(values.values())).T
    x -= center
    a, b = np.linalg.lstsq(np.column_stack((x, np.ones_like(x))), y, rcond=None)[0]
    rss = np.sum((y-a*x-b)**2)
    return a, b, 1-rss/np.sum((y-y.mean())**2), np.sqrt(rss/(len(y)-2))


def audit(tables, published):
    """Refit measured rows. Check every native-series value and printed coefficient."""
    checked = 0
    for key, raw in tables.items():
        geom, method, fe, lig = key
        if fe == 'NR/recontracted':
            center = 12470 if method == 'BP86' else 12460
        elif geom == 'BP86' and method == 'B2PLYP' and fe == 'ZORA-TZVP':
            center = 13770
        else:
            center = published[method, fe][2]
        print(*key, 'n', len(raw), 'C', center, 'fit', np.round(solve(raw, center), 6))
        rows = raw.copy()
        if key == ('TPSS', 'TPSS', 'TZVP', 'TZVP'):
            bp = tables[geom, 'BP86', fe, lig]
            same = {k for k, pair in raw.items() if pair == bp.get(k)}
            if same != {'fe2f6', 'fe6o4', 'feno6'}:
                raise ValueError(f'check S36 and S39 coincidences {same}')
            reduced = {k: v for k, v in raw.items() if k not in same}
            u, v, *_ = solve(reduced, center)
            x, y, *_ = solve(raw, center)
            delta = max(abs((rho-center)*(u-x)+v-y) for rho, _ in raw.values())
            print('  excluding', sorted(same), '(diagnosis only)',
                  np.round(solve(reduced, center), 6), 'max change', delta, 'mm/s')
        if key == ('TPSS', 'BP86', 'TZVP', 'TZVP'):
            if rows.pop('fe3cn6') != tables[geom, method, 'ZORA-TZVP', lig]['fe3cn6']:
                raise ValueError('check S39 and S40 fe3cn6')
            print('  excluding S39 fe3cn6', np.round(solve(rows, center), 6))
        if key == ('TPSS', 'TPSS', 'ZORA-TZVP', 'TZVP'):
            if rows.pop('fe4mac') != tables[geom, 'BP86', fe, lig]['fe4mac']:
                raise ValueError('check S37 and S40 fe4mac')
            print('  excluding S37 fe4mac (diagnosis only)', np.round(solve(rows, center), 6))
        if key == ('TPSS', 'B3LYP5', 'ZORA-TZVP', 'TZVP'):
            if rows != tables[geom, 'B2PLYP', fe, lig]:
                raise ValueError('check identical S43 and S45–46 ZORA series')
            print('  duplicate of B2PLYP, excluded from native fits')
        if fe not in ('CP(PPP)', 'TZVP'):
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='BP86/TZVP refit, excluding S39')
            warnings.filterwarnings('ignore', message='TPSS/TZVP refit, retaining S36')
            cal = mb.romelt(method, geometry=geom, ligand_basis=lig, fe_basis=fe)
        reg = cal.regression
        if set(reg.names) != set(rows):
            raise ValueError(f'unmatched rows: {key}')
        np.testing.assert_equal(np.array([rows[n] for n in reg.names]),
                                np.column_stack((reg.density, reg.shift)))
        np.testing.assert_allclose(solve(rows, center),
                                   [cal.alpha, cal.beta, reg.r2, reg.residual_sd], atol=1.e-10)
        checked += 1
        if geom == 'TPSS' and lig == 'TZVP':
            paper = mb.romelt(method, fe_basis=fe, source='table1')
            diff = abs(cal.predict(reg.density)-paper.predict(reg.density))
            print('  largest shift change using Table 1', diff.max(), 'mm/s')
    if len(published) != 15 or checked != 24:
        raise ValueError('expected 15 printed relations and 24 nonrelativistic fits')
    print(f'Checked {len(published)} Table 1 rows, {len(tables)} SI series '
          f'and {checked} native refits.')


def main():
    from pypdf import PdfReader

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('article')
    parser.add_argument('si')
    args = parser.parse_args()
    page = PdfReader(args.article).pages[1]
    si = PdfReader(args.si)
    published = table1(page.extract_text(extraction_mode='layout'))
    tables = read_tables(p.extract_text(extraction_mode='layout') for p in si.pages[34:57])
    audit(tables, published)


if __name__ == '__main__':
    main()
