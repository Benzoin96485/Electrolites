"""Generate paired ORCA 7.0.0 inputs and extract energy components (D06/F02).

    python -m benchmarks.dlpno_f12_native --write /scratch/user/f12
    # Run ORCA in each new directory, capturing calc.inp output in calc.out.
    python -m benchmarks.dlpno_f12_native --read /scratch/user/f12

Each MP2-F12 result has a matching LMP2 control with identical screening and
localization. The LMP2-F12 line includes CABS singles. The LMP2 line does not.
"""
import argparse
import json
import pathlib
import re

DATA = pathlib.Path(__file__).parent / 'data'
MP2 = {'r': 'DLPNO-MP2', 'c': 'DLPNO-MP2-F12', 'd': 'DLPNO-MP2-F12/D'}


def cases():
    """Yield a molecule, an input group name, the methods and MP2 options."""
    for mol in ('h2o', 'h2o_2_far'):
        yield mol, 'tight', 'rcd', ''
    for cut in ('1e-6', '1e-8'):
        yield 'h2o', cut, 'rcd', f'TCutDO 0 TCutMKN 0 TCutDOij 0 TCutPre 0 TCutPNO {cut}'
    for cut in ('0.002', '0.0005', '1e-4', '0'):
        yield 'h2o_2_far', f'do_{cut}', 'rd', f'TCutDO {cut}'
    for cut in ('0.005', '0'):
        opts = f'TCutDO {cut} TCutPNO 1e-9 TCutMKN 0 TCutDOij 1e-5'
        yield 'h2o_2_far', f'full_fit_{cut}', 'rd', opts
        yield 'h2o_2_far', f'full_fit_pno_{cut}', 'rd', opts.replace('1e-9', '0')


def write(root):
    geom = json.loads((DATA / 'dlpno_f12_orca7.json').read_text())['cases']
    for mol, name, methods, opts in cases():
        for method in methods:
            folder = root / f'{mol}_{name}_{method}'
            folder.mkdir(parents=True, exist_ok=False)
            block = f'%mp2 {opts} end\n' if opts else ''
            xyz = geom[mol].replace('; ', '\n')
            (folder / 'calc.inp').write_text(
                f'! {MP2[method]} cc-pVDZ-F12 cc-pVDZ-F12-CABS cc-pVTZ/C VeryTightSCF TightPNO\n'
                f'%maxcore 3500\n{block}* xyz 0 1\n{xyz}\n*\n')


def parse(path, method):
    text = path.read_text()
    if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
        raise ValueError(f'{path}: need a complete ORCA 7.0.0 output')

    def get(expr, typ=float):
        values = re.findall(expr, text, re.MULTILINE)
        if len(values) != 1:
            raise ValueError(f'{path}: expected one match for {expr!r}, found {len(values)}')
        return typ(values[0])

    label = 'LMP2' if method == 'r' else 'LMP2-F12'
    raw = get(rf'^{label} correlation energy \(all non-screened pairs\)\s+\.\.\.\s+([-\d.]+)')
    row = dict(raw=raw,
               pno=get(r'^Semicanonical PNO correction to energy\s+\.\.\.\s+([-\d.]+)'),
               retained=get(r'^Number of orbital pairs included:\s+(\d+)', int))
    if method != 'r':
        row['cabs'] = get(r'^\(2\)_S CABS correction to EHF\s+:\s+([-\d.]+)')
        row['pairs'] = get(r'^Number of pairs in F12 \(TCutDOF12 = .*?\)\s+\.\.\.\s+(\d+)', int)
    return row


def read(root):
    results = {}
    for mol, name, methods, opts in cases():
        rows = {}
        for method in methods:
            path = root / f'{mol}_{name}_{method}' / 'calc.out'
            row = parse(path, method)
            if method != 'r':
                ref = rows['r']
                if abs(row['pno'] - ref['pno']) > 1e-10 or row['retained'] != ref['retained']:
                    raise ValueError(f'{path}: LMP2 control has different truncation')
                row['f12'] = round(row['raw'] - ref['raw'] - row['cabs'], 12)
            rows[method] = row
        results.setdefault(mol, {})[name] = rows
    return dict(program='ORCA 7.0.0', units='Eh', methods=MP2, cases=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--write', type=pathlib.Path)
    action.add_argument('--read', type=pathlib.Path)
    args = parser.parse_args()
    if args.write:
        write(args.write)
    else:
        print(json.dumps(read(args.read), indent=1))
