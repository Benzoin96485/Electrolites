"""Paired ORCA 7 DLPNO-CCSD-F12 controls for singles, guesses and domains.

    python -m benchmarks.dlpno_ccsd_f12_native --write /scratch/user/cc-tests
    # Run ORCA in each new folder using calc.inp, redirect to calc.out.
    python -m benchmarks.dlpno_ccsd_f12_native --read /scratch/user/cc-tests

The two separated water calculations use untruncated PNOs and cost much
more than the monomer controls.
"""
import argparse
import json
import pathlib
import re

DATA = pathlib.Path(__file__).parent / 'data'
METHOD = {'C': 'DLPNO-CCSD-F12', 'D': 'DLPNO-CCSD-F12/D', 'T': 'DLPNO-CCSD(T)-F12/D'}


def cases():
    for cut in ('0', '1e-6', '1e-8'):
        for singles in sorted({'0', cut}):
            kw = (f'UseFullLMP2Guess false TCutDO 0 TCutMKN 0 TCutDOij 0 TCutPairs 0 '
                  f'TCutPNOSingles {singles} TCutPNO {cut}')
            for method in 'CD':
                yield f'semi{method}{cut}_{singles}', method, 'h2o', kw
            if cut == singles and cut != '1e-8':
                yield f'semiT{cut}', 'T', 'h2o', kw
    for method in 'CD':
        kw = 'TCutDO 0 TCutMKN 0 TCutDOij 0 TCutPairs 0 TCutPNOSingles 0 TCutPNO 1e-6'
        yield f'cc{method.lower()}1e-6', method, 'h2o', kw
    for do in ('0', '0.005'):
        kw = f'TCutDO {do} TCutPNO 0 TCutMKN 0 TCutDOij 1e-5 TCutPNOSingles 0 TCutPairs 0'
        yield f'exactc{do}', 'D', 'h2o_2_far', kw


def write(root):
    geom = json.loads((DATA / 'dlpno_f12_orca7.json').read_text())['cases']
    for name, method, atom, kw in cases():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=False)
        xyz = geom[atom].replace('; ', '\n')
        (folder / 'calc.inp').write_text(
            f'! {METHOD[method]} cc-pVDZ-F12 cc-pVDZ-F12-CABS cc-pVTZ/C VeryTightSCF TightPNO\n'
            f'%maxcore 3500\n%mdci {kw} end\n* xyz 0 1\n{xyz}\n*\n')


def parse(path, method):
    text = path.read_text()
    if 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text:
        raise ValueError(f'{path}: need a complete ORCA 7.0.0 output')

    def get(label, typ=float):
        values = re.findall(r'^' + re.escape(label) + r'\s+(?:\.\.\.|=|:)\s+([-\d.]+)',
                            text, re.MULTILINE)
        if len(values) != 1:
            raise ValueError(f'{path}: expected one {label!r}, found {len(values)}')
        return typ(values[0])

    energy = 'E(CORR)(corrected)' if 'E(CORR)(corrected)' in text else 'Uncorrected correlation energy'
    row = dict(method=method,
               iterative='Entering LMP2 iteration loop' in text,
               npno=get('Total Number of PNOs', int),
               ccsd=get(energy),
               b=get('Total T*B*T Contribution'),
               v=get('Total V*T MP2 Contribution'),
               vd=get('Total V*T CCSD without S Contribution'),
               vt=get('Total V*T CCSD with S Contribution'),
               f12=get('F12 correction'),
               cabs=get('F12-HF basis set correction'))
    if abs(row['b'] + row['vt'] - row['f12']) > 2e-12:
        raise ValueError(f'{path}: F12 correction inconsistent with components')
    if method == 'T':
        row['t'] = get('Triples Correction (T)')
    return row


def read(root):
    results = {}
    for name, method, atom, kw in cases():
        row = parse(root / name / 'calc.out', method)
        if row['iterative'] != ('UseFullLMP2Guess false' not in kw):
            raise ValueError(f'{name}: incorrect LMP2 guess')
        results.setdefault(atom, {})[name] = row
    return dict(program='ORCA 7.0.0', units='Eh', methods=METHOD, cases=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--write', type=pathlib.Path)
    action.add_argument('--read', type=pathlib.Path)
    args = parser.parse_args()
    if args.write:
        write(args.write)
    else:
        print(json.dumps(read(args.read), indent=1))
