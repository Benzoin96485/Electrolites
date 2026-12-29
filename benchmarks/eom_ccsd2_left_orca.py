"""Generate or extract ORCA 7 EE-CCSD(2) left/right amplitude controls."""
import argparse
import json
from pathlib import Path
import re


CASES = ('water', 'nh3', 'h2co')
INPUTS = Path(__file__).with_name('data') / 'eom_ccsd2_orca7.json'


def input_text(case):
    frozen = 'FrozenCore' if case['frozen'] else 'NoFrozenCore'
    return f"""! RHF EE-EOM-CCSD cc-pVDZ VeryTightSCF NoAutoStart NoSym {frozen}
%mdci
 NRoots 3
 CCSD2 true
 DoLeft true
 KCOpt KC_AOBLAS
 DTol 1e-8
 MaxIter 150
end
* xyz 0 1
{case['atom']}
*
"""


def inputs(folder):
    data = json.loads(INPUTS.read_text())
    for name in CASES:
        d = folder / name
        d.mkdir(parents=True, exist_ok=False)
        (d / 'calc.inp').write_text(input_text(data[name]))


def extract(folder):
    data = json.loads(INPUTS.read_text())
    result = {}
    keys = ('Program Version 7.0.0', 'RHF CCSD(2)  is done', 'AO-DIRECT+BLAS',
            'The Lambda iterations for RHF-CCSD have converged', 'ORCA TERMINATED NORMALLY')
    for name in CASES:
        d = folder / name
        text = (d / 'control.out').read_text()
        expected = input_text(data[name])
        if (d / 'calc.inp').read_text() != expected:
            raise ValueError(f'{name} input differs from generated case')
        lines = expected.splitlines()
        echoed = re.findall(r'^\|\s+\d+> (.*)$', text, re.MULTILINE)
        if echoed[:len(lines)] != lines:
            raise ValueError(f'{name} output has a different input')
        if (not all(k in text for k in keys) or 'error termination' in text
                or text.count('The EOM iterations have converged') != 2):
            raise ValueError(f'{name} lacks a normally completed two-sided solve')
        result[name] = {}
        for side in ('RHS', 'LHS'):
            _, _, block = text.partition(f'EOM-CCSD RESULTS ({side})')
            block = block.split('EOM-CCSD RESULTS (')[0]
            matches = re.findall(r'^IROOT=\s+(\d+):\s+([-.\d]+) au(.*?)Percentage singles',
                                 block, re.MULTILINE | re.DOTALL)
            if [m[0] for m in matches] != ['1', '2', '3']:
                raise ValueError(f'{name} lacks three {side} roots')
            out = result[name][side] = []
            for _, energy, section in matches:
                singles = re.findall(r'^\s*([-.\d]+)\s+(\d+)\s*->\s*(\d+)\s*$',
                                     section, re.MULTILINE)
                doubles = re.findall(r'^\s*([-.\d]+)\s+(\d+)\s*->\s*(\d+)'
                                     r'\s+(\d+)\s*->\s*(\d+)\s*$', section, re.MULTILINE)
                if not singles:
                    raise ValueError(f'{name} {side} has no printed single excitations')
                out.append(dict(energy=float(energy),
                                singles=[[int(i), int(a), float(v)] for v, i, a in singles],
                                doubles=[[int(i), int(a), int(j), int(b), float(v)]
                                         for v, i, a, j, b in doubles]))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--inputs', type=Path)
    options.add_argument('--extract', type=Path)
    args = parser.parse_args()
    if args.inputs:
        inputs(args.inputs)
    else:
        print(json.dumps(extract(args.extract), indent=2))
