"""Extract one 4+4 root ORCA 7.0.0 SOC-TD reference from a completed output."""
import argparse
import json
from pathlib import Path
import re


def _table(text, title, ncol):
    rows = re.findall(r'^ +(\d+) +(\d+) +([-\d.]+) +([-\d.]+) +([-\d.]+) *$',
                      text.split(title, 1)[1].split('\n\n', 1)[0], re.M)
    # ORCA prints only the TT upper triangle for TDA and both halves
    # for full response. In both cases store the same ten entries.
    allowed = [[(i, j) for i in range(4) for j in range(ncol)]]
    if ncol == 4:
        allowed.append([(i, j) for i in range(4) for j in range(i, 4)])
    if [(int(i), int(j)) for i, j, *_ in rows] not in allowed:
        raise ValueError(f'incomplete or reordered {title} table')
    return [[float(a) for a in v] for i, j, *v in rows if ncol == 5 or int(i) <= int(j)]


def extract(path):
    text = Path(path).read_text()
    if ('Program Version 7.0.0' not in text or text.count('ORCA TERMINATED NORMALLY') != 1
            or text.count('SCF CONVERGED AFTER') != 1
            or text.count('Storing the converged CI vectors') != 2):
        raise ValueError('expected one completed ORCA 7.0.0 calculation with two converged channels')
    inp = re.findall(r'^\| *\d+> (.*)$', text.split('****END OF INPUT****', 1)[0].rstrip(), re.M)
    energies = []
    for spin in ('SINGLETS', 'TRIPLETS'):
        before, _ = text.split(f'EXCITED STATES ({spin})', 1)
        roots = re.findall(r'^ +E\[ *(\d+)\] = +([-\d.]+)', before, re.M)[-4:]
        if [int(i) for i, _ in roots] != list(range(4)):
            raise ValueError(f'expected four {spin} roots')
        energies.extend(float(e) for _, e in roots)
    summary = re.findall(r'^STATE +\d+: +E= +([-\d.]+) au', text, re.M)
    if len(summary) != 8 or any(abs(x-float(y)) > 5.01e-7 for x, y in zip(energies, summary)):
        raise ValueError('iteration energies disagree with the excited-state summaries')
    levels = text.split('Eigenvalues of the SOC matrix:')[1].split('Eigenvectors of the SOC matrix:')[0]
    levels = re.findall(r'^ +(\d+): +([-\d.]+)', levels, re.M)
    header = 'SOC CORRECTED ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS'
    lines = text.split(header)[1].split('\n\n')[0].splitlines()
    transitions = [row.split() for row in lines if ' -> ' in row]
    if ([int(i) for i, _ in levels] != list(range(17)) or
            [int(row[2].split('-')[0]) for row in transitions] != list(range(1, 17))):
        raise ValueError('missing or reordered levels or transitions')
    st = 'CALCULATED REDUCED SOCME BETWEEN TRIPLETS'
    data = dict(input='\n'.join(inp)+'\n', energies=energies,
                levels_cm=[float(e) for _, e in levels],
                stabilization_cm=float(text.split('SOC stabilization of the ground state:')[1].split()[0]),
                st_cm=_table(text, st+' AND SINGLETS', 5), tt_cm=_table(text, st+'   ', 4),
                strengths=[float(row[6]) for row in transitions])
    if 'PBE0' in inp[0]:
        data['scf_e'] = float(re.findall(r'^Total Energy +: +([-\d.]+) Eh', text, re.M)[-1])
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.output), indent=2))
