"""Native double-residue checks in Dalton and DoTrans controls in ORCA 7.

Run each program in its own software environment. Use fresh directories.

python -m benchmarks.td_esa_native --dalton /scratch/dalton
python -m benchmarks.td_esa_native --orca /scratch/orca
python -m benchmarks.td_esa_native --extract /scratch/dalton /scratch/orca
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks.transient import CASES
from benchmarks.vibrations import write_fixture

DATA = Path(__file__).with_name('data')/'td_esa_native.json'
MOLECULE = """BASIS
3-21G
Water
Excited-state response control
Atomtypes=2 NoSymmetry
Charge=8.0 Atoms=1
O     0.000000     0.000000     0.000000
Charge=1.0 Atoms=2
H     0.080000     1.450000     1.140000
H     0.000000    -1.540000     1.060000
"""
MODELS = {'hf': '.HF', 'pbe': '.DFT\nLIBXC GGA_X_PBE GGA_C_PBE',
          'pbe0': '.DFT\nLIBXC HYB_GGA_XC_PBEH'}


def dalton_cases():
    for name, wf in MODELS.items():
        grids = '' if name == 'hf' else '*DFT INPUT\n.GRID TYPE\nGC2 SSF\n.RADINT\n1e-11\n'
        for spin in (0, 1):
            for gauge in ('DIPLEN', 'DIPVEL'):
                tag = name + ('-t' if spin else '') + ('-v' if gauge == 'DIPVEL' else '')
                deck = f"""**DALTON
.RUN RESPONSE
**WAVE FUNCTIONS
{wf}
*SCF INPUT
.THRESH
1.0D-10
{grids}**RESPONSE
*QUADRATIC
.DOUBLE RESIDUE
.{gauge}
.ROOTS
 3
.ISPABC
 0 {spin} {spin}
.THCLR
1.0D-8
.THCPP
1.0D-8
.MAX IT
100
**END OF
"""
                yield tag, deck, spin, gauge


def orca_cases():
    for xc in ('rhf', 'pbe0', 'pbe'):
        source = CASES[f'water-{xc}-tda']['input']
        full = source.replace('TDA true', 'TDA false')
        yield xc+'-tda', source
        yield xc+'-full', full.replace('  DoTrans All\n', '')
        yield xc+'-fulltrans', full
        yield xc+'-fullone', full.replace('  DoTrans All\n', '  DoTrans true\n  IRoot 1\n')


def run(root, dalton):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for name, deck, *_ in dalton_cases() if dalton else orca_cases():
        path = root/name
        path.mkdir()
        if dalton:
            (path/'job.dal').write_text(deck)
            (path/'mol.mol').write_text(MOLECULE)
            args = [Path(os.environ['DALTON_PATH'])/'dalton', '-t', path/'tmp', '-noarch',
                    '-nobackup', 'job', 'mol']
            log = path/'dal.log'
        else:
            (path/'job.inp').write_text(deck)
            args, log = [Path(os.environ['ORCA_PATH'])/'orca', 'job.inp'], path/'job.out'
        with log.open('w') as out:
            subprocess.run(args, cwd=path, stdout=out, stderr=subprocess.STDOUT, check=True)


def _dalton(text, spin, gauge):
    """Collect full Cartesian vectors indexed by both one-based root labels."""
    energies = np.full(3, np.nan)
    vectors = {}
    lines = text.splitlines()
    for n, line in enumerate(lines):
        if not line.startswith('@ B and C excitation energies, moment:'):
            continue
        label, sym, operator_spin = lines[n-4].split(':')[1].split()
        if label[1:] != gauge or sym != '1' or operator_spin != '0':
            raise ValueError('unexpected Dalton operator')
        i, j = [int(lines[k].split(':')[1].split()[0]) for k in (n-3, n-2)]
        if not 1 <= i <= j <= 3:
            raise ValueError('unexpected Dalton root labels')
        for k in (n-3, n-2):
            if lines[k].split(':')[1].split()[1:] != ['1', str(spin)]:
                raise ValueError('unexpected Dalton excited-state symmetry or spin')
        a, b, value = map(float, line.split(':')[1].split())
        for pos, w in ((i, a), (j, b)):
            if np.isfinite(energies[pos-1]) and energies[pos-1] != w:
                raise ValueError('inconsistent Dalton excitation energies')
            energies[pos-1] = w
        row = vectors.setdefault((i, j), np.full(3, np.nan))
        axis = 'XYZ'.index(label[0])
        if np.isfinite(row[axis]):
            raise ValueError('duplicate Dalton component')
        row[axis] = value
    if (len(vectors) != 6 or not np.isfinite(list(vectors.values())).all()
            or not np.all(np.diff(energies) > 0)):
        raise ValueError('incomplete Dalton moments')
    return dict(energy=energies.tolist(), moments={f'{i}-{j}': v.tolist()
                                                  for (i, j), v in sorted(vectors.items())})


def extract(dalton, orca):
    data, revisions, libxc = {}, set(), set()
    for name, deck, spin, gauge in dalton_cases():
        path = dalton/name
        text = (path/'job_mol.out').read_text()
        if ((path/'job.dal').read_text() != deck or (path/'mol.mol').read_text() != MOLECULE
                or 'End of Dynamic Property Section (RESPONS)' not in text
                or 'Total wall time used in DALTON:' not in text):
            raise ValueError(f'incomplete or unmatched Dalton control in {path}')
        revisions.add(re.search(r'Last Git revision\s+\| (\w+)', text)[1])
        if '.DFT' in deck:
            libxc.add(re.search(r'Libxc version (\S+)', text)[1])
        data[name] = dict(input=deck, **_dalton(text, spin, gauge))
    if len(revisions) != 1 or len(libxc) != 1:
        raise ValueError('inconsistent Dalton revisions')
    controls = {}
    for name, deck in orca_cases():
        path = orca/name
        text = (path/'job.out').read_text()
        if ((path/'job.inp').read_text() != deck or 'Program Version 7.0.0' not in text
                or 'ORCA TERMINATED NORMALLY' not in text
                or 'ORCA-CIS/TD-DFT FINISHED WITHOUT ERROR' not in text):
            raise ValueError(f'incomplete or unmatched ORCA control in {path}')
        roots = re.findall(r'^STATE\s+(\d+):\s+E=\s+(\S+) au', text, re.M)
        if [int(i) for i, _ in roots] != list(range(1, 6)):
            raise ValueError(f'incomplete roots in {path}')
        tda = re.search(r'Tamm-Dancoff approximation\s+\.\.\.\s+(\S+)', text)[1]
        rows = re.findall(r'^\s*[1-5]-1A\s+->\s+[1-5]-1A\s+.*$', text, re.M)
        controls[name] = dict(input_sha256=sha256(deck.encode()).hexdigest(),
                              tda=tda, energy=[float(w) for _, w in roots],
                              transient_headers=text.count('TRANSIENT'),
                              excited_rows=len(rows),
                              rpa_densities='Generating RPA transition densities' in text)
    return dict(dalton_revision=revisions.pop(), libxc=libxc.pop(), molecule=MOLECULE,
                dalton=data, orca_version='7.0.0', orca=controls)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--dalton', type=Path)
    source.add_argument('--orca', type=Path)
    source.add_argument('--extract', type=Path, nargs=2)
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    if args.extract:
        write_fixture(args.data, extract(*args.extract))
    else:
        run(args.dalton or args.orca, args.dalton is not None)
