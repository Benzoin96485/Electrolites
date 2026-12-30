"""DoTrans controls for unrestricted, all-orbital TDA and full TD in ORCA 7.0.0.

Set ORCA_PATH to the ORCA program directory and supply a fresh output directory.

python -m benchmarks.utd_esa_orca --run /scratch/utd-esa
python -m benchmarks.utd_esa_orca --read /scratch/utd-esa
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import chain
import json
import os
from pathlib import Path
import re
import subprocess

from benchmarks.vibrations import write_fixture

DATA = Path(__file__).with_name('data')/'utd_esa_orca7.json'


def decks():
    sources = json.loads(DATA.with_name('uxas_orca7.json').read_text())['cases']
    for system in ('nh2', 'ch2'):
        for method in ('uhf', 'pbe', 'pbe0'):
            name = system+'-'+method
            tda = sources[name+'-tda-valence']['input']
            plain = tda.replace('  DoFullSemiclassical true\n', '').replace(
                '  DecomposeFosc true\n', '')
            if plain == tda:
                raise ValueError('missing higher multipole control')
            for label, source in ((name, tda), (name+'-plain', plain)):
                full = source.replace('  TDA true\n', '  TDA false\n')
                if source == full or full.count('  DoTrans All\n') != 1:
                    raise ValueError('missing transient source control')
                yield label+'-tda', source
                yield label+'-full', full.replace('  DoTrans All\n', '')
                yield label+'-all', full
                yield label+'-one', full.replace('  DoTrans All\n', '  DoTrans true\n  IRoot 1\n')


def grid_decks():
    """Vary CH2 quadrature and PBE parameters independently, with DoTrans off."""
    for name, source in decks():
        if name not in ('ch2-pbe-plain-full', 'ch2-pbe0-plain-full'):
            continue
        method = name.split('-')[1].upper()
        for acc in (7, 11):
            deck = source
            if acc != 7:
                deck = (deck.replace('IntAcc 7', f'IntAcc {acc}\n  GridPruning 0')
                        .replace('IntAccXC 7', f'IntAccXC {acc}'))
                yield f'{name}-grid{acc}', deck
            options = '  CBetaPBE 0.06672455060314922\n  XMuePBE 0.2195149727645171\n'
            lib = deck.replace('! UKS '+method, f'! UKS LibXC({method})')
            yield f'{name}-libxc{acc}', lib
            yield f'{name}-constants{acc}', deck.replace('%method\n', '%method\n'+options)


def run(root, workers):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    program = Path(os.environ['ORCA_PATH'])/'orca'

    def solve(item):
        name, deck = item
        path = root/name
        path.mkdir()
        (path/'job.inp').write_text(deck)
        with (path/'job.out').open('w') as out:
            code = subprocess.run([program, 'job.inp'], cwd=path, stdout=out,
                                  stderr=subprocess.STDOUT).returncode
        (path/'returncode').write_text(str(code))

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(solve, chain(decks(), grid_decks())))
    extract(root)


def _collect(root, inputs):
    data = {}
    for name, deck in inputs:
        path = root/name
        text = (path/'job.out').read_text()
        code = int((path/'returncode').read_text())
        diagnostic = ('[file orca_cis/cis_uv.cpp, line 705]: ERROR (ORCA_CIS): '
                      'SE>SE Transition densities ONLY implemented in RHF')
        normal = ('ORCA TERMINATED NORMALLY' in text
                  and 'ORCA-CIS/TD-DFT FINISHED WITHOUT ERROR' in text and code == 0)
        rejected = diagnostic in text and 'ORCA finished by error termination in CIS' in text
        if ((path/'job.inp').read_text() != deck or 'Program Version 7.0.0' not in text
                or normal == rejected):
            raise ValueError(f'incomplete or unmatched ORCA control in {path}')
        roots = re.findall(r'^STATE\s+(\d+):\s+E=\s+(\S+) au', text, re.M)
        if [int(i) for i, _ in roots] != list(range(1, 6)):
            raise ValueError(f'incomplete roots in {path}')
        tda = re.search(r'Tamm-Dancoff approximation\s+\.\.\.\s+(\S+)', text)[1]
        rows = re.findall(r'^\s*[1-5]-\S+\s+->\s+[1-5]-\S+\s+.*$', text, re.M)
        points = re.findall(r'Total number of grid points\s+\.\.\.\s+(\d+)', text)
        data[name] = dict(input_sha256=sha256(deck.encode()).hexdigest(),
                          returncode=code, normal=normal, diagnostic=diagnostic if rejected else None,
                          tda=tda, energy=[float(w) for _, w in roots],
                          grid_points=list(map(int, points)),
                          transient_headers=text.count('TRANSIENT'),
                          excited_rows=len(rows),
                          rpa_densities='Generating RPA transition densities' in text)
    return data


def extract(root):
    return dict(version='7.0.0', controls=_collect(root, decks()),
                grids=_collect(root, grid_decks()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', type=Path)
    mode.add_argument('--read', type=Path)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--data', type=Path, default=DATA)
    args = p.parse_args()
    if args.run:
        run(args.run, args.workers)
    else:
        write_fixture(args.data, extract(args.read))
