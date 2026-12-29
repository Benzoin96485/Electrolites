"""Isolate the ORCA 7.0.0 export issue for unrestricted RPA vectors.

Use --check DIR on the unmodified results of benchmarks.velocity_response
--run-orca DIR. Each export runs in a new temporary directory. No inputs
are changed and no files are removed from the SCF or RPA directory.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from benchmarks import velocity_response as v

DATA = v.DATA.with_name('velocity_conversion.json')


def convert(folder, with_cis, config=False):
    with TemporaryDirectory() as d:
        work = Path(d)
        shutil.copyfile(folder/'s.gbw', work/'s.gbw')
        if with_cis:
            shutil.copyfile(folder/'s.cis', work/'s.cis')
        if config:
            (work/'s.json.conf').write_text(json.dumps(
                dict(MOCoefficients=True, **{'1elIntegrals': ['S']})))
        run = subprocess.run([Path(os.environ['ORCA_PATH']).resolve()/'orca_2json', 's.gbw'],
                             cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = {'returncode': run.returncode}
        error = re.search(r'Vector elements: (\d+), Matrix size \((\d+) x (\d+)\)', run.stdout)
        if run.returncode:
            if not (error and 'Reading RPA vectors' in run.stdout):
                raise RuntimeError(run.stdout[-1000:])
            n, occ, vir = map(int, error.groups())
            out.update(elements=n, matrix=[occ, vir])
        else:
            obj = json.loads((work/'s.json').read_text())
            if obj['ORCA Header']['Version'] != '7.0.0':
                raise ValueError('check ORCA version')
            mol = obj['Molecule']
            out.update(mos=len(mol['MolecularOrbitals']['MOs']), atoms=len(mol['Atoms']))
        return out


def check(root):
    results = {}
    for name, case in json.loads(v.DATA.read_text()).items():
        folder = root/name
        if v.collect(folder)['input'] != case['input']:
            raise ValueError(f'unexpected input for {name}')
        results[name] = dict(gbw=convert(folder, False), both=convert(folder, True),
                             mo_only=convert(folder, True, True))
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', type=Path)
    p.add_argument('--write', type=Path)
    args = p.parse_args()
    data = check(args.check) if args.check else json.loads(DATA.read_text())
    if args.write:
        args.write.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    for key, controls in data.items():
        print(key, controls)
