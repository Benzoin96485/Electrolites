"""Paired ORCA 7 ESD(RR) decks with explicit 0 K and 600 K requests.

python -m benchmarks.rraman_temperature_orca --run /scratch/new-folder
python -m benchmarks.rraman_temperature_orca --extract /scratch/new-folder --data pairs.json
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from benchmarks import asa_ht_orca, rraman
from benchmarks.vibrations import write_fixture

DATA = rraman.DATA.with_name('rraman_temperature_orca7.json')


def cases():
    return {tag: json.loads(path.read_text())['cases']['h2o']
            for tag, path in (('fc', rraman.DATA), ('ht', asa_ht_orca.DATA))}


def requests():
    for name, model in cases().items():
        for temperature in (0, 600):
            source = model['input']
            deck = source.replace('%esd\n', f'%esd\n temp {temperature}\n')
            yield name, temperature, model, deck


def run(root):
    exe = Path(os.environ['ORCA_PATH'])/'orca'

    def execute(path, name, deck):
        (path/f'{name}.inp').write_text(deck)
        with (path/f'{name}.out').open('w') as out:
            subprocess.run([exe, f'{name}.inp'], cwd=path, stdout=out, stderr=subprocess.STDOUT,
                           check=True)

    root.mkdir(parents=True, exist_ok=False)
    source = cases()['fc']['input']
    gs = source.split('%tddft')[0].replace('ESD(RR)', 'Freq')+'* xyz '+source.split('* xyz ')[1]
    execute(root, 'gs', gs)
    for name, temperature, _, deck in requests():
        path = root/f'{name}-{temperature}'
        path.mkdir()
        shutil.copy2(root/'gs.hess', path/'gs.hess')
        execute(path, 'calc', deck)


def extract(root):
    """Check the actual temperature, completion markers and every output bin."""
    ground = (root/'gs.out').read_text()
    if 'Program Version 7.0.0' not in ground or 'ORCA TERMINATED NORMALLY' not in ground:
        raise ValueError(f'incomplete ground frequency calculation in {root}')
    rows = {}
    for name, temperature, model, deck in requests():
        folder = root/f'{name}-{temperature}'
        text = (folder/'calc.out').read_text()
        # surface_data checks the ORCA version and both termination markers.
        surface = rraman.surface_data(folder)
        if surface['input'] != deck or (folder/'gs.hess').read_bytes() != (root/'gs.hess').read_bytes():
            raise ValueError(f'incomplete or inconsistent ORCA control in {folder}')
        keep = {key: surface[key] for key in ('mode_frequency', 'displacement', 'e00', 'gamma',
                                              'transition_dipole')}
        keep['laser'] = model['laser']
        if name == 'ht':
            table = text.split('The first order derivatives per mode are:')[1].split('Real part:')[1]
            lines = table.strip().splitlines()[1:1+len(keep['mode_frequency'])]
            keep['derivative'] = [list(map(float, line.split()[1:])) for line in lines]
        actual = float(re.search(r'Temperature used:\s+(\S+) K', text)[1])
        points = int(re.search(r'Number of points:\s+(\d+)', text)[1])
        reset = [line.strip() for line in text.splitlines() if 'reseting temperature' in line]
        spectra = {}
        for laser, archive in zip(model['laser'], model['profiles']):
            path = folder/f'calc.spectrum.{laser}'
            with path.open() as data:
                if data.readline().split() != ['Energy', 'TotalSpectrum', 'IntensityO1', 'IntensityO2']:
                    raise ValueError(f'unexpected ORCA spectrum header in {path}')
                values = np.loadtxt(data)
            if (values.shape != (points, 4) or not np.isfinite(values).all()
                    or not np.all(np.diff(values[:, 0]) > 0.)
                    or not np.allclose(values[:, 1], values[:, 2:].sum(axis=1), rtol=2e-6, atol=0.)):
                raise ValueError(f'incomplete ORCA spectrum in {path}')
            idx = np.searchsorted(values[:, 0], model['grid'])
            np.testing.assert_array_equal(values[idx, 0], model['grid'])
            delta = abs(values[idx, 2:]-archive).max()/np.max(archive)
            spectra[str(laser)] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                       peak_row=values[values[:, 1].argmax()].tolist(),
                                       archived_error=float(delta))
        rows[f'{name}-{temperature}'] = dict(input=deck, requested=temperature, used=actual,
                                            warnings=reset, points=points, model=keep, spectra=spectra)
    return dict(version='ORCA 7.0.0', ground=(root/'gs.inp').read_text(), cases=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path)
    source.add_argument('--extract', type=Path)
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    if args.run:
        run(args.run)
    else:
        write_fixture(args.data, extract(args.extract))
