"""Line and photon factors of the H2S+ ORCA 7.0.0 Gaussian RIXS maps.

Default: evaluate the archived lines on a sparse sample of the maps.
--read PATH uses all grid values from orca_mapspc in PATH.
--record PATH updates the compact archive from those same files.
See docs/M3_SGSDFT.md for the four commands.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from electrolites.sgsdft import _gaussian_map
from .sgsdft import DATA, ORCA_EV

FILE = DATA.with_name('sgsdft_planes.json')
HALF = np.array([1.4, 1.2])  # Gaussian 1/e half-widths, eV


def lines(path):
    """Read the energy lists and dipole products exactly as written.

    The spin-free file has two full MO lists. The SOC file has one list
    of virtual spinors. Keep even the nonphysical occupied spectators in
    the former for this diagnostic of the external postprocessor only.
    """
    rows = [s.split() for s in path.read_text().splitlines()]
    if rows[0] != ['$orca_rixs'] or int(rows[1][0]) != len(rows[2]):
        raise ValueError(f'bad RIXS header in {path}')
    energy, poles = [], []
    pos = 3
    for n in map(int, rows[2]):
        energy.append([float(x[0]) for x in rows[pos:pos+n]])
        pos += n
    while rows[pos][0] != '-1':
        block, count, _, _ = map(int, rows[pos][:4])
        if count != len(energy[block]):
            raise ValueError(f'incomplete spectator list in {path}')
        core, donor = map(float, rows[pos][4:])
        weights = [float(x[0]) for x in rows[pos+1:pos+1+count]]
        poles.append([block, core, donor, weights])
        pos += 1+count
    return dict(energy=energy, poles=poles)


def read(folder, compact):
    data = {}
    for name in ('calc.rixs', 'calc.rixssoc'):
        item = data[name] = lines(folder/name)
        for emission in (False, True):
            tag = 'emission' if emission else 'loss'
            fn = ('emit.' if emission else '')+name+'.direct_rixs.dat'
            grid = np.loadtxt(folder/fn)
            nx, ny = (57, 51) if emission else (51, 61)
            table = grid.reshape(nx, ny, 3)
            # mapspc prints only four decimals for the axes.
            x = np.linspace(2390., 2418., nx)
            y = np.linspace(2239., 2244., ny) if emission else np.linspace(135., 190., ny)
            if (abs(table[:, :, 0]-x[:, None]).max() > 5.01e-5 or
                    abs(table[:, :, 1]-y).max() > 5.01e-5):
                raise ValueError(f'unexpected axes in {fn}')
            step = 4 if compact else 1
            item[tag] = dict(x=x[::step].tolist(), y=y[::step].tolist(),
                             intensity=table[::step, ::step, 2].tolist())
    return data


def check(data, xp=np):
    for name, item in data.items():
        ex, em, strength = [], [], []
        for block, core, donor, weights in item['poles']:
            ex.extend((np.array(item['energy'][block])-core)*ORCA_EV)
            em.extend([(donor-core)*ORCA_EV]*len(weights))
            strength.extend(weights)
        for tag in ('loss', 'emission'):
            ref = item[tag]
            x, y, intensity = (np.asarray(ref[k]) for k in ('x', 'y', 'intensity'))
            emission = tag == 'emission'
            profile = _gaussian_map(x, y, np.asarray(strength), np.asarray(ex),
                                    np.asarray(em), 2*np.sqrt(np.log(2.))*HALF,
                                    emission, 64, xp)
            if xp is not np:
                profile = profile.get()
            scattered = y if emission else x[:, None]-y
            errors = []
            for a, b in ((1, 3), (3, 1), (0, 0)):
                p = x[:, None]**a*scattered**b*profile
                errors.append(abs(p/p.max()-intensity/intensity.max()).max())
            print(f'{name} {tag} {intensity.size} points, normalized max errors '
                  f'ex*sc^3 {errors[0]:.4g}, ex^3*sc {errors[1]:.4g}, flat {errors[2]:.4g}')
            if not errors[0] < 2.e-6:
                raise ArithmeticError('unexpected Gaussian profile or photon factor')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--read', type=Path)
    source.add_argument('--record', type=Path)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    xp = np
    if args.gpu:
        import cupy as xp
    if args.record:
        data = read(args.record, True)
        check(data, xp)
        FILE.write_text(json.dumps(data, separators=(',', ':'))+'\n')
    else:
        check(read(args.read, False) if args.read else json.loads(FILE.read_text()), xp)
