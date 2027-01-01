"""Parameter reader for native GFN0-xTB and xTB COSMO.

Set ELECTROLITES_GFN0_DATA to the unmodified xTB v6.8.0 source archive
or use python -m electrolites.gfn0_data --download once. Only numeric
tables are read. Calculations never download data or run archived code.
"""
import argparse
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from numbers import Real
import os
from pathlib import Path
import re
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
from pyscf.data.elements import ELEMENTS

from .gfn_data import _numbers, alpb_name

_URL = 'https://codeload.github.com/grimme-lab/xtb/tar.gz/refs/tags/v6.8.0'
_SHA256 = '73e3dc7d88b58309f35e7f3eab069cc3999a4211acd2ed98d768ffbd41c5acdf'
_PREFIX = 'xtb-6.8.0/'
_BOHR = .529177210904492434
_FILES = ('src/xtb/gfn0.f90', 'src/xtb/gfn2.f90', 'src/disp/encharges.f90',
          'src/approxrab.f90', 'src/param/atomicrad.f90', 'src/param/covalentradd3.f90',
          'src/param/paulingen.f90', 'src/param/vdwradd3.f90', 'src/param/vdwradcosmo.f90',
          'include/param_cosmo.fh', 'include/param_cosmo_inf.fh')


def archive_path():
    if 'ELECTROLITES_GFN0_DATA' in os.environ:
        return Path(os.environ['ELECTROLITES_GFN0_DATA']).expanduser()
    cache = Path(os.environ.get('XDG_CACHE_HOME', '~/.cache')).expanduser()
    return cache/'electrolites'/'xtb-6.8.0.tar.gz'


def _verified(raw):
    if sha256(raw).hexdigest() != _SHA256:
        raise ValueError(f'expected xTB v6.8.0 parameter archive, SHA256 {_SHA256}')
    return raw


def download(path=None):
    """Install the verified archive without modifying other files."""
    dest = archive_path() if path is None else Path(path)
    if dest.exists():
        _verified(dest.read_bytes())
        return dest
    with urlopen(_URL, timeout=45) as response:
        payload = _verified(response.read(2_500_000))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp.write(payload)
    try:
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    return dest


@lru_cache(maxsize=1)
def _tables(path):
    if not path.is_file():
        raise FileNotFoundError(f'xTB parameter archive missing at {path}, '
                                'run python -m electrolites.gfn0_data --download')
    out = {}
    with tarfile.open(fileobj=BytesIO(_verified(path.read_bytes())), mode='r:gz') as tar:
        for member in tar:
            name = member.name.removeprefix(_PREFIX)
            if member.isfile() and (name in _FILES or name.startswith('include/param_alpb_')):
                text = tar.extractfile(member).read().decode('utf8')
                out[name] = re.sub(r'!.*', '', text)
    return out


def _array(text, label, *shape, integer=False):
    data = text.partition(':: '+label+'(')[2].partition('[')[2].partition(']')[0]
    if integer:
        return np.array(re.findall(r'\d+', data), dtype=int).reshape(shape)
    return _numbers(data).reshape(shape)


def _bond(text, label):
    block = re.search(r'\bdata\s+'+label+r'\s*/(.*?)/', text, re.I | re.S)[1]
    return np.array(re.findall(r'[-+]?\d+\.\d+', block), dtype=float)


def _primitives(z, n, ell, diffuse):
    if z <= 2:
        return 2 if diffuse else 3
    if n > 5 and ell < 2:
        return 6
    return 3 if ell == 1 else 4


@lru_cache(maxsize=1)
def _parameters(path):
    source = _tables(path)
    tb = source['src/xtb/gfn0.f90']
    ref = _array(source['src/xtb/gfn2.f90'], 'referenceOcc', 86, 3)
    ns = _array(tb, 'nShell', 86, integer=True)
    principal = _array(tb, 'principalQuantumNumber', 86, 3, integer=True)
    angular = _array(tb, 'angShell', 86, 3, integer=True)
    levels = _array(tb, 'selfEnergy', 86, 3)
    slater = _array(tb, 'slaterExponent', 86, 3)
    radial = _array(tb, 'shellPoly', 86, 4)
    kcn = _array(tb, 'kCN', 86, 3)
    kq = _array(tb, 'kQShell', 86, 4)
    table = {}
    for i, size in enumerate(ns):
        n, ell = principal[i, :size], angular[i, :size]
        diffuse = [a in ell[:j] for j, a in enumerate(ell)]
        table[ELEMENTS[i+1]] = {
            'shells': [str(b)+'spd'[a] for b, a in zip(n, ell)],
            'slater': slater[i, :size].tolist(),
            'ngauss': [_primitives(i+1, b, a, d) for b, a, d in zip(n, ell, diffuse)],
            'refocc': np.where(diffuse, 0., ref[i, ell]).tolist(),
            'levels': levels[i, :size].tolist(), 'kcn': kcn[i, ell].tolist(),
            'kq': kq[i, ell].tolist(), 'shpoly': (.01*radial[i, ell]).tolist(),
            'diffuse': diffuse,
        }
    atomic = {key: _array(tb, key, 86) for key in (
        'repAlpha', 'repZeff', 'electronegativity', 'kQAtom',
        'eeqChi', 'eeqGam', 'eeqkCN', 'eeqAlp')}
    for name in ('chi', 'gam', 'kcn', 'alp'):
        atomic['d4_'+name] = _array(source['src/disp/encharges.f90'], name, 86)
    for name in ('atomicRad', 'paulingEN', 'covalentRadD3'):
        values = _array(source[f'src/param/{name.lower()}.f90'], name, 118)
        atomic[name] = values[:86]
    atomic['atomicRad'] /= _BOHR
    atomic['covalentRadD3'] *= 4/(3*_BOHR)
    bond = source['src/approxrab.f90']
    for label in ('r0', 'en', 'cnfak'):
        atomic['bond_'+label] = _bond(bond, label)[:86]
    for key, values in atomic.items():
        for row, val in zip(table.values(), values):
            row[key] = float(val)
    # The short-range correction applies only to heteroatomic B..F pairs.
    return table, _bond(bond, 'p').reshape(2, 4)[:, 1].tolist()


def parameters():
    """Element records and second-period bond-length coefficients."""
    return deepcopy(_parameters(archive_path()))


def _named_alpb(source, name, gfn):
    level = 'ff' if gfn == 0 else str(int(gfn))
    text = source[f'include/param_alpb_{name}.fh']
    block = text.partition(f':: gfn{level}_alpb_{name} ')[2].partition('type(')[0]
    return _numbers(block).reshape(8+3*94)


def solvent_parameters(name):
    """GFN-FF/ALPB tables selected by xTB v6.8.0 for GFN0."""
    name = alpb_name(name)
    source = _tables(archive_path())
    values = _named_alpb(source, name, 0)
    eps, mass, density, scale, probe, shift, offset, _ = values[:8]
    tension, screen, hbond = values[8:].reshape(3, 94)
    rad = _array(source['src/param/vdwradd3.f90'], 'vanDerWaalsRadD3', 94)
    return {'alpb': np.r_[eps, scale, offset, screen], 'cds': np.r_[probe, tension, hbond],
            'radii': rad, 'shift': (mass, density, shift)}


def xtb_cosmo_name(solvent):
    """Validate the xTB --cosmo operand independently of ALPB."""
    if isinstance(solvent, Real):
        if isinstance(solvent, bool) or not np.isfinite(solvent) or solvent <= 1.:
            raise ValueError('the dielectric constant must be finite and exceed one')
        return float(solvent)
    if isinstance(solvent, str) and solvent.lower() in ('inf', 'infinity'):
        return 'infinity'
    return alpb_name(solvent)


def xtb_cosmo_parameters(solvent, *, gfn=0):
    """Parameters of xTB 6.8.0 --cosmo for Born (GFN0) or ddCOSMO (GFN1/2).

    Named solvents keep the level-specific dielectric, mass, density and
    surface-tension vector. Numeric permittivity uses the generic
    COSMO vector. The literal infinity selects its own table.
    """
    if isinstance(gfn, bool) or gfn not in (0, 1, 2):
        raise ValueError('expected GFN0, GFN1 or GFN2')
    solvent = xtb_cosmo_name(solvent)
    source = _tables(archive_path())
    suffix = '_inf' if solvent == 'infinity' else ''
    values = _numbers(source[f'include/param_cosmo{suffix}.fh']).reshape(8+3*94)
    _, mass, density, scale, probe, shift, offset, _ = values[:8]
    tension, screen, hbond = values[8:].reshape(3, 94)
    if suffix:
        eps = np.inf
    elif isinstance(solvent, float):
        eps = solvent
    else:
        named = _named_alpb(source, solvent, gfn)
        eps, mass, density = named[:3]
        tension = named[8:8+94]
    rad = source['src/param/vdwradcosmo.f90']
    fallback = re.search(r'cosmostub\s*=\s*([\d.]+_wp)', rad)[1]
    radii = _array(rad.replace('cosmostub', fallback), 'vanDerWaalsRadCosmo', 94)
    return {'alpb': np.r_[eps, scale, offset, screen], 'cds': np.r_[probe, tension, hbond],
            'radii': radii*screen, 'shift': (mass, density, shift)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='fetch the 2 MB xTB archive')
    args = parser.parse_args()
    if args.download:
        download()
    parameters()
    solvent_parameters('water')
    print(f'Checked {archive_path()} ({_SHA256})')


if __name__ == '__main__':
    main()
