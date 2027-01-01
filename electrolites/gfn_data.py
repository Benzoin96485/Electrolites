"""Optional data for native spGFN, ALPB and CEH, from the tblite 0.8.0 sdist.

Use 'python -m electrolites.gfn_data --download' once, or set
ELECTROLITES_TBLITE_DATA to the verified PyPI source archive. No data
is downloaded by a calculation and no archived code is executed.
"""
import argparse
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np

_NAME = 'tblite-0.8.0.tar.gz'
_SHA256 = 'cb6c90ccb14e9ad970bde7f57b49ab8558ac42996614bc703423f95abe2a7339'
_URL = ('https://files.pythonhosted.org/packages/4e/84/'
        '7ba0b54da861b7bc3872a6af99a30be9178a1836fe060105144ede90bd2c/'+_NAME)
_ROOT = 'tblite-0.8.0/subprojects/tblite/'


def archive_path():
    if 'ELECTROLITES_TBLITE_DATA' in os.environ:
        return Path(os.environ['ELECTROLITES_TBLITE_DATA']).expanduser()
    cache = Path(os.environ.get('XDG_CACHE_HOME', '~/.cache')).expanduser()
    return cache/'electrolites'/_NAME


def _verified(raw):
    if sha256(raw).hexdigest() != _SHA256:
        raise ValueError(f'expected the original PyPI {_NAME} archive, SHA256 {_SHA256}')
    return raw


def download(path=None):
    """Explicitly install the pinned archive in a local cache."""
    dest = archive_path() if path is None else Path(path)
    if dest.exists():
        _verified(dest.read_bytes())
        return dest
    with urlopen(_URL, timeout=45) as response:
        payload = _verified(response.read(4_100_000))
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
        raise FileNotFoundError(f'optional spGFN/ALPB/CEH data missing at {path}, '
                                'run python -m electrolites.gfn_data --download')
    out = {}
    with tarfile.open(fileobj=BytesIO(_verified(path.read_bytes())), mode='r:gz') as tar:
        for member in tar:
            name = member.name.removeprefix(_ROOT)
            if member.isfile() and (
                    name in ('src/tblite/data/spin.f90', 'src/tblite/basis/slater.f90',
                             'src/tblite/ceh/ceh.f90',
                             'src/tblite/solvation/data.f90', 'src/tblite/solvation/cm5.f90')
                    or '/param_alpb_' in name and name.endswith('.fh')):
                out[name] = tar.extractfile(member).read().decode('utf8')
    return out


def _numbers(text):
    values = re.findall(r'([-+]?\d+(?:\.\d*)?(?:[Ee][-+]?\d+)?)_wp', text)
    return np.array(values, dtype=float)


def spin_constants():
    """Symmetric s,p,d spin coupling for Z=1..86 in Hartree."""
    s = _tables(archive_path())['src/tblite/data/spin.f90']
    values = _numbers(s.partition('spin_constants(6, 86)')[2].partition('contains')[0])
    return values.reshape(86, 6)[:, [[0, 1, 3], [1, 2, 4], [3, 4, 5]]]


def shared_expansion(n, ang):
    """Unit-zeta STO-6G shared 4sp/5sp data used by tblite's GFN1."""
    s = _tables(archive_path())['src/tblite/basis/slater.f90']

    def row(label):
        block = s.partition(label+'(6, 4:5)')[2].partition('shape('+label)[0]
        return _numbers(block).reshape(2, 6)[n-4]

    return row('pCoeff6sp_'+'sp'[ang]), row('pAlpha6sp')


SOLVENTS = ('acetone', 'acetonitrile', 'aniline', 'benzaldehyde', 'benzene',
            'ch2cl2', 'chcl3', 'cs2', 'dioxane', 'dmf', 'dmso', 'ethanol',
            'ether', 'ethylacetate', 'furane', 'hexadecane', 'hexane', 'methanol',
            'nitromethane', 'octanol', 'phenol', 'thf', 'toluene', 'water', 'woctanol')

_ALIASES = dict(h2o='water', dichloromethane='ch2cl2', dichlormethane='ch2cl2', dcm='ch2cl2',
                methylenechloride='ch2cl2', chloroform='chcl3', carbondisulfide='cs2',
                dimethylformamide='dmf', dimethylsulfoxide='dmso', diethylether='ether',
                furan='furane', tetrahydrofuran='thf', nhexane='hexane', nhexan='hexane',
                mecn='acetonitrile', ch3cn='acetonitrile', meno2='nitromethane',
                wetoctanol='woctanol', **{'n-hexane': 'hexane', 'n-hexan': 'hexane',
                '1,4-dioxane': 'dioxane', '1-octanol': 'octanol', 'octanol(wet)': 'woctanol',
                'n,n-dimethylformamide': 'dmf', 'n-hexadecane': 'hexadecane'})


def alpb_name(solvent):
    """Resolve names only for the native ALPB parameter tables."""
    if isinstance(solvent, str):
        key = solvent.lower().replace(' ', '')
        solvent = _ALIASES.get(key, key)
    if not isinstance(solvent, str) or solvent not in SOLVENTS:
        raise ValueError(f'unrecognized ALPB solvent {solvent!r}, choose from {SOLVENTS}')
    return solvent


def alpb_parameters(gfn, solvent):
    """Return GFN-specific ALPB, cavity, shift, radius and CM5 data."""
    if isinstance(gfn, bool) or gfn not in (1, 2):
        raise ValueError('ALPB parameters require GFN1 or GFN2')
    gfn = int(gfn)
    solvent = alpb_name(solvent)
    base = 'src/tblite/solvation/'
    tables = _tables(archive_path())
    records = {}
    for part, size in [('alpb', 97), ('cds', 189), ('shift', 3)]:
        table = tables[f'{base}data/{part}/param_alpb_{solvent}.fh']
        block = table.partition(f':: gfn{gfn}_alpb_{solvent} ')[2].split('type(')[0]
        records[part] = _numbers(block).reshape(size)
    rad = tables[base+'data.f90'].partition(':: vdw_rad_d3(1:94)')[2].partition(']')[0]
    records['radii'] = _numbers(rad).reshape(94)
    if gfn == 1:
        cm5 = tables[base+'cm5.f90'].partition(':: cm5_a0(max_elements)')[2].partition(']')[0]
        records['cm5'] = _numbers(cm5)[:86].reshape(86)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='fetch the 4 MB PyPI archive')
    args = parser.parse_args()
    if args.download:
        download()
    spin_constants()
    print(f'Checked {archive_path()} ({_SHA256})')


if __name__ == '__main__':
    main()
