"""Optional DRACO 1.0.0 data reader. No upstream source or tables are bundled.

Use ELECTROLITES_DRACO_DATA for a local release source archive or the unmodified
src/draco/data.f90 file. Only an explicit command-line request fetches data.
No code from the archive is imported, extracted to disk or executed.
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
from pyscf.data import nist

_URL = 'https://codeload.github.com/grimme-lab/DRACO/tar.gz/refs/tags/v1.0.0'
_ARCHIVE_SHA = '2b6b4ef0f4a497c5bddb782a538cdbeedd005848bce50f62237bdb345318282d'
_TABLE_SHA = '1856e6488e4d219f42ddf4a275cbc5b7af8687986be63c828858017ab9d55e6b'
_MEMBER = 'DRACO-1.0.0/src/draco/data.f90'
_LIMIT = 2**20


def archive_path():
    if os.getenv('ELECTROLITES_DRACO_DATA'):
        return Path(os.environ['ELECTROLITES_DRACO_DATA']).expanduser()
    return (Path(os.getenv('XDG_CACHE_HOME', '~/.cache')).expanduser()
            / 'electrolites' / 'DRACO-1.0.0.tar.gz')


@lru_cache(maxsize=2)
def _verified(raw):
    if sha256(raw).hexdigest() == _ARCHIVE_SHA:
        with tarfile.open(fileobj=BytesIO(raw), mode='r:gz') as tf:
            raw = tf.extractfile(_MEMBER).read(_LIMIT)
    if sha256(raw).hexdigest() != _TABLE_SHA:
        raise ValueError('expected the DRACO v1.0.0 source archive or src/draco/data.f90 '
                         f'(data file SHA256 {_TABLE_SHA})')
    return raw.decode('utf-8')


def _read(path):
    path = archive_path() if path is None else Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f'{path} unavailable. Set ELECTROLITES_DRACO_DATA or run '
                                'python -m electrolites.draco_data --download')
    with path.open('rb') as f:
        return _verified(f.read(_LIMIT))


def download(path=None):
    """Fetch the pinned source archive on explicit request. Keep existing files intact."""
    path = archive_path() if path is None else Path(path).expanduser()
    if path.exists():
        _read(path)
        return path
    with urlopen(_URL, timeout=30) as response:
        raw = response.read(_LIMIT)
    _verified(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Link a complete file without replacing a destination created concurrently.
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(raw)
        tmp.flush()
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            _read(path)
    return path


def _array(text, name):
    """Read one indexed real array. Element zero and placeholder radii stay undefined."""
    pattern = rf'\b{re.escape(name)}\((\d+)\)\s*=[^\[]*\[(.*?)\]'
    hit = re.search(pattern, text, re.S)
    if hit is None:
        raise ValueError(f'missing DRACO array {name}')
    data = re.sub(r'!.*', '', hit[2]).replace('&', '').replace('_wp', '')
    values = [v.strip() for v in data.split(',')]
    if len(values) != int(hit[1]):
        raise ValueError(f'incomplete DRACO array {name}')
    stub = {'smdstub', 'cpcmstub', 'cosmostub'}
    return np.array([np.nan] + [np.nan if v in stub else float(v) for v in values])


def parameters(model, water, path=None, charges='eeq'):
    """Return fresh element parameters and static radii in bohr for a named model."""
    if charges not in ('eeq', 'ceh'):
        raise ValueError('expected EEQ or CEH data')
    suffix = {'cpcm': 'CPCM', 'smd': 'SMD', 'cosmo': 'Cosmo'}[model]
    text = _read(path)
    table = _array(text, 'vanDerWaalsRad'+suffix)/nist.BOHR
    group = 'water' if water else 'other_solvents'

    def row(key):
        return _array(text, f'{charges}_{key}_{group}_{model}')

    a, b, k = (row(key) for key in ('prefac', 'expo', 'k'))
    params = {int(i): (a[i], b[i], k[i]) for i in np.flatnonzero(a[1:])+1}
    if not water:
        params[8] += (row('o_shift')[8],)
    return params, table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true',
                        help='obtain the optional GPL-3.0 upstream archive')
    args = parser.parse_args()
    if args.download:
        download()
    _read(None)
    print('Verified DRACO v1.0.0', archive_path())
