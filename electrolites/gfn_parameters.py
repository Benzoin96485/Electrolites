"""GFN1/2 parameters in dxtb shell order and ORCA 7 export conversion.

See docs/M6_GFN_PARAMETERS.md for round-trip controls. No Hamiltonian code is run
when reading the standard dxtb data files.
"""
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache
from importlib.util import find_spec
import json
from math import isfinite
from numbers import Real
from pathlib import Path

from .xtb import _integer


def _data_path():
    spec = find_spec('dxtb')
    if spec is None or not spec.origin:
        raise ImportError('install the optional dxtb package for GFN parameter and STO-nG data')
    return Path(spec.origin).parent/'_src'


@lru_cache(maxsize=2)
def _standard(gfn):
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    path = _data_path()/'param'/f'gfn{gfn}'/f'gfn{gfn}-xtb.toml'
    with path.open('rb') as stream:
        return tomllib.load(stream)


def _check_model(data, gfn):
    _integer('gfn', gfn, 1, 2)
    if not isinstance(data, dict) or not isinstance(data.get('element'), dict) or not data['element']:
        raise ValueError('expected GFN parameter data including element records')
    if data.get('meta', {}).get('name') != f'GFN{gfn}-xTB':
        raise ValueError(f'expected GFN{gfn}-xTB parameters')


def repair_orca7_export(data, gfn):
    """Convert a *fresh ORCA 7.0.0 WriteXTBParam export* to dxtb order.

    On atoms with shells ordered d,s,p some arrays in the JSON file
    use s,p,d indexing. Others follow the shell list. This is directional,
    not idempotent. Do not apply to standard or already repaired files.
    The input mapping is not modified.
    """
    _check_model(data, gfn)
    out = deepcopy(data)
    fields = ('refocc', 'shpoly', 'lgam') + (('kcn',) if gfn == 2 else ())
    for symbol, element in out['element'].items():
        angles = ''.join(label[-1] for label in element['shells'])
        if angles != 'dsp':
            continue
        for key in fields:
            values = element.get(key)
            if not isinstance(values, list) or len(values) != 3:
                raise ValueError(f'invalid {symbol} {key} in the ORCA parameter export')
            element[key] = [values[2], values[0], values[1]]
    return out


def _number(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


def _check_elements(data, gfn):
    for symbol, el in data['element'].items():
        if not isinstance(el, dict):
            raise ValueError(f'expected a record for {symbol}')
        labels = el.get('shells')
        if (not isinstance(labels, list) or not labels
                or any(not isinstance(s, str) or len(s) != 2 or s[0] not in '123456'
                       or s[1] not in 'spd' or int(s[0]) <= 'spd'.index(s[1]) for s in labels)):
            raise ValueError(f'invalid shells for {symbol}')
        for field in ('levels', 'slater', 'ngauss', 'refocc', 'kcn', 'shpoly', 'lgam'):
            arr = el.get(field)
            if not isinstance(arr, list) or len(arr) != len(labels) or not all(map(_number, arr)):
                raise ValueError(f'invalid {symbol} {field}')
        for field in ('gam', 'gam3', 'zeff', 'arep', 'en', 'xbond', 'dkernel',
                      'qkernel', 'mprad', 'mpvcn'):
            if not _number(el.get(field)):
                raise ValueError(f'invalid {symbol} {field}')
        if min(el['slater']+el['lgam']+[el['gam'], el['arep']]) <= 0:
            raise ValueError(f'nonpositive exponent or hardness for {symbol}')
        if any(type(k) is not int or not 1 <= k <= 6 for k in el['ngauss']):
            raise ValueError(f'invalid Gaussian counts for {symbol}')
        occupations = el['refocc']
        if (abs(sum(occupations)-round(sum(occupations))) > 1.e-8
                or any(not 0 <= v <= 2+4*'spd'.index(s[-1]) for s, v in zip(labels, occupations))):
            raise ValueError(f'inconsistent occupations for {symbol}, check the shell order '
                             'or use layout="orca7-export" on a fresh ORCA export')


def parameters(gfn=2, source=None, *, layout='dxtb'):
    """Return an independent parameter dictionary in declared shell order.

    With no source, read the standard dxtb TOML file. Otherwise supply
    a JSON path or a mapping. layout='orca7-export' explicitly converts
    ORCA's mixed ordering on transition metals before validation.
    """
    gfn = _integer('gfn', gfn, 1, 2)
    if layout not in ('dxtb', 'orca7-export'):
        raise ValueError('choose layout="dxtb" or "orca7-export"')
    if source is None:
        if layout != 'dxtb':
            raise ValueError('an ORCA export requires an explicit source')
        data = deepcopy(_standard(gfn))
    elif isinstance(source, Mapping):
        data = deepcopy(dict(source))
    else:
        data = json.loads(Path(source).read_text())
    _check_model(data, gfn)
    if layout == 'orca7-export':
        data = repair_orca7_export(data, gfn)
    _check_elements(data, gfn)
    return data


def write_parameters(path, gfn=2, source=None, *, layout='dxtb'):
    """Write a validated dxtb-order JSON file for ReadXTBParam."""
    data = parameters(gfn, source, layout=layout)
    Path(path).write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
