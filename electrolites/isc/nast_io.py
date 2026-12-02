"""The NAST program's files: its namelist input, which SPINKS also writes
(``NAST_zpe0_*.inp``), and its tabulated outputs.

NAST (https://github.com/svarganov/NAST, MIT licence) is the reference the
kinetics here are checked against; these helpers let a test run it on the
same data and read its results back.
"""
import re

import numpy as np

_GROUP = re.compile(r'&(\w+)(.*?)(?:&end|/)', re.S | re.I)
_KEY = re.compile(r'(\w+)\s*=', re.S)
# Fortran drops the E of a three-digit exponent: 1.2-252 means 1.2E-252
_FORTRAN_EXP = re.compile(r'(?<=\d)([+-]\d{3})$')


def _value(text):
    items = [t for t in re.split(r'[,\s]+', text.strip()) if t]
    out = []
    for t in items:
        low = t.lower()
        if low in ('.true.', 't', 'true'):
            out.append(True)
        elif low in ('.false.', 'f', 'false'):
            out.append(False)
        elif re.fullmatch(r'[-+]?\d+', t):
            out.append(int(t))          # NAST's integers must stay integers
        else:
            try:
                out.append(float(t.replace('d', 'e').replace('D', 'e')))
            except ValueError:
                out.append(t.strip('\'"'))
    if len(out) == 1:
        return out[0]
    return out


def read_input(path_or_text):
    """Parse a NAST input into ``{group: {key: value}}``, group and key names
    lower-cased, lists for multi-valued keys."""
    text = path_or_text
    if '\n' not in text and '&' not in text:
        with open(text) as f:
            text = f.read()
    text = re.sub(r'!.*', '', text)
    groups = {}
    for gm in _GROUP.finditer(text):
        body = gm.group(2)
        keys = list(_KEY.finditer(body))
        vals = {}
        for k, km in enumerate(keys):
            end = keys[k + 1].start() if k + 1 < len(keys) else len(body)
            vals[km.group(1).lower()] = _value(body[km.end():end])
        groups[gm.group(1).lower()] = vals
    return groups


def _fmt(v):
    if isinstance(v, bool):
        return '.true.' if v else '.false.'
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, str):
        return v
    vals = [_fmt(x) for x in v]
    lines = [', '.join(vals[i:i + 8]) for i in range(0, len(vals), 8)]
    return (',\n' + ' ' * 7).join(lines)


def write_input(path, groups):
    """Write ``{group: {key: value}}`` as a NAST input (group order kept)."""
    out = []
    for name, vals in groups.items():
        out.append(f'&{name}')
        for k, v in vals.items():
            out.append(f'{k} = {_fmt(v)}')
        out.append('&end\n')
    with open(path, 'w') as f:
        f.write('\n'.join(out))


def fortran_float(token):
    token = token.strip()
    return float(_FORTRAN_EXP.sub(r'E\1', token))


def read_table(path, skip=None):
    """A NAST output table (``energy_rates.out``, ``dos_*.out``, ...) as a
    2-D array; header lines are the ones that do not start with a number."""
    rows = []
    with open(path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            try:
                rows.append([fortran_float(p) for p in parts])
            except ValueError:
                continue
    return np.array(rows)


def read_canonical_rates(path):
    """The k(T) table of ``nast.out``: columns T, k_LZ, k_WC."""
    rows, on = [], False
    with open(path) as f:
        for line in f:
            if 'Canonical rate constant' in line:
                on = True
                continue
            if not on:
                continue
            parts = line.split()
            if not parts:
                if rows:
                    break
                continue
            try:
                rows.append([fortran_float(p) for p in parts[:3]])
            except ValueError:
                if rows:
                    break
    return np.array(rows)
