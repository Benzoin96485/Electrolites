"""Checked numeric panels from ORCA 7 text property files."""

import re

import numpy as np


def read_array(block, tag, n, size):
    """Read a named n-by-size array, with one or more panels of column indices."""
    data = block.split('&'+tag+' ')
    if len(data) != 2:
        raise ValueError(f'expected one {tag} array')
    header, *lines = data[1].splitlines()
    dims = re.search(r'&Dim\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)', header)
    if dims is None or tuple(map(int, dims.groups())) != (n, size):
        raise ValueError(f'unexpected {tag} dimensions')
    lines = iter(lines)
    result = np.empty((n, size))
    first = 0
    while first < size:
        cols = [int(x) for x in next(lines, '').split()]
        if not cols or cols != list(range(first, first+len(cols))) or cols[-1] >= size:
            raise ValueError(f'invalid {tag} columns')
        if next(lines, 'missing').strip():
            raise ValueError(f'malformed {tag} array')
        for i in range(n):
            row = next(lines, '').split()
            if len(row) != len(cols)+1 or int(row[0]) != i:
                raise ValueError(f'invalid {tag} row')
            result[i, cols] = [float(v) for v in row[1:]]
        first += len(cols)
    if not np.isfinite(result).all():
        raise ValueError(f'nonfinite {tag} array')
    return result[:, 0] if size == 1 else result
