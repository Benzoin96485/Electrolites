"""Read an ORCA 7.0.0 AUTOCI DIIS snapshot for the two 6-31G controls.

Only the external calculation's numerical scratch files are read. The
reported block labels and array order are tested against the denominators
and the printed energy levels on every run. See docs/M5_CCSDTQ.md.
"""

import argparse
from itertools import combinations, permutations, product
import json
from math import comb, factorial, prod
from pathlib import Path
import re

import numpy as np

from benchmarks.ccsdtq_orca import CASES, molecule, orca_input


def _read(file, rows, dims):
    """Check the observed record length, type and all virtual dimensions."""
    header = np.array([87119, 2, len(dims), *dims], dtype='<i8')
    width = len(header) + prod(dims)
    if file.stat().st_size != rows * width * 8:
        raise ValueError(f'unexpected or incomplete numerical block {file}')
    arr = np.fromfile(file, dtype='<f8').reshape(rows, width)
    if not np.all(arr[:, : len(header)].view('<i8') == header):
        raise ValueError(f'unexpected array dimensions in {file}')
    values = arr[:, len(header) :]
    if not np.isfinite(values).all():
        raise ValueError(f'nonfinite values in {file}')
    return values.reshape(rows, *dims)


def _antisym(x, axes):
    if len(axes) < 2:
        return x
    y = np.zeros_like(x)
    for p in permutations(axes):
        order = np.arange(x.ndim)
        order[list(axes)] = p
        inversions = sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))
        y += (-1) ** inversions * x.transpose(order)
    return y / factorial(len(axes))


def _project(a, na):
    """Occupied rows are already packed. Antisymmetrize same-spin virtual slots."""
    return _antisym(
        _antisym(a, tuple(range(1, na + 1))),
        tuple(range(na + 1, a.ndim)),
    )


def _validate(work, name, text):
    """Cross-check the layout using inverse orbital-gap denominators."""
    if 'Program Version 7.0.0' not in text or 'UHF CCSDTQ Iterations' not in text:
        raise ValueError('requires the ORCA 7.0.0 UHF AUTOCI run')
    if not re.search(r'Maximum depth of DIIS extrapolation\s+\.\.\.\s+5\b', text):
        raise ValueError('requires the five-vector DIIS protocol')
    mol = molecule(name)
    nf = CASES[name][3]
    occ, vir = [], []
    for spin, n in zip(('UP', 'DOWN'), mol.nelec):
        rows = text.split('SPIN ' + spin + ' ORBITALS')[1].splitlines()[2 : 2 + mol.nao]
        e = [float(row.split()[2]) for row in rows]
        occ.append(e[nf:n])
        vir.append(e[n:])
    shift = float(
        re.search(r'Level shift for amplitude update\s+\.\.\.\s+([-\d.e+]+)', text, re.I)[1]
    )
    specs, errors = {}, {}
    for rank, first in ((3, 24), (4, 29)):
        for nb in range(rank + 1):
            na = rank - nb
            rows = comb(len(occ[0]), na) * comb(len(occ[1]), nb)
            if not rows:
                continue
            key = first + nb
            dims = (len(vir[0]),) * na + (len(vir[1]),) * nb
            specs[key] = rows, dims, na
            d = _read(work / f'calc_0_0_denom_{key}.tmp', rows, dims)
            # Each occupied tuple contributes a row offset. Resolve the
            # row order by sorting on a fixed virtual tuple.
            actual = 1 / d.reshape(rows, -1)
            actual = actual[np.argsort(actual[:, 0])]
            eo = np.sort(
                [
                    -sum(i) - sum(j)
                    for i, j in product(combinations(occ[0], na), combinations(occ[1], nb))
                ]
            )
            ev = np.array([sum(p) for p in product(*([vir[0]] * na + [vir[1]] * nb))])
            base = actual - eo[:, None] - shift
            error = float(np.max(abs(base - ev)))
            opposite = float(np.max(abs(base - ev.reshape(dims).ravel(order='F'))))
            # The printed orbital energies have six places after the decimal.
            if error > rank * 1e-6 + 1e-8:
                raise ValueError(f'cannot assign spin block {key}, inverse-gap error {error:g}')
            errors[str(key)] = dict(rows=rows, axes=dims, c_error=error, f_error=opposite)
    return specs, errors


def trajectory(text):
    """Return the printed correlation energy, its change and MaxResidual."""
    section = text.split('UHF CCSDTQ Iterations')[-1]
    matches = re.findall(
        r'^\s*(\d+)\s+(-[\d.]+)\s+([-\d.e+]+)\s+([-\d.e+]+)\s+[\d.]+\s*$', section, re.M | re.I
    )
    return {int(i): (float(e), float(de), float(r)) for i, e, de, r in matches}


def inspect(work, name, text):
    specs, errors = _validate(work, name, text)
    records = trajectory(text)
    result = []
    for slot in range(5):
        raw, physical = -1.0, 0.0
        for key, (rows, dims, na) in specs.items():
            a = _read(work / f'calc_0_0_SDIIS_{slot}_{key}.tmp', rows, dims)
            physical = max(physical, float(abs(_project(a, na)).max()))
            if abs(a).max() > raw:
                raw = float(abs(a).max())
                i = int(abs(a).argmax())
                row, *virt = map(int, np.unravel_index(i, a.shape))
                largest = dict(
                    block=key,
                    row=row,
                    virtual=virt,
                    flat=i,
                    signed_value=float(a.flat[i]),
                    repeated=len(set(virt[:na])) < na or len(set(virt[na:])) < len(virt) - na,
                )
        # Match by printed value as well as cyclic slot. Some iterations
        # have their maximum in singles or doubles, outside this reader.
        for iteration in sorted(records, reverse=True)[:5]:
            e, de, printed = records[iteration]
            if (iteration - 1) % 5 == slot and np.isclose(raw, printed, rtol=5.01e-6, atol=0):
                key = largest['block']
                rows, dims, na = specs[key]
                t = _read(work / f'calc_0_0_TDIIS_{slot}_{key}.tmp', rows, dims)
                pt = _project(t, na)
                result.append(
                    dict(
                        iteration=iteration,
                        slot=slot,
                        e_corr_printed=e,
                        delta_e=de,
                        printed=printed,
                        raw=raw,
                        projected=physical,
                        amplitude_max=float(abs(t).max()),
                        amplitude_defect=float(abs(t - pt).max()),
                        **largest,
                    )
                )
                break
    if not result:
        raise ValueError('no completed triples or quadruples maximum matches stdout')
    return dict(
        name=name,
        layout=errors,
        records=sorted(result, key=lambda x: x['iteration']),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['nh2_631g', 'water_631g'])
    parser.add_argument('--input', action='store_true', help='print the strict input only')
    parser.add_argument(
        '--trace', action='store_true', help='print the iteration table from stdout only'
    )
    parser.add_argument('--max-diis', type=int, choices=(5, 8), default=5)
    parser.add_argument('--work', type=Path, help='ORCA working directory with base name calc')
    parser.add_argument('--log', type=Path, help='ORCA stdout file, defaults to WORK/calc.out')
    args = parser.parse_args()
    inp = orca_input(args.name, strict=True, max_diis=args.max_diis)
    if args.input:
        print(inp, end='')
        return
    if args.work is None:
        parser.error('specify --work or --input')
    if (args.work / 'calc.inp').read_text() != inp:
        parser.error('use the matching strict input')
    log = args.log or args.work / 'calc.out'
    text = log.read_text()
    if args.trace:
        print(json.dumps(trajectory(text), indent=2))
    else:
        print(json.dumps(inspect(args.work, args.name, text), indent=2))


if __name__ == '__main__':
    main()
