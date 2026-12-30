"""Follow-ups to the moving-charge tests, keeping the first two probe labels."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from . import cis_charge_control as bench
from .cis_charge_reference import classical, potential, reference

DATA = bench.DATA.with_name('cis_charge_invariance_orca7.json')


def ring(charge, radius=1.8, height=.9, phase=.37):
    """Hexagon normal to Li–H. Its alternating charges cancel on s,p products."""
    model = bench.CASES['lih']
    axis = model.molecule().atom_coords()[1]
    axis /= np.linalg.norm(axis)
    u = np.cross(axis, [0., 1., 0.])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    probes = []
    for j in range(6):
        angle = j*np.pi/3 + phase
        point = height*axis + radius*(np.cos(angle)*u+np.sin(angle)*v)
        probes.append(((-1)**j*charge, *np.round(point, 10)))
    return replace(model, probes=model.probes+tuple(probes))


CASES = {
    'h4': replace(bench.CASES['dimers'], basis='6-31g',
                  atoms='H -.72 0 0; H .69 .04 .01; H .07 .1 2.86; H 1.44 -.13 2.99'),
    'cation': replace(bench.CASES['cation'], basis='6-31g',
                      atoms='H 0 0 .06; H 1.67 .35 .15; H .62 1.52 .31'),
    'bentall': bench.CASES['bent'], 'benttight': bench.CASES['bent'],
    'lihall': bench.CASES['lih'], 'lihtight': bench.CASES['lih'],
    'ring': ring(.1), 'small': ring(.001), 'micro': ring(.00001), 'nano': ring(.0000001),
    'above': ring(.1, 1.6, 3.4, .12), 'wide': ring(.1, 4.2),
    'zero': ring(0.),
    'double': replace(ring(.001), probes=ring(.001).probes+ring(.001, 1.6, 3.4, .12).probes[2:]),
}
DISPLACED = ('nano', 'double')


def jobs():
    for tag, deck in bench.jobs(CASES):
        name, state, kind = tag.split('-', 2)
        if state == '0':
            continue
        if kind != 'freq':
            if len(CASES[name].probes) == 2:
                continue
            if kind != 'g0' and (name not in DISPLACED or int(kind.split('_')[1]) >= 6):
                continue
        if name in ('bentall', 'lihall'):
            n = {'bentall': 40, 'lihall': 18}[name]
            deck = deck.replace(' NRoots 4', f' NRoots {n}')
        if name.endswith('tight'):
            deck = deck.replace(' RTol 1.e-10', ' RTol 1.e-12').replace(' ETol 1.e-12', ' ETol 1.e-13')
        yield tag, deck


def collect(base):
    """Check the full calculations. Retain only the original two-probe block."""
    rows = {}
    centers = {}
    for tag, deck in jobs():
        name, state, kind = tag.split('-', 2)
        mol = CASES[name].molecule()
        values, vec, gap, it = bench._read(base/tag, deck, mol, int(state))
        row = rows.setdefault(name, {}).setdefault(state, {})
        if kind == 'freq':
            # Lower triangular packing puts the first 6x6 block first.
            row.update(freq=values[:22], cp_iteration=it, gap=round(gap, 6))
            centers[name, state] = vec
        else:
            overlap, mo = bench.overlaps(mol, centers[name, state], vec)
            if min(overlap, mo) < .99 or (kind == 'g0' and abs(values[0]-row['freq'][0]) > 1.e-9):
                raise ValueError(f'Unexpected root for {tag}')
            row['gap'] = min(row['gap'], round(gap, 6))
            row['overlap'] = min(row.get('overlap', 1.), overlap)
            row.setdefault('samples', []).append(values[:7])
    return rows


def compare(data, *, gpu=False):
    """Subtract only the additional classical terms between the two problems."""
    archive = json.loads(bench.DATA.read_text())
    base = {name: reference(bench.CASES[name], gpu=gpu) for name in bench.HOLDOUT}
    for name, model in CASES.items():
        parent = 'bent' if name.startswith('bent') else 'lih'
        mol = model.molecule()
        e, g, h = classical(mol, model.probes)
        e0, g0, h0 = classical(mol, model.probes[:2])
        hshift = h[:6, :6]-h0
        ring_norm = abs(potential(mol, model.probes[2:])[0]).max()
        exact = base[parent] if model == bench.CASES[parent] else reference(model, gpu=gpu)
        for state in (1, 2):
            r, row = exact[state], data[name][str(state)]
            observed = bench.matrix(row['freq'])
            delta = observed-r['hessian'][:6, :6]
            residual = delta-r['estimate'][:6, :6]
            w = r['domega'][:6]
            p = np.eye(6)-np.outer(w, w)/(w @ w)
            result = dict(name=name, state=state, cp_iteration=row['cp_iteration'],
                          delta=abs(delta).max(), orbital=abs(delta-r['orbital'][:6, :6]).max(),
                          remaining=abs(residual).max(), projected=abs(p @ residual @ p).max(),
                          energy_error=abs(row['freq'][0]-r['energy']))
            if name not in ('h4', 'cation'):
                old = archive[parent][str(state)]
                change = observed-bench.matrix(old['freq'])-hshift
                h0ref = base[parent][state]['hessian']
                i, j = np.unravel_index(abs(change).argmax(), change.shape)
                result.update(peak=[int(i), int(j)], freq_change=change[i, j],
                              analytic_change=abs(r['hessian'][:6, :6]-h0ref-hshift).max(),
                              energy_change=abs(row['freq'][0]-old['freq'][0]-e+e0))
                if len(model.probes) > 2:
                    dg = np.array(row['samples'][0][1:])-old['samples'][0][1:]
                    result.update(ring_norm=ring_norm,
                                  gradient_change=abs(dg-g[:6]+g0).max())
                if name in DISPLACED:
                    _, diag, fd = bench.differences(row['samples'])
                    _, _, old_fd = bench.differences(old['samples'])
                    result.update(gradient_fd=bench._errors(fd, h0ref+hshift),
                                  energy_fd=bench._errors(diag, np.diag(h0ref+hshift)),
                                  fd_change=abs(fd[-1]-old_fd[-1]-hshift).max())
            yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--audit', type=Path)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.write:
        bench.write(args.write, jobs())
        return
    data = json.loads(DATA.read_text())
    if args.audit:
        actual = collect(args.audit)
        for name, case in actual.items():
            for state, row in case.items():
                for field in row:
                    np.testing.assert_allclose(row[field], data[name][state][field], rtol=0, atol=1.e-8)
        data = actual
    for row in compare(data, gpu=args.gpu):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
