"""Reproduce the ORCA-only LR-CPCM singlet and triplet controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from .tda_hessian_orca import _probe_input


DATA = json.loads(Path(__file__).with_name('data').joinpath('tda_cpcm_orca7.json').read_text())


def groups():
    for surface, rows in DATA['cases'].items():
        for key, row in rows.items():
            yield surface, key, row, DATA['steps']
    for points, row in DATA['refinement'].items():
        yield points, 'hf-s1-False', row, [0, -.002, .002]


def inputs():
    for surface, key, row, steps in groups():
        name = f'{surface}/{key}'
        probe = dict(input=row['input'], axis=DATA['axis'])
        for i, step in enumerate(steps):
            yield f'{name}-{i}', _probe_input(probe, step) if step else row['input']
        if 'Freq' in row:
            # The refinement run printed the zero coordinate at full precision.
            inp = _probe_input(probe, 0.) if surface.isdigit() else row['input']
            yield name+'-freq', inp.replace(' EnGrad ', ' Freq ')
        if 'NumFreq' in row:
            inp = row['input'].replace(' EnGrad ', ' NumFreq ')
            yield name+'-num', inp.replace('%method', '%freq\n Increment 0.002\nend\n%method')


def probes():
    """Oxygen y curvature from independent displaced energies and gradients."""
    j = DATA['axis']
    for surface, key, row, steps in groups():
        e = dict(zip(steps, row['energies']))
        g = dict(zip(steps, row['gradients']))
        points = dict(zip(steps, row['points']))
        for h in steps:
            if h <= 0:
                continue
            r = dict(case=key, surface=surface, step=h, points=[points[k] for k in (-h, 0, h)],
                     energy_fd=((e[h]-e[0])+(e[-h]-e[0]))/h**2,
                     gradient_fd=(g[h][j]-g[-h][j])/(2*h))
            if 'Freq' in row:
                r['analytic'] = row['Freq']['hessian'][j][j]
            if 'NumFreq' in row and h == .002:
                r['numerical'] = row['NumFreq']['hessian'][j][j]
            yield r


def root_character(deck, output):
    """Check the requested spin sector in the four printed roots of an ORCA run."""
    if 'ORCA TERMINATED NORMALLY' not in output or 'Program Version 7.0.0' not in output:
        raise ValueError('expected a completed ORCA 7.0.0 calculation')
    mult = 3 if 'IRootMult Triplet' in deck else 1
    state = int(re.search(r' IRoot (\d+)', deck)[1])
    # ORCA numbers triplets after singlets. IRoot counts within a spin sector.
    roots = re.findall(r'^STATE\s+\d+:\s+E=\s+([\d.]+) au.*Mult '+str(mult)
                       + r'\s*\n\s*(\d+a) ->\s*(\d+a)\s*:\s*([\d.]+)', output, re.M)
    if len(roots) != 4:
        raise ValueError('expected four states with leading configurations in the requested spin sector')
    e, occ, vir, weight = roots[state-1]
    gap = min(abs(float(row[0])-float(e)) for i, row in enumerate(roots, 1) if i != state)
    return dict(root=('T' if mult == 3 else 'S')+str(state), gap=round(gap, 6),
                occ=occ, vir=vir, weight=float(weight), energy=float(e))


def audit(path):
    """Require all original decks, then read the root diagnostics from calc.out."""
    outputs = sorted(path.glob('*/*/calc.out'))
    decks = [out.with_suffix('.inp').read_text() for out in outputs]
    if Counter(decks) != Counter(value for _, value in inputs()):
        raise ValueError('expected the complete set of 156 original inputs and outputs')
    return [dict(folder=str(out.parent.relative_to(path)), **root_character(deck, out.read_text()))
            for out, deck in zip(outputs, decks)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', type=Path, help='export the exact inputs to a new directory')
    parser.add_argument('--audit', type=Path, help='check root character in a completed input tree')
    args = parser.parse_args()
    folder = args.write
    if folder is not None:
        folder.mkdir(parents=True)
        for tag, deck in inputs():
            target = folder/tag
            target.mkdir(parents=True)
            (target/'calc.inp').write_text(deck)
    for result in (probes() if args.audit is None else audit(args.audit)):
        print(json.dumps(result, allow_nan=False))
