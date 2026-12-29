"""Resolve the class differences of the H13 AC0 magnetic-property examples.

    python -m benchmarks.cas_magnetic_ac0
    python -m benchmarks.cas_magnetic_ac0 --slopes

The optional dense zero-coupling derivative requires several GB for H2CN.
"""
import argparse
import json
from unittest.mock import patch

import numpy as np

from benchmarks.ac0 import cut_square_root
from benchmarks.cas_magnetic import DATA, reference
from electrolites import ac0


def classes(name):
    """Recompute all eight classes for each archived spin-free state."""
    ref = reference(name)
    archive = json.loads((DATA / 'cas_magnetic_orca7.json').read_text())[name]['ac0']
    k = 0
    for sector in ref.sectors:
        mc = ref.solver(sector)
        for i, row in enumerate(ac0.spectrum(mc)['states']):
            old = archive['classes'][k]
            if abs(sum(old.values()) - archive['e_corr'][k]) > 5e-12:
                raise ValueError(f'inconsistent ORCA classes for {name}, root {k}')
            delta = {x: val - old[x] for x, val in row['classes'].items()}
            yield mc, i, row, old, delta
            k += 1


def indefinite_control(mc, root, old):
    """Try clipping A+ before the square root, then test the original equations."""
    control = {}
    original = ac0._solve_erpa

    def diagnostic(ap, am, unstable):
        clipped = cut_square_root(ap, am, unstable)
        for label, (w, x, y) in [('direct', original(ap, am, unstable)), ('clipped', clipped)]:
            residual = max(np.max(abs(ap @ x - y*w)), np.max(abs(am @ y - x*w)))
            control[label] = (w, residual)
        control['spectrum'] = np.linalg.eigvalsh(ap)
        return clipped

    # Use the benchmark-only solver just for this one excited state.
    with patch.object(ac0, '_solve_erpa', diagnostic):
        trial = ac0.analyze(mc, root=root)
    control['delta'] = {k: val - old[k] for k, val in trial['classes'].items()}
    return control


def slopes(mc, root, omit_active=False):
    """Richardson-extrapolated W'(0)/2 from complete orbital-space ERPA."""
    w = ac0.CouplingIntegrand(mc, root=root, max_orbitals=76)
    if omit_active:
        # CH2's upper singlet has one negative and no positive active mode.
        # Removing that pair implements the positive-only AC0 comparison.
        w.pairs = [(i, j) for i, j in w.pairs if w.group[i] != w.group[j]]
        w.c0 = w._trace(0.)
    h = np.array([.01, .005, .0025])
    half_slope = np.array([(w(x)-w(-x))/(4*x) for x in h])
    return (4*half_slope[1:] - half_slope[:-1])/3


def main(dense=False):
    for name in ('ch2', 'h2cn'):
        for mc, i, row, old, delta in classes(name):
            print(name, 'S', mc.spin_s, 'root', i, 'active modes', len(row['active_excitations']),
                  'V0_ia', row['classes']['V0_ia'], 'ORCA', old['V0_ia'],
                  'max other class error', max(abs(x) for k, x in delta.items() if k != 'V0_ia'),
                  flush=True)
            if row['unstable_excitations']:
                print('unstable modes', row['unstable_excitations'], 'errors', delta)
                control = indefinite_control(mc, i, old)
                print('A+ eigenvalues', control['spectrum'])
                for label in ('direct', 'clipped'):
                    print(label, 'frequencies, residual', control[label])
                print('max clipped class error', max(map(abs, control['delta'].values())))
            if dense and len(row['active_excitations']) == 0:
                omit = len(row['omitted_excitations']) > 0
                x = slopes(mc, i, omit)
                print('half-slopes', x, 'minus AC0', x-row['correlation'],
                      'omit active', omit, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slopes', action='store_true')
    main(parser.parse_args().slopes)
