"""Displaced-state checks with an AO-only response under a 64 MB solver budget."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.ndo_cis_grad import native_difference
from benchmarks.ndo_davidson import molecule
from electrolites.nddo import NDDO
from electrolites.znddo import ZNDDO

ARCHIVE = Path(__file__).with_name('data')/'ndo_zvector.json'
CASES = {'znddo24': {}, 'znddo24t': dict(singlet=False, frozen=2, nvir=6), 'pm3p20': {}}


def check(name, backend='cpu'):
    if name == 'pm3p20':
        mf = NDDO(molecule(20, True), 'PM3', backend=backend)
    else:
        mf = ZNDDO(molecule(24, False), 'ZNDDO/1', backend=backend)
    mf.conv_tol_grad, mf.conv_tol, mf.max_cycle = 1e-11, 1e-13, 300
    mf.max_memory = 64.
    mf.kernel()
    try:
        mf.stability()
    except MemoryError:
        pass
    else:
        raise AssertionError('expected a dense response beyond this budget')

    opts = CASES[name]
    g = mf.cis_gradient(1, solver='davidson', **opts)
    info = g.diagnostics
    row = dict(total=g.e_tot, excitation=g.e_exc, gap=g.root_gap, spin=mf.spin_square()[0],
               internal=g.curvature, breaking=g.spin_breaking_curvature,
               singles=info.cis.dimension, rotations=info.internal.dimension,
               iterations=info.cg_iterations, residual=g.response_residual,
               estimate_MB=info.internal.workspace_mb)
    for power, step in enumerate((1e-3, 5e-4)):
        direction, fd = native_difference(mf, 1, solver='davidson', step=step, **opts)
        analytic = float(np.sum(g.gradient*direction))
        if not np.isfinite(fd) or abs(analytic-fd) > 1e-7:
            raise AssertionError(f'{name} gradient {analytic} differs from {fd} at step {step}')
        row['analytic'] = analytic
        row[f'fd_{power}'] = float(fd)
    print(name, row, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    parser.add_argument('--case', action='append', choices=CASES)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    data = {name: check(name, args.backend) for name in args.case or CASES}
    if args.save:
        args.save.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    else:
        ref = json.loads(ARCHIVE.read_text())
        for name, row in data.items():
            for key in ('total', 'excitation', 'gap', 'spin', 'internal', 'breaking', 'analytic'):
                if row[key] is not None:
                    np.testing.assert_allclose(row[key], ref[name][key], rtol=0, atol=1e-7)


if __name__ == '__main__':
    main()
