"""Rotate a counterpoise ligand and return every density to a common frame."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from pyscf import dft, gto

from benchmarks.eda_ghost_grid import density, electrostatic, spin
from benchmarks.eda_multifragment import molecule
from electrolites.eda_nocv import _ghosted_mol

LEBEDEV = {3: 194, 4: 302, 5: 434, 6: 590, 7: 770}
TURN = np.array([[.8, 0., .6], [.36, .8, -.48], [-.48, .6, .64]])
ROTATIONS = {'base': np.eye(3), 'plus': TURN, 'minus': TURN.T}


def rotated_input(folder, label, angular):
    f = folder/'refine'/'three-PBE0-1'/'calc_frag2.inp'
    method, coords = f.read_text().split('    *xyz 0 1\n')
    lines = coords.splitlines()
    p = molecule('three').atom_coords(unit='Angstrom') @ ROTATIONS[label].T
    for i, xyz in enumerate(p):
        lines[i] = lines[i].split(')')[0]+') '+' '.join(f'{x:.10f}' for x in xyz)
    return (method.replace('AngularGrid 7', f'AngularGrid {angular}')+'    *xyz 0 1\n'
            +'\n'.join(lines)+'\n')


def turns():
    for a in (4, 5, 6, 7):
        for lab in ROTATIONS:
            if lab == 'minus' and a != 7:
                continue
            yield lab, a


def write_turns(folder):
    for lab, a in turns():
        path = folder/'orientations'/f'{lab}-{a}'
        path.mkdir(parents=True)
        (path/'calc.inp').write_text(rotated_input(folder, lab, a))

def rotated(m, label):
    turn = ROTATIONS[label]
    mm = m.set_geom_(m.atom_coords()@turn.T, unit='Bohr', inplace=False)
    # Determine the map from the metric instead of relying on an active
    # versus passive convention for the Euler angles in PySCF.
    u = gto.mole.ao_rotation_matrix(m, turn)
    before, after = [k.intor_symmetric('int1e_ovlp') for k in (m, mm)]
    if np.max(abs(u@before@u.T-after)) > 1.e-10:
        u = u.T
    np.testing.assert_allclose(u @ before @ u.T, after, rtol=0., atol=1.e-10)
    return _ghosted_mol(mm, list(range(1, m.natm)), 0, 0), u


def native(folder, lab, a, ghost, exporter):
    path = folder/'orientations'/f'{lab}-{a}'
    if (path/'calc.inp').read_text() != rotated_input(folder, lab, a):
        raise ValueError(f'{path}: changed rotation')
    out = (path/'calc.out').read_text()
    if ('ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out
            or (path/'status').read_text().strip() != '0'
            or f'{a} (Lebedev-{LEBEDEV[a]})' not in out):
        raise ValueError(f'{path}: incomplete or unexpected angular setting')
    if exporter:
        (path/'calc.json.conf').write_text(json.dumps(spin.CONFIG))
        subprocess.run([str(exporter.resolve()), 'calc.gbw'], cwd=path,
                       stdout=subprocess.DEVNULL, check=True)
    return density(ghost, path/'calc.json')


def solve(g, d0, points, ligand=None):
    f = dft.RKS(g, xc='PBE0')
    f.conv_tol, f.conv_tol_grad, f.direct_scf_tol = 1.e-12, 1.e-8, 1.e-14
    f.grids.level = 6
    f.grids.prune = None
    f.grids.atom_grid = {'Li': (168, points)}
    if ligand is not None:
        f.grids.atom_grid['default'] = (168, ligand)
    f.small_rho_cutoff = 0.
    f.kernel(dm0=d0)
    if not f.converged:
        raise RuntimeError('unconverged rotated ligand')
    return f.make_rdm1()


def audit(folder, exporter, labels, grids, points, match):
    m = molecule('three')
    frag = [_ghosted_mol(m, [0], m.charge, 0),
            _ghosted_mol(m, list(range(1, m.natm)), 0, 0)]
    root = folder/'refine'/'three-PBE0-1'
    dm = [density(k, root/f'calc_frag{i+1}.json') for i, k in enumerate(frag)]
    base = electrostatic(m, frag, dm)

    def shift(x):
        return electrostatic(m, frag, [dm[0], x])-base

    for lab in labels:
        ghost, u = rotated(m, lab)
        d0 = u @ dm[1] @ u.T
        for label, a in turns():
            if label != lab or a not in grids:
                continue
            x = u.T @ native(folder, lab, a, ghost, exporter) @ u
            row = dict(label=lab, angular=a, reference=shift(x))
            if match:
                for tag, tier in [('nominal', a), ('reduced', a-1)]:
                    y = u.T @ solve(ghost, d0, LEBEDEV[tier], LEBEDEV[a]) @ u
                    row[tag] = dict(shift=shift(y), density=np.max(abs(y-x)))
            yield row
        for n in points:
            y = u.T @ solve(ghost, d0, n) @ u
            yield dict(label=lab, points=n, shift=shift(y))


ARCHIVE = Path(__file__).with_name('data')/'eda_ghost_angles.json'


def diagnostics(rows):
    """Recompute errors from the two fixed hypotheses, without fitting scales."""
    trials = [r for r in rows if 'angular' in r]
    fine = [r for r in rows if 'points' in r]
    expected = set(turns())
    dense = {(k, n) for k in ROTATIONS for n in (590, 770, 4334)}
    if (len(rows) != len(expected)+len(dense) or len(trials) != len(expected)
            or {(r['label'], r['angular']) for r in trials} != expected
            or {(r['label'], r['points']) for r in fine} != dense):
        raise ValueError('incomplete orientation controls')
    out = {}
    for model in ('nominal', 'reduced'):
        delta, defects = [], []
        for r in trials:
            delta.append(r[model]['shift']-r['reference'])
            defects.append(r[model]['density'])
        if not np.isfinite([delta, defects]).all() or min(defects) < 0.:
            raise ValueError('invalid angular comparison')
        out[model] = dict(rms=float(np.sqrt(np.mean(np.square(delta)))),
                          maximum=float(np.max(np.abs(delta))), density=max(defects))
    for n in (590, 770, 4334):
        values = [r['shift'] for r in fine if r['points'] == n]
        if not np.isfinite(values).all():
            raise ValueError('invalid angular limit')
        out[str(n)] = dict(spread=float(np.ptp(values)), mean=float(np.mean(values)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--exporter', type=Path)
    parser.add_argument('--label', nargs='+', choices=ROTATIONS, default=list(ROTATIONS))
    parser.add_argument('--grid', type=int, nargs='+', choices=range(4, 8), default=range(4, 8))
    parser.add_argument('--points', type=int, nargs='+', default=[])
    parser.add_argument('--match', action='store_true')
    p = parser.parse_args()
    if not p.folder:
        if p.write or p.exporter or p.points or p.match or p.archive:
            parser.error('supply --folder for new measurements')
        print(json.dumps(diagnostics(json.loads(ARCHIVE.read_text())), allow_nan=False))
        return
    if p.write:
        return write_turns(p.folder)
    rows = []
    for row in audit(p.folder, p.exporter, p.label, p.grid, p.points, p.match):
        rows.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if p.archive:
        diagnostics(rows)
        p.archive.write_text(json.dumps(rows, indent=2, sort_keys=True, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
