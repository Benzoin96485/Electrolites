"""Three-shell Ni(II) absorption, exact RAS and fitted Hamiltonians.

python -m benchmarks.ailft_intensities [--gpu] [--molecule]
python -m benchmarks.ailft_intensities --decks NEW_DIR
python -m benchmarks.ailft_intensities --collect DIR --data DIR/native.json
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import scf

from . import ailft_orbital, ailft_orbital_orca as native
from .ailft import molecule
from .ailft_three import EV
from electrolites import ailft_intensities as xas, ailft_orbital as opt
from electrolites import ailft_three as three, cas_xray

DATA = Path(__file__).with_name('data') / 'ailft_intensities_orca7.json'
INNER = ('1s', '2p', '3d')
OUTER = ('3s', '3p', '3d')


def deck(inner):
    """Replace all lower-shell active orbitals as a unit for the 1s2p3d control."""
    lines = ['! def2-SVP VeryTightSCF NoFrozenCore NoSym NoIter Moread',
             '%moinp "seed.gbw"']
    if inner:
        lines += ['%scf Rotate {0,5,90} {2,6,90} {3,7,90} {4,8,90} end end']
    lines += ['%maxcore 2500', '%casscf',
              ' nel 16 norb 9 mult 3,1 nroots 30,35',
              ' refs RAS(16: 4 1 / 5 / 0 0) end',
              ' trafostep exact', ' etol 1e-11 gtol 1e-7', ' maxiter 1',
              ' ActOrbs unchanged', ' DoDipoleLength true', ' DecomposeFosc true',
              ' rel', '  NInitStates 45', '  TPrint 1e-12', '  DoSOC true', ' end', 'end',
              '%rel', ' SOCType 3', ' SOCFlags 1,4,3,0', ' SOCMaxCenter 4', 'end',
              '* xyz 2 3', 'Ni 0 0 0', '*']
    return '\n'.join(lines)+'\n'


def write(path):
    for name, text in (('ras', native.deck('ras')),
                       ('inner', deck(True)), ('outer', deck(False))):
        folder = path/name
        folder.mkdir(exist_ok=False, parents=True)
        (folder/'calc.inp').write_text(text)


def atom(inner=True):
    """The same fixed orbital frame for the Ni2+ 3s3p3d and 1s2p3d tests."""
    mf = scf.ROHF(molecule('Ni2+'))
    mo = np.array(json.loads(native.DATA.read_text())['ras']['mo'])
    labels = INNER if inner else OUTER
    indices = ([0], [2, 3, 4]) if inner else ([5], [6, 7, 8])
    cols = dict(zip(labels, (*indices, list(range(9, 14)))))
    return mf, mo, cols


def solve(mf, mo, cols, backend, *, spin_orbit=True):
    """Compare unshifted XAS to the independent H15 RAS transition densities."""
    field = three.three_shell(mf, mo, cols, 16, core_holes=1, backend=backend,
                              soc='exact' if spin_orbit else None)
    initial = 45  # complete d8 manifold, including all spin projections
    options = dict(initial=initial, temperature=300., origin=mf.mol.atom_coord(0))
    x = xas.molecular(mf.mol, field, backend=backend, **options)
    ref = x['reference']
    s, p, d = cols.values()
    m = cas_xray.states(mf, s, d, 8, {1.: None, 0.: None}, donor=p,
                         mo_coeff=mo, space='ras', backend=backend)
    y = cas_xray.couple(m, soc_scale=float(spin_orbit), density='all', somf_device=backend,
                         quadrupole=True, **options)
    # Sort multiplets by both level indices to resolve coincident gaps.
    def grouped(t):
        g = xas.group_lines(t, tol_ev=1.e-6)
        k = np.lexsort((g['final'], g['initial']))
        return np.column_stack([g[name][k] for name in
                                ('energy_ev', 'f_length', 'f_quadrupole_length')])

    y['occupations'] = np.column_stack([2-y['core_hole'], 6-y['donor_hole'],
                                        8+y['core_hole']+y['donor_hole']])
    delta = np.max(abs(grouped(ref)-grouped(y)), axis=0)
    return field, x, delta


def nif2(backend):
    """Orient 1s2p3d about Ni, then optimize the protected valence roots."""
    mf, mo, indices, _ = ailft_orbital.start('NiF2')
    cols = {k: indices[k] for k in INNER}
    p = opt.Problem(mf, mo, cols, 16, roots='valence', core_holes=1, backend=backend,
                    frozen=ailft_orbital.closed(mf, mo, cols))
    x = p.optimize(conv_tol_grad=1.e-6, fit=False)
    print('NiF2 iterations, final norm', len(x.history)-1, x.point.grad_norm)
    return mf, x.point.mo_coeff, cols


def bands(t):
    """Two well-separated final windows in the examples. Check their characters."""
    # The low 45 states are nominal d8. Then come p5 d9 (60 states)
    # and s1 d9 (20 states). Never split by a fractional hole on an
    # arbitrary member of a degenerate multiplet.
    n = t['occupations']
    if (len(n) != 125 or n[:45, 2].max() > 8.1 or n[45:105, 1].max() > 5.1
            or n[105:, 0].max() > 1.1):
        raise ValueError('recheck the order of the final bands')
    out = []
    for selection, key in ((t['final'] < 105, 'f_length'),
                           (t['final'] >= 105, 'f_quadrupole_length')):
        f = t[key][selection]
        e = t['energy_ev'][selection]
        out.extend((f.sum(), e @ f/f.sum()))
    return np.array(out)


def report(name, system, backend, data=None):
    for so in (False, True):
        field, x, delta = solve(*system, backend, spin_orbit=so)
        print(name, backend, 'SOC', so, 'H15 maxima', delta,
              'ranks', field.casci.rank, field.soc.rank if so else '-')
        for model, t in x.items():
            print(model, 'ground multiplicity', t['ground_degeneracy'],
                  'p E1, centroid, s E2, centroid', bands(t),
                  'max residual', t['root_residual'].max())
            if data is not None:
                print('ORCA maxima', compare(t, data['soc' if so else 'scalar'], so))


def _table(log, so):
    """Pure channels in the spherical ion. Retain the high-precision total."""
    title = ('ABSORPTION SPECTRUM COMBINED ELECTRIC DIPOLE + MAGNETIC DIPOLE'
             ' + ELECTRIC QUADRUPOLE SPECTRUM')
    if so:
        title = 'SOC CORRECTED '+title
    text = log[log.index(title):].split('\n\n', 1)[0]
    if 'fosc(Q2)' not in text or ('(*population)' in text) != so:
        raise ValueError('unexpected length-form decomposition')
    grouped = {}
    first, split, stop = (45, 105, 125) if so else (10, 25, 30)
    starts = set()
    for line in text.splitlines():
        if '->' not in line:
            continue
        w = line.split()
        i, j = int(w[0].split('-')[0]), int(w[2].split('-')[0])
        if j < first:
            continue
        starts.add(i)
        ev = float(w[3])
        dip, mag, quad, total = map(float, w[6:10])
        if (mag or (quad if j < split else dip)) or ev < 20.:
            raise ValueError('pure p-hole E1 or s-hole E2 control failed')
        # Group each initial root separately, using only the terminal
        # multiplet. Energies printed to 6 decimals can straddle a bin.
        grouped.setdefault(i, []).append((j, ev, total))
    if (not starts or (not so and len(starts) != 1)
            or (so and starts != set(range(45)))):
        raise ValueError('invalid initial state enumeration')
    data = []
    for i in sorted(starts):
        rows = sorted(grouped[i])
        if [j for j, *_ in rows] != list(range(first, stop)):
            raise ValueError('incomplete final manifold')
        ev = np.array([r[1] for r in rows])
        for group in np.split(np.arange(first, stop), 1+np.flatnonzero(np.diff(ev) > 2.e-6)):
            j, k = int(group[0]), int(group[-1])
            vals = np.array([r[1:] for r in rows[j-first:k-first+1]])
            if np.ptp(vals[:, 0]) > 2.e-6 or j < split <= k:
                raise ValueError('recheck multiplet boundaries')
            data.append([i, j, k, round(float(vals[:, 0].mean()), 7),
                         round(float(vals[:, 1].sum()), 14)])
    return data


def compare(t, rows, so):
    """Per initial component and complete terminal multiplet, in ORCA units."""
    # A spherical initial level has identical integrated strength from
    # each of its members to a complete final level. Check that statement
    # rather than relying on matching the ORCA eigenvector phases.
    grouped = xas.group_lines(t, tol_ev=1.e-6)
    error = np.zeros(4)
    for start, j, k, ev, f in rows:
        if so:
            possible = ((grouped['initial'] <= start) & (grouped['initial_last'] >= start)
                        & (grouped['final'] == j) & (grouped['final_last'] == k))
            i, = np.flatnonzero(possible)
        else:
            # Spin-free output prints one component of the lowest triplet,
            # and numbers only the triplet roots. Match by the gap.
            mask = (grouped['initial'] == 0) & (grouped['final'] >= 45)
            i = np.argmin(np.where(mask, abs(grouped['energy']*EV-ev), np.inf))
            if grouped['final_last'][i]-grouped['final'][i]+1 != 3*(k-j+1):
                raise ValueError('recheck triplet degeneracy')
        if abs(grouped['energy'][i]*EV-ev) > 1.e-4:
            raise ValueError('gap or level assignment mismatch')
        key = 'f_length' if j < (105 if so else 25) else 'f_quadrupole_length'
        lo, hi = grouped['initial'][i], grouped['initial_last'][i]+1
        mult = hi-lo
        # In the spin-free run, ORCA refers to one triplet root at
        # unit weight. The d8 ground term has 21 degenerate components.
        count = mult if so else 1
        df = abs(grouped[key][i]/count-f)
        a, b = grouped['final'][i], grouped['final_last'][i]+1
        per = t[key].reshape(45, -1)[lo:hi, a-45:b-45].sum(axis=1)
        error = np.maximum(error, [abs(grouped['energy'][i]*EV-ev),
                                   df if key == 'f_length' else 0.,
                                   df if key != 'f_length' else 0., np.ptp(per)])
    return error


def _archive(folder, inner, expected):
    log = (folder/'calc.out').read_text()
    echo = ' '.join(re.findall(r'^\| *\d+> *(.*)', log.split('****END OF INPUT')[0], re.M))
    if ((folder/'calc.inp').read_text().split() != expected.split()
            or echo.split() != expected.split() or 'Program Version 7.0.0' not in log
            or 'ORCA TERMINATED NORMALLY' not in log
            or 'Boltzmann populations at T =  300.000 K' not in log):
        raise ValueError(f'incomplete ORCA 7.0.0 job in {folder}')
    # Check shell spans against the archived reference, up to phases
    # or arbitrary in-shell rotations and independent of the spectrum.
    mf, mo, columns = atom(inner)
    new = native._orbitals(folder/'calc.molden.input')
    ovlp = new.T @ mf.mol.intor_symmetric('int1e_ovlp') @ mo
    for sl, idx in zip((slice(5, 6), slice(6, 9), slice(9, 14)), columns.values()):
        if min(np.linalg.svd(ovlp[sl, idx], compute_uv=False)) < 1.-1.e-8:
            raise ValueError('fixed orbitals differ from the archived shell span')
    return dict(scalar=_table(log, False), soc=_table(log, True))


def collect(path):
    native._parse('ras', path/'ras')
    return {key: _archive(path/key, inner, deck(inner))
            for key, inner in (('outer', False), ('inner', True))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--decks', type=Path)
    action.add_argument('--collect', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--molecule', action='store_true')
    parser.add_argument('--data', type=Path, default=DATA)
    args = parser.parse_args()
    if args.decks:
        write(args.decks)
    elif args.collect:
        data = collect(args.collect)
        args.data.write_text(json.dumps(data, separators=(',', ':'))+'\n')
    else:
        np.set_printoptions(precision=11)
        data = json.loads(args.data.read_text())
        backend = 'gpu' if args.gpu else 'cpu'
        for name in ('outer', 'inner'):
            report(name, atom(name == 'inner'), backend, data[name])
        if args.molecule:
            report('NiF2', nif2(backend), backend)


if __name__ == '__main__':
    main()
