"""Native ORCA 7 electric-field controls on fixed MOIST surfaces."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement
import json
from pathlib import Path
import re

import numpy as np

from benchmarks.moist_hessian_orca import CASES, _measurement, read as hessians
from benchmarks.tda_response_orca import _matrix

# The first six directions resolve every symmetric quadratic form.
# Together all ten distinguish the ten symmetric cubic coefficients.
DIRECTIONS = np.array([
    [1, 0, 0], [0, 1, 0], [0, 0, 1],
    [1, 1, 0], [1, 0, 1], [0, 1, 1],
    [1, -1, 0], [1, 0, -1], [0, 1, -1], [1, 1, 1],
])
STEPS = (.008, .004, .002)
DATA = Path(__file__).with_name('data')/'moist_electric_orca7.json'


def _deck(case, standard):
    # Tighten density and orbital thresholds while retaining TolE.
    text = case.deck()
    if not standard:
        text = text.replace('1e-9', '1e-11').replace('1e-10', '1e-12')
    return text


def inputs(case, standard=False):
    text = _deck(case, standard)
    yield 'zero', np.zeros(3), text
    for j, h in enumerate(STEPS, 1):
        for i, axis in enumerate(DIRECTIONS):
            for sign in (-1, 1):
                field = sign*h*axis
                values = ','.join(f'{x:.5f}' for x in field)
                inp = text.replace('%scf ', f'%scf\n EField {values}\n EFieldOrigin 0,0,0\n ')
                yield f'axis{i}_{sign*j:+}', field, inp


def _point(case, folder, exe, job):
    label, field, inp = job
    path = folder/label
    row = _measurement(case, path, inp, exe)
    dipole = _dipole(path, field)
    return [*field, *row['values'], *dipole, row['orbital'], row['points']]


def _dipole(path, field):
    text = (path/'case.out').read_text()
    applied = re.findall(r'An Electric Field will be added: (.+) au\s+origin:\s+(.+) au', text)
    if np.any(field):
        (components, origin), = applied
        if (not np.array_equal(np.array(components.split(), float), field)
                or list(map(float, origin.split())) != [0.]*3):
            raise ValueError(f'different field or origin at {path}')
    elif applied:
        raise ValueError(f'unexpected field at {path}')
    block = (path/'case.property.txt').read_text().split('$SCF_Dipole_Moment\n')[1].split('$End')[0]

    def moment(name):
        lines = block.split('&dipole'+name+' [')[1].splitlines()
        return np.array([float(x.split()[1]) for x in lines[3:6]])

    dipole = moment('Total')
    printed = np.array(text.rsplit('Total Dipole Moment', 1)[1].splitlines()[0].split()[1:], float)
    if (not np.isfinite(dipole).all() or np.max(abs(dipole-printed)) > 5.1e-10
            or np.max(abs(moment('ElecContrib')+moment('NucContrib')-dipole)) > 1.e-12):
        raise ValueError(f'inconsistent SCF dipole at {path}')
    return dipole


def reference(case, folder, exe, workers, standard=False):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda job: _point(case, folder, exe, job), inputs(case, standard)))
    return dict(input=_deck(case, standard), rows=rows)


COLUMNS = ['Ex', 'Ey', 'Ez', 'energy', '9 gradients', '3 dipoles', 'orbital gradient', 'points']


def save(path, results):
    obj = dict(program='ORCA 7.0.0', units='atomic', columns=COLUMNS, cases=results)
    path.write_text(json.dumps(obj, allow_nan=False, separators=(',', ':')).replace('],[', '],\n[')+'\n')


def read(path=DATA):
    obj = json.loads(path.read_text())
    if obj['program'] != 'ORCA 7.0.0' or obj['columns'] != COLUMNS or obj['units'] != 'atomic':
        raise ValueError('unexpected ORCA reference settings')
    if not obj['cases'] or not set(obj['cases']).issubset(CASES):
        raise ValueError('expected at least one known MOIST case')
    for name, data in obj['cases'].items():
        case = CASES[name]
        fields = np.array([f for _, f, _ in inputs(case)])
        rows = np.asarray(data['rows'])
        if (data['input'] not in (case.deck(), _deck(case, False))
                or rows.shape != (len(fields), 18)
                or not np.isfinite(rows).all() or not np.array_equal(rows[:, :3], fields)
                or np.any(rows[:, -2] < 0.) or rows[0, -1] <= 0
                or rows[0, -1] != int(rows[0, -1]) or np.any(rows[:, -1] != rows[0, -1])):
            raise ValueError(f'invalid field series for {name}')
    return obj['cases']


def _cubic(directional):
    """Invert the ten directional derivatives for a symmetric rank-three tensor."""
    labels = list(combinations_with_replacement(range(3), 3))
    positions = np.array([labels.index(tuple(sorted(index))) for index in np.ndindex(3, 3, 3)])
    factors = np.bincount(positions)
    weights = np.prod(DIRECTIONS[:, labels], axis=2)*factors
    return np.linalg.solve(weights, directional)[positions].reshape(3, 3, 3)


def estimates(data):
    """Recover each property from independent energy, moment or gradient stencils."""
    rows = np.array(data['rows'])
    center = rows[0, 3:-2]
    raw = rows[1:, 3:-2].reshape(len(STEPS), len(DIRECTIONS), 2, len(center))
    estimates = {}
    previous = None
    for h, pair in zip(STEPS, raw):
        minus, plus = pair[:, 0], pair[:, 1]
        odd = (plus-minus)/(2.*h)
        even = ((plus-center)+(minus-center))/h**2
        curvature = np.stack([_matrix(v) for v in even[:6].T])
        out = estimates[h] = dict(dipole=-odd[:3, 0], polarizability=odd[:3, -3:].T,
                                  apt=-odd[:3, 1:-3].T, energy_alpha=-curvature[0],
                                  beta=curvature[-3:], derivative=-curvature[1:-3])
        if previous is not None:
            out['energy_beta'] = _cubic(2.*(odd[:, 0]-previous)/h**2)
        previous = odd[:, 0]
    for j in (1, 2):
        small = estimates[STEPS[j]]
        big = estimates[STEPS[j-1]]
        estimates[f'extrap{j}'] = {key: (4.*small[key]-value)/3. for key, value in big.items()}
    return estimates


def _modes(mol, samples):
    """Independent mass-weighted translation/rotation projection of ORCA Hessians."""
    from scipy.linalg import null_space

    def cartesian(row):
        h = np.empty((3*mol.natm, 3*mol.natm))
        for i, values in enumerate(row['hessian']):
            h[i, i:] = h[i:, i] = values
        return h

    # The pressure switch is crossed by all but the smallest displacement.
    a = cartesian(samples[-1])
    if len(samples) == 3:
        a = (4.*a-cartesian(samples[-2]))/3.
    mass = np.array(samples[0]['mass'])
    r = mol.atom_coords()
    r -= np.average(r, weights=mass, axis=0)
    translations = np.tile(np.eye(3), (mol.natm, 1))
    rotations = np.cross(np.eye(3)[:, None], r).reshape(3, -1).T
    root = np.repeat(mass**.5, 3)[:, None]
    internal = null_space((root*np.hstack((translations, rotations))).T)/root
    _, vectors = np.linalg.eigh(internal.T @ a @ internal)
    return (internal @ vectors).T


def _activities(modes, derivative):
    """Orientational invariants in the principal axes of each Raman tensor."""
    from pyscf.data.nist import BOHR

    axes = np.linalg.eigvalsh(np.einsum('ij,jab->iab', modes, derivative)*BOHR**2)
    mean = np.mean(axes, axis=1)
    anisotropy = .5*((axes-np.roll(axes, 1, axis=1))**2).sum(axis=1)
    return 45.*mean**2 + 7.*anisotropy, 3.*anisotropy/(45.*mean**2 + 4.*anisotropy)


def _maximum(a):
    if not np.isfinite(a).all():
        raise FloatingPointError('nonfinite field comparison')
    return float(abs(a).max())


def compare(name, data, nuclear, gpu=False, source=None):
    """Compare field derivatives to ORCA raw observables and projected activities."""
    from electrolites import moist_electric, moist_hessian, vibrations

    case = CASES[name]
    if nuclear['input'] != case.deck() or data['input'] not in (case.deck(), _deck(case, False)):
        raise ValueError('unexpected reference inputs')
    mf = case.scf(gpu, source)
    electric = moist_electric.analyze(mf)
    raman = moist_electric.raman_response(mf)
    h = moist_hessian.analyze(mf)
    freq = nuclear['numfreq']
    projected = vibrations.raman_modes(mf.mol, h['hessian'], raman['derivative'], mass=freq[0]['mass'])
    modes = _modes(mf.mol, freq)
    target = dict(dipole=electric['dipole'], polarizability=electric['polarizability'],
                  apt=h['dipole_derivative'].reshape(9, 3), energy_alpha=electric['polarizability'],
                  beta=electric['hyperpolarizability'], energy_beta=electric['hyperpolarizability'],
                  derivative=raman['derivative'].reshape(9, 3, 3))
    rows = np.array(data['rows'])
    report = dict(case=name, source=source, gpu=gpu, orbital=float(rows[:, 16].max()),
                  field_residual=raman['field_residual'], second_residual=raman['second_residual'],
                  translation=raman['translation'], energy=float(mf.e_tot)-rows[0, 3],
                  center_gradient=_maximum(h['gradient'].ravel()-rows[0, 4:13]),
                  center_dipole=_maximum(electric['dipole']-rows[0, 13:16]),
                  beta_check=_maximum(raman['hyperpolarizability']-target['beta']),
                  beta_terms={k: _maximum(v) for k, v in electric['beta_terms'].items()})
    for step, measured in estimates(data).items():
        row = report[str(step)] = {k: _maximum(v-target[k]) for k, v in measured.items()}
        activity, depol = _activities(modes, measured['derivative'])
        row.update(activity=_maximum(activity-projected['activity']),
                   depolarization=_maximum(depol-projected['depolarization']))
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path, nargs='?')
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--data', type=Path, default=DATA)
    cli.add_argument('--orca-only', action='store_true', help='extract without comparing')
    cli.add_argument('--select', choices=CASES, nargs='+')
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--save', type=Path)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--standard', action='store_true', help='use the Hessian SCF thresholds')
    args = cli.parse_args()
    if not args.folder and (args.standard or args.orca_only):
        cli.error('raw ORCA options require a calculation folder')
    if args.folder and args.data != DATA:
        cli.error('supply a raw folder or an archive')
    if args.workers < 1 or (not args.folder and (args.orca or args.save)):
        cli.error('positive workers and a folder for raw calculations required')
    exe = args.orca.resolve() if args.orca else None
    archive = {} if args.folder else read(args.data)
    nuclear = {} if args.orca_only else hessians()
    for name in args.select or (CASES if args.folder else archive):
        case = CASES[name]
        if args.folder:
            archive[name] = reference(case, args.folder/name, exe, args.workers, args.standard)
        data = archive[name]
        if args.orca_only:
            print(name, len(data['rows']), flush=True)
        else:
            sources = (None, 'mixed') if case.key == 'nle' else (None,)
            for source in sources:
                row = compare(name, data, nuclear[name], args.gpu, source)
                print(json.dumps(row, allow_nan=False), flush=True)
    if args.save:
        save(args.save, archive)


if __name__ == '__main__':
    main()
