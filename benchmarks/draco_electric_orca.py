"""Independent field and nuclear controls for EEQ DRACO Raman spectroscopy."""
import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks import draco_orca as draco
from benchmarks import moist_electric_orca as fields

_SELECTED = ('cpcm-water-water', 'cpcm-water-amino', 'smd-acetonitrile-water',
             'cpcm-acetonitrile-ammonium', 'smd-water-formate', 'cpcm-water-h2s')
CASES = {name: dict(draco.cases('eeq', True))['eeq-'+name] for name in _SELECTED}
STEPS = (.00125, .000625, .0003125)
DATA = Path(__file__).with_name('data')/'draco_electric_orca7.json'


def molecule(case):
    return gto.M(atom=case['atoms'], charge=case['charge'], spin=case['mult']-1,
                 basis='def2-svp', verbose=0)


def deck(case, move=0.):
    m = molecule(case)
    geom = '; '.join(symbol+' '+' '.join(f'{v:.15f}' for v in xyz)
                     for symbol, xyz in zip(m.elements, m.atom_coords()+move))
    inp = draco.deck(case, geom=geom).replace('! HF', '! Bohrs HF')
    inp = inp.replace('VeryTightSCF', 'VeryTightSCF NoAutoStart NoSOSCF')
    return inp.replace('1e-9', '1e-11').replace('1e-10', '1e-12').replace(
        'MaxIter 250', 'TolRMSP 1e-12 TolMaxP 1e-11 DirectResetFreq 1 MaxIter 300')


def inputs(case):
    text = deck(case)
    yield 'zero', np.zeros(3), text
    for j, h in enumerate(fields.STEPS, 1):
        for i, axis in enumerate(fields.DIRECTIONS):
            for sign in (-1, 1):
                field = sign*h*axis
                values = ','.join(f'{x:.5f}' for x in field)
                inp = text.replace('%scf ', f'%scf\n EField {values}\n EFieldOrigin 0,0,0\n ')
                yield f'axis{i}_{sign*j:+}', field, inp
    for h in STEPS:
        task = f'NumFreq\n%freq CentralDiff true Increment {h} TransInvar false end'
        yield f'num{h}', h, text.replace('EnGrad', task)
    # TransInvar alone does not disable translation in the displacement list.
    task = (f'NumFreq\n%freq CentralDiff true Increment {STEPS[-1]} '
            'TransInvar false NumHessTransInvar false end')
    yield 'full', STEPS[-1], text.replace('EnGrad', task)


# The first direction can change the iSwiG anchor mask. The other
# directions were chosen solely by inspecting the mask and radius changes.
REGULAR = {'cpcm-water-water': (8, .002), 'cpcm-water-amino': (15, .004),
           'smd-acetonitrile-water': (110, .001)}
FIELDS = (.008, .004)


def direction(mol, seed=0):
    index = np.arange(1, 3*mol.natm+1)
    u = np.sin(index*(2.31+seed*.37)).reshape(-1, 3)
    u -= np.mean(u, axis=0)
    return u/np.linalg.norm(u)


def mixed_inputs(case, seed=0, step=.004):
    u = direction(molecule(case), seed)
    for h in (step, step/2.):
        for sign in (-1, 1):
            t = sign*h
            text = deck(case, t*u)
            for f in FIELDS:
                for axis, unit in enumerate(np.eye(3)):
                    for shift in (-1, 1):
                        field = shift*f*unit
                        values = ','.join(f'{x:.5f}' for x in field)
                        inp = text.replace('%scf ', f'%scf\n EField {values}\n EFieldOrigin 0,0,0\n ')
                        yield f'coord{t:+}_field{axis}_{shift*f:+}', t, field, inp


def generate(folder, names, exe, workers):
    def run(job):
        path, text = job
        draco.run(exe, path, text)
        return path

    jobs = [(folder/key/label, text) for key in names
            for label, _, text in inputs(CASES[key])]
    jobs += [(folder/key/'mixed'/label, text) for key in names
             for label, _, _, text in mixed_inputs(CASES[key])]
    jobs += [(folder/key/'regular'/label, text) for key in names if key in REGULAR
             for label, _, _, text in mixed_inputs(CASES[key], *REGULAR[key])]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path in pool.map(run, jobs):
            print('finished', path.parent.name, path.name, flush=True)


def _job(folder, inp):
    text = (folder/'case.out').read_text()
    echo = re.findall(r'^\| *\d+> (.*)$', text, flags=re.M)
    if ((folder/'case.inp').read_text() != inp or echo[:-1] != inp.splitlines()
            or 'ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0' not in text):
        raise ValueError(f'invalid input, version or output at {folder}')
    if 'EnGrad' in inp and not re.search(r'Choice of electric origin\s+\.\.\.\s+Center of mass', text):
        raise ValueError(f'unexpected dipole origin at {folder}')
    return text


def _freq(path, text, inp, mol, step, full):
    from benchmarks.vibrations import hessian_data
    hess = (path/'case.hess').read_text()

    def rows(key):
        return hess.split('$'+key+'\n')[1].split('\n\n')[0].splitlines()[1:]

    data = hessian_data(path, inp, rows)
    observed = float(re.search(r'Numerical increment\s+\.\.\.\s+(\S+)', text)[1])
    count = text.count('Calculating gradient on displaced geometry')
    translated = not full and mol.charge == 0
    info = re.search(r'Translation invariance\s+\.\.\.\s+((?:not )?used)', text)
    if (len(data['atoms']) != mol.natm or data['atoms'] != mol.elements or observed != step
            or not np.allclose(data['bohr'], mol.atom_coords(), rtol=0., atol=1.e-10)
            or info is None or (info[1] == 'used') != translated
            or count != 6*(mol.natm-int(translated))):
        raise ValueError(f'invalid DRACO NumFreq at {path}')
    return dict(step=step, full=full, translated=translated, count=count,
                mass=data['mass'], hessian=data['hessian_upper'])


def extract(folder, case, full=True):
    mol = molecule(case)
    rows, freq = [], []
    for label, field, inp in inputs(case):
        if label == 'full' and not full:
            continue
        path = folder/label
        text = _job(path, inp)
        if np.ndim(field) == 0:
            freq.append(_freq(path, text, inp, mol, field, label == 'full'))
            continue
        record = draco.parse(path, case)
        cpcm = (path/'case.cpcm').read_text()
        raw = [x for x in (path/'case.engrad').read_text().splitlines()
               if x.strip() and not x.lstrip().startswith('#')]
        geometry = np.array([x.split() for x in raw[-mol.natm:]], float)
        xyz = np.column_stack((mol.atom_charges(), mol.atom_coords()))
        orbital = float(re.findall(r'Last Orbital Gradient\s+\.\.\.\s+(\S+)', text)[-1])
        if (not np.allclose(geometry, xyz, rtol=0., atol=1.e-7)
                or abs(float(raw[1])-record['energy']) > 1.e-9
                or not re.search(r'194\s+# Number of Leb. points', cpcm)
                or not re.search(r'1\s+# DRACO scheme', cpcm)):
            raise ValueError(f'unexpected DRACO field calculation at {path}')
        model = {k: record[k] for k in ('eps', 'radii', 'points')}
        if not rows:
            reference = model
        elif reference != model:
            raise ValueError(f'field-dependent cavity at {path}')
        mu = fields._dipole(path, field)
        rows.append([*field, float(raw[1]), *np.ravel(record['gradient']), *mu, orbital, model['points']])
    origin = np.average(mol.atom_coords(), weights=freq[0]['mass'], axis=0)
    reported = re.findall(r'Position of electric origin\s+\.\.\.\s+(.+)',
                          (folder/'zero/case.out').read_text())[-1]
    if not np.allclose(origin, np.array(reported.split(), float), atol=5.1e-7, rtol=0.):
        raise ValueError(f'inconsistent dipole origin at {folder}')
    return dict(input=deck(case), rows=rows, numfreq=freq, origin=origin.tolist(), **reference)


def extract_mixed(folder, case, seed=0, step=.004):
    mol = molecule(case)
    u = direction(mol, seed)
    rows = []
    for label, t, field, inp in mixed_inputs(case, seed, step):
        path = folder/label
        text = _job(path, inp)
        model = draco.parse(path, case)
        xyz = np.array([(x.split()[1:]) for x in (path/'case.engrad').read_text().splitlines()
                        if x.strip() and not x.lstrip().startswith('#')][-mol.natm:], float)
        if not np.allclose(xyz, mol.atom_coords()+t*u, atol=1.e-7, rtol=0.):
            raise ValueError(f'incorrect displacement at {path}')
        orbital = float(re.findall(r'Last Orbital Gradient\s+\.\.\.\s+(\S+)', text)[-1])
        rows.append([t, *field, *fields._dipole(path, field), orbital, model['points']])
    return dict(direction=u.tolist(), rows=rows)


def mixed_estimate(mixed):
    """Three dipole components, two nuclear and field increments, all Cartesian fields."""
    rows = np.asarray(mixed['rows'])
    mu = rows[:, 4:7].reshape(2, 2, 2, 3, 2, 3)
    alpha = (mu[..., 1, :]-mu[..., 0, :])/(2.*np.array(FIELDS)[None, None, :, None, None])
    alpha = (4.*alpha[:, :, 1]-alpha[:, :, 0])/3.
    result = (alpha[:, 1]-alpha[:, 0])/(2.*abs(rows[::24, 0])[:, None, None])
    return ((4.*result[1]-result[0])/3.).T


def _topology(solvent, mixed):
    """Compare all active angular labels, including equal-count exchanges."""
    from pyscf.dft import gen_grid
    from electrolites import drop

    mol = solvent.mol
    surface = solvent._host
    unit = gen_grid.MakeAngularGrid(surface['ng'])

    def grid(t):
        x = mol.atom_coords()+t*np.array(mixed['direction'])
        m = mol.set_geom_(x, unit='Bohr', inplace=False)
        level = drop.SvdW(x, solvent.radii(m)[0])
        return drop._anchors(level, unit, width_table=solvent.width_table,
                             switch_cutoff=solvent.switch_cutoff, audit=True)

    index, margin = grid(0.)
    changed = mismatch = 0
    for t, *_, count in mixed['rows'][::12]:
        other, distance = grid(t)
        changed += int(not np.array_equal(other, index))
        mismatch += int(len(other) != count)
        margin = min(margin, distance)
    return dict(changed=changed, mismatched=mismatch, margin=float(margin))


def compare(name, archive, gpu=False, matched=True):
    from pyscf import scf
    from electrolites import draco as model, draco_hessian, moist_electric, vibrations

    case = CASES[name]
    mol = molecule(case)
    options = dict(width_table='jpcb2005', switch_cutoff=1.e-7) if matched else {}
    obj = scf.HF(mol)
    if gpu:
        obj = obj.to_gpu()
        obj.direct_scf = False
    mf = model.attach(obj, case['solvent'], case['model'], eps=archive['eps'], **options)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=350)
    if not mf.converged:
        raise RuntimeError('unconverged EEQ reference')
    field = moist_electric.analyze(mf)
    ram = moist_electric.raman_response(mf)
    h = draco_hessian.analyze(mf, order=4)
    freq = archive['numfreq']
    target = dict(dipole=field['dipole'], polarizability=field['polarizability'],
                  apt=h['dipole_derivative'].reshape(-1, 3), energy_alpha=field['polarizability'],
                  beta=field['hyperpolarizability'], energy_beta=field['hyperpolarizability'],
                  derivative=ram['derivative'].reshape(-1, 3, 3))
    rows = np.asarray(archive['rows'])
    maximum = fields._maximum
    report = dict(case=name, matched=matched, gpu=gpu, orbital=float(rows[:, -2].max()),
                  field_residual=ram['field_residual'], second_residual=ram['second_residual'],
                  translation=ram['translation'], margin=ram['minimum_margin'],
                  points=len(mf.with_solvent._host['area'])-archive['points'],
                  radii=maximum(mf.with_solvent._host['R_J']-archive['radii']),
                  energy=abs(float(mf.e_tot)-rows[0, 3]),
                  center_gradient=maximum(h['gradient'].ravel()-rows[0, 4:-5]),
                  origin_shift=maximum(mol.charge*np.asarray(archive['origin'])),
                  center_dipole=maximum(field['dipole']-mol.charge*np.asarray(archive['origin'])
                                        -rows[0, -5:-2]),
                  beta_check=maximum(ram['hyperpolarizability']-target['beta']),
                  radius=maximum(ram['radius_response']), radial=maximum(ram['radius_derivative']))
    for choice in ('mixed', 'regular'):
        if choice not in archive:
            continue
        mixed = archive[choice]
        ref = mixed_estimate(mixed)
        report[choice] = {k: maximum(np.einsum('axij,ax->ij', ram[k], mixed['direction'])-ref)
                           for k in ('derivative', 'fixed_radii')}
        report[choice].update(_topology(mf.with_solvent, mixed))
        report[choice]['asymmetry'] = maximum(ref-ref.T)
        report[choice]['points'] = sorted(set(int(r[-1]) for r in mixed['rows']))
    modes = vibrations.raman_modes(mol, h['hessian'], ram['derivative'], mass=freq[0]['mass'])
    frozen = vibrations.raman_modes(mol, h['hessian'], ram['fixed_radii'], mass=freq[0]['mass'])
    report['activity_radius'] = maximum(modes['activity']-frozen['activity'])
    controls = {'full' if r['full'] else str(r['step']): fields._modes(mol, [r]) for r in freq}
    for step, measured in fields.estimates(archive).items():
        row = report[str(step)] = {k: maximum(v-target[k]) for k, v in measured.items()}
        row['frozen'] = maximum(measured['derivative']-ram['fixed_radii'].reshape(-1, 3, 3))
        for key, vec in controls.items():
            activity, depol = fields._activities(vec, measured['derivative'])
            row[key] = dict(activity=maximum(activity-modes['activity']),
                            depolarization=maximum(depol-modes['depolarization']))
    return report


def save(path, cases):
    obj = dict(program='ORCA 7.0.0', units='atomic, masses in u', cases=cases)
    path.write_text(json.dumps(obj, allow_nan=False, separators=(',', ':')).replace('],[', '],\n[')+'\n')


def read(path=DATA):
    obj = json.loads(path.read_text())
    if (obj['program'] != 'ORCA 7.0.0' or obj['units'] != 'atomic, masses in u'
            or not obj['cases'] or not set(obj['cases']).issubset(CASES)):
        raise ValueError('unexpected EEQ reference settings')
    for key, data in obj['cases'].items():
        case = CASES[key]
        natm = molecule(case).natm
        rows = np.array(data['rows'])
        expected = np.array([v for _, v, _ in inputs(case) if np.ndim(v) == 1])
        if (data['input'] != deck(case) or rows.shape != (len(expected), 9+3*natm)
                or not np.array_equal(expected, rows[:, :3]) or not np.isfinite(rows).all()
                or not np.all(rows[:, -1] == data['points']) or data['points'] <= 0
                or len(data['radii']) != natm or not np.isfinite(data['radii']).all()
                or min(data['radii']) <= 0. or not 1. < data['eps'] < np.inf):
            raise ValueError(f'invalid EEQ field series for {key}')
        for choice in (('mixed', 'regular') if key in REGULAR else ('mixed',)):
            seed, step = (0, .004) if choice == 'mixed' else REGULAR[key]
            mixed = np.asarray(data[choice]['rows'])
            perturbations = np.array([[t, *field] for _, t, field, _
                                      in mixed_inputs(case, seed, step)])
            if (mixed.shape != (len(perturbations), 9) or not np.isfinite(mixed).all()
                    or not np.array_equal(mixed[:, :4], perturbations)
                    or not np.allclose(data[choice]['direction'], direction(molecule(case), seed),
                                       atol=1.e-13, rtol=0.)
                    or not np.all(mixed[:, -1] > 0)
                    or not np.all(mixed[:, -1] == mixed[:, -1].astype(int))
                    or np.ptp(mixed[:, -1].reshape(4, -1), axis=1).any()):
                raise ValueError(f'invalid displaced field series for {key}')
        freq = data['numfreq']
        if len(freq) != 4:
            raise ValueError('expected three standard NumFreq jobs and one full-displacement control')
        origin = np.average(molecule(case).atom_coords(), weights=freq[0]['mass'], axis=0)
        if not np.allclose(data['origin'], origin, atol=1.e-12, rtol=0.):
            raise ValueError('incorrect dipole origin')
        for i, (record, step) in enumerate(zip(freq, (*STEPS, STEPS[-1]))):
            if (record['step'] != step or record['full'] != (i == 3)
                    or record['translated'] != (i < 3 and case['charge'] == 0)
                    or record['count'] != 6*(natm-int(record['translated']))
                    or len(record['mass']) != natm or record['mass'] != freq[0]['mass']
                    or not np.isfinite(record['mass']).all() or min(record['mass']) <= 0
                    or list(map(len, record['hessian'])) != list(range(3*natm, 0, -1))
                    or not np.isfinite(np.concatenate(record['hessian'])).all()):
                raise ValueError(f'invalid NumFreq for {key}')
    return obj['cases']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, nargs='?')
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--select', choices=CASES, nargs='+')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--default-grid', action='store_true')
    parser.add_argument('--orca-only', action='store_true')
    parser.add_argument('--reduced', action='store_true', help='omit full NumFreq in raw comparisons')
    args = parser.parse_args()
    if not args.folder and (args.orca or args.save or args.orca_only or args.reduced):
        parser.error('raw calculations require a folder')
    if args.workers < 1 or (args.reduced and args.save):
        parser.error('use positive workers and save complete references only')
    if args.folder and args.data != DATA:
        parser.error('choose a raw folder or a reference file')
    data = {} if args.folder else read(args.data)
    names = args.select or (CASES if args.folder else data)
    if args.orca:
        generate(args.folder, names, args.orca.resolve(), args.workers)
    for name in names:
        if args.folder:
            data[name] = extract(args.folder/name, CASES[name], full=not args.reduced)
            if not args.reduced:
                data[name]['mixed'] = extract_mixed(args.folder/name/'mixed', CASES[name])
                if name in REGULAR:
                    data[name]['regular'] = extract_mixed(
                        args.folder/name/'regular', CASES[name], *REGULAR[name])
        if args.orca_only:
            print(name, len(data[name]['rows']), len(data[name]['numfreq']), flush=True)
        else:
            report = compare(name, data[name], args.gpu, not args.default_grid)
            print(json.dumps(report, allow_nan=False), flush=True)
    if args.save:
        save(args.save, data)


if __name__ == '__main__':
    main()
