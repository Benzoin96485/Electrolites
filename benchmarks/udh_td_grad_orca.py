"""ORCA 7 UKS double-hybrid state energies and finite-difference controls."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .cis_d_grad_orca import STEPS, _array, _scalar, _slopes
from .dh_td import CONTROLS
from .dh_td_grad_orca import ALL, FIELD_STEP, NUCLEAR_STEP, SCAN_STEPS, _bare, _reference
from .ucis_d_grad_orca import _states
from .udh_td import deck as original, molecule
from .udh_td_grad import AUXBASIS, solve
from electrolites import dh_td_grad

ARCHIVE = Path(__file__).with_name('data')/'udh_td_grad_orca7.json'
DEFAULTS = ARCHIVE.with_name('udh_td_grad_defaults_orca7.json')
CHECKS = ARCHIVE.with_name('udh_td_grad_checks_orca7.json')
RADIAL = ARCHIVE.with_name('udh_td_grad_radial_orca7.json')
SMALL = ('g1', 'f1')
CH2 = ('g2', 'f2')
# Molecule, model, mode, number of frozen orbitals per spin, sampled axes.
PROBES = (
    ('nh2', 'B2PLYP', 'tda', 0, ALL),
    ('nh2', 'B2PLYP', 'td', 0, ALL),
    ('nh2', 'SCS/SOS-B2PLYP21', 'td', 1, ALL),
    ('nh2', 'WB2PLYP', 'td', 0, ALL),
    ('nh2', 'PBE-QIDH-ORCA7', 'tda', 0, SMALL),
    ('nh2', 'SCS-PBE-QIDH', 'td', 0, SMALL),
    ('nh2', 'WB2GP-PLYP', 'tda', 0, SMALL),
    ('nh2', 'SCS-WPBEPP86', 'td', 0, SMALL),
    ('nh2', 'WB88PP86', 'td', 0, SMALL),
    ('nh2', 'SCS-RSX-QIDH', 'td', 1, SMALL),
    ('ch2', 'B2PLYP', 'tda', 1, ALL),
    ('ch2', 'B2PLYP', 'td', 0, ALL),
    ('ch2', 'SCS/SOS-B2PLYP21', 'td', 0, CH2),
    ('ch2', 'SCS-RSX-QIDH', 'td', 0, CH2),
    ('ch2', 'WB2PLYP', 'td', 0, CH2),
)


def model_data(model):
    for family in ('global', 'nori'):
        if model in CONTROLS[family]['scaling']:
            return family, CONTROLS[family]['scaling'][model]
    raise ValueError(model)


def deck(name, model, mode, frozen=0, *, ri=True, strict=False):
    family, _ = model_data(model)
    t = original(name, family, model, mode == 'tda', 1 if family == 'nori' else 4)
    t = t.replace('! UKS ', '! UKS TRAH ')
    t = t.replace('RTol 1.e-9', 'RTol 1.e-16').replace('ETol 1.e-12', 'ETol 1.e-15')
    t = t.replace('  TolG 1.e-9', '  Thresh 1e-14\n  TCut 1e-16\n  TolG 1.e-10')
    t = t.replace('TolErr 1.e-9', 'TolErr 1.e-10')
    t = t.replace('TolRMSP 1.e-9', 'TolRMSP 1.e-10').replace('TolMaxP 1.e-8', 'TolMaxP 1.e-9')
    if not strict and _relaxed(model):
        t = t.replace('TolG 1.e-10', 'TolG 2.e-9').replace('TolErr 1.e-10', 'TolErr 2.e-9')
    if ri:
        t = t.replace('%scf', '%mp2\n  RI true\nend\n%scf')
    if mode == 'ground':
        t = t.split('%tddft')[0]+'* xyz'+t.split('* xyz')[1]
    if frozen:
        t = t.replace(' NoFrozenCore', ' FrozenCore')
        t = t.replace('%tddft\n', '%tddft\n  OrbWin[0] = 1,-1,-1,-1\n  OrbWin[1] = 1,-1,-1,-1\n')
    return t


def _relaxed(model):
    # The TRAH iterations for these LC exchange parents fluctuate around
    # the tight requested orbital threshold even at the center geometry.
    return model.endswith(('WB2PLYP', 'WB2GP-PLYP', 'WB88PP86'))


def label(name, model, mode, frozen):
    return '/'.join((name, model.replace('/', '_'), mode+('-frozen' if frozen else '')))


def inputs(probes=PROBES, steps=STEPS, *, alternate=False, initial=False):
    for name, model, mode, frozen, axes in probes:
        case = label(name, model, mode, frozen)
        text = deck(name, model, mode, frozen)
        if not initial and name == 'ch2' and model == 'WB2PLYP':
            # At g2-h the center's TRAH threshold is not reached in 150 cycles.
            # Use one setting over the complete set of paired displacements.
            if alternate:
                text = text.replace('2.e-9', '5.e-9')
            else:
                text = text.replace('UKS TRAH', 'UKS NoTRAH').replace('2.e-9', '1.e-9')
        if not initial and name == 'nh2' and model in ('WB2PLYP', 'WB2GP-PLYP'):
            # The B88 LC parents can oscillate when N is displaced along +y.
            text = text.replace('UKS TRAH', 'UKS NoTRAH').replace('IntAcc 7', 'IntAcc 8')
            if model == 'WB2PLYP':
                text = text.replace('NoTRAH', 'NoTRAH NoSOSCF').replace('TolE 1.e-12', 'TolE 1.e-10')
        center = text
        if not initial and name == 'nh2' and model == 'WB2GP-PLYP':
            # SOSCF oscillates at the center, which does not enter any slope.
            # Keep a single setting for the complete displacement stencil.
            center = text.replace('NoTRAH', 'NoTRAH NoSOSCF')
        yield case, 'center', center
        head, coords = text.split('* xyz ')
        for axis in axes:
            i = int(axis[1:])
            for j, scale in enumerate(steps):
                if axis[0] == 'g':
                    lines = coords.splitlines()
                    atom, k = divmod(i, 3)
                    row = lines[atom+1].split()
                    row[k+1] = f'{float(row[k+1])+scale*NUCLEAR_STEP*.529177210903:.14f}'
                    lines[atom+1] = ' '.join(row)
                    probe = head+'* xyz '+'\n'.join(lines)+'\n'
                else:
                    field = ','.join(f'{scale*FIELD_STEP if k == i else 0.:.8f}' for k in range(3))
                    probe = text.replace('%scf\n', f'%scf\n  EField {field}\n  EFieldOrigin 0,0,0\n')
                yield case, f'{axis}-{j}', probe


def write(root, probes=PROBES, steps=STEPS, *, alternate=False, initial=False):
    for case, key, text in inputs(probes, steps, alternate=alternate, initial=initial):
        for control, inp in (('corrected', text), ('parent', _bare(text))):
            path = root/control/case/key
            path.mkdir(parents=True)
            (path/'calc.inp').write_text(inp)


def _read(folder, text, name, model, mode, frozen=0, *, ri=True):
    family, sc = model_data(model)
    out, prop, ref, corr, actual = _reference(folder, text, mode, sc, ri=ri)
    if (not re.search(r'Hartree-Fock type\s+HFTyp\s+[.]+\s+UHF', out)
            or not re.search(r'ConvCheckMode\s+[.]+\s+All-Criteria', out)
            or not re.search(r'CNVTRAH\s+[.]+\s+'+('off' if 'NoTRAH' in text else 'on'), out)):
        raise ValueError(f'{folder}: unexpected UKS solver or convergence criteria')
    orbital = float(re.search(r'Last Orbital Gradient\s+[.]+\s+(\S+)', out)[1])
    # A converged TRAH step may omit Last Energy change entirely.
    match = re.search(r'Last Energy change\s+[.]+\s+(\S+)', out)
    change = abs(float(match[1])) if match else None
    if not np.isfinite(orbital) or (change is not None and not np.isfinite(change)):
        raise ValueError(f'{folder}: nonfinite orbital or energy residual')
    if 'NoSOSCF' in text and not re.search(r'CNVSOSCF\s+[.]+\s+off', out):
        raise ValueError(f'{folder}: expected DIIS without SOSCF')
    mol = molecule(name)
    expected = [(frozen, n-1, n, mol.nao-1) for n in mol.nelec]
    if ri:
        win = re.findall(r'Operator \d+\s+- window\s+[.]+\s+\(\s*(\d+)-\s*(\d+)\)x'
                         r'\(\s*(\d+)-\s*(\d+)\)', out)
        if [tuple(map(int, v)) for v in win] != expected:
            raise ValueError(f'{folder}: incorrect RI-MP2 window')
    if mode == 'ground':
        return dict(energies=[ref, corr], scaling=actual.tolist(), orbital=orbital)

    td = prop.split('$CIS_Energies\n')[1].split('$End')[0]
    exc = _array(td, 'totalEnergy')-ref
    win = re.findall(r'Operator \d+:\s+Orbitals\s+(\d+)\.+\s*(\d+)\s+to\s+(\d+)\.+\s*(\d+)', out)
    bare = '  DCorr 0\n' in text
    dcorr = '0' if bare else ('4' if family == 'global' else '1')
    if (abs(float(_scalar(td, 'e0'))-ref) > 1.e-11 or not np.isfinite(exc).all()
            or _scalar(td, 'mode') != ('TDA' if mode == 'tda' else 'TD-DFT')
            or _scalar(td, 'dCorr') != dcorr or not np.array_equal(_array(td, 'Root'), [0, 1, 2])
            or not np.array_equal(_array(td, 'Mult'), [mol.spin+1]*3)
            or [tuple(map(int, v)) for v in win] != expected
            or out.count('DOUBLES CORRECTION') != int(not bare)):
        raise ValueError(f'{folder}: incorrect roots or window')
    if model.startswith(('SCS', 'SOS')):
        values = [list(map(float, x.split())) for x in re.findall(
            r'CTss\s+CTos\s+CUss\s+CUos\s*\n\s*([\d. ]+)', out)]
    else:
        values = [[float(v)]*4 for v in re.findall(r'The \(D\) correction will be scaled by\s+(\S+)', out)]
    if values != ([] if bare else [sc]):
        raise ValueError(f'{folder}: incorrect spin scales {values}')
    limits = re.findall(r'Convergence tolerance for the (?:residual|energies) +[.]+ +(\S+)', out)
    norms = re.findall(r'Maximum residual norm\s*:\s+(\S+)', out)
    stop = re.findall(r'CONVERGENCE OF (RESIDUAL NORM|ENERGIES) REACHED', out)
    if (out.count('*** DAVIDSON DONE ***') != 1 or len(stop) != 1 or not norms
            or list(map(float, limits)) != [1.e-16, 1.e-15]):
        raise ValueError(f'{folder}: incomplete Davidson solve')
    weights, pairs, s2, labels = _states(folder, out, exc)
    points = re.findall(r'Total number of grid points\s+\.\.\.\s+(\d+)', out)
    return dict(energies=[ref, corr, *exc.tolist()], orbital=orbital, s2=s2, labels=labels,
                energy_change=change, energy_stop="'reasonable' density" in out,
                points=list(map(int, points)), pairs=pairs, weight=min(weights), cycles=len(norms),
                stop=stop[0], residual=float(norms[-1]), gap=float(np.min(np.diff(np.sort(exc)))))


def defaults(path, *, write_only=False, strict=False):
    """Compare ground and response MP2, also with the literal NoRI default."""
    cases = {}
    names = {'nh2': list(CONTROLS['global']['scaling'])+list(CONTROLS['nori']['scaling']),
             'ch2': ['B2PLYP', 'SCS/SOS-B2PLYP21', 'WB2PLYP', 'SCS-RSX-QIDH']}
    for name, models in names.items():
        for model in models:
            case = name+'/'+model.replace('/', '_')
            rows = {}
            for mode in ('ground', 'tda', 'td'):
                for kind in (('corr',) if mode == 'ground' else ('corr', 'default')):
                    text = deck(name, model, mode, ri=kind == 'corr', strict=strict)
                    folder = path/case/mode/kind
                    if write_only:
                        folder.mkdir(parents=True)
                        (folder/'calc.inp').write_text(text)
                    else:
                        rows[mode, kind] = _read(folder, text, name, model, mode, ri=kind == 'corr')
            if write_only:
                continue
            result = rows['ground', 'corr']
            for mode in ('tda', 'td'):
                a, b = rows[mode, 'corr'], rows[mode, 'default']
                if (np.max(abs(np.subtract(a['energies'][:2], result['energies']))) > 5.e-9
                        or abs(a['energies'][0]-b['energies'][0]) > 5.e-9 or a['pairs'] != b['pairs']):
                    raise ValueError(f'{case}/{mode}: UKS reference or root changed')
                result[mode] = a['energies'][2:]
                result['default_'+mode] = b['energies'][2:]
                result['default_mp2_'+mode] = b['energies'][1]
            cases[case] = result
    return dict(version='ORCA 7.0.0', units='Eh', columns=['uks', 'mp2'], cases=cases)


def frozen_controls(path, *, write_only=False):
    """Independently read both spin windows and check the three keyword choices."""
    cases = {}
    for name, model, mode, frozen, _ in PROBES:
        if not frozen:
            continue
        case = name+'/'+model.replace('/', '_')
        t = deck(name, model, mode)
        cases[case] = {}
        for tag, text in (('def', t.replace(' NoFrozenCore', '')),
                          ('fc', t.replace(' NoFrozenCore', ' FrozenCore')),
                          ('orb', deck(name, model, mode, frozen))):
            folder = path/case/tag
            if write_only:
                folder.mkdir(parents=True)
                (folder/'calc.inp').write_text(text)
            else:
                row = _read(folder, text, name, model, mode, frozen)
                cases[case][tag] = row['energies']
    return cases


def collect(root, probes=PROBES, steps=STEPS, *, alternate=False):
    """Check both halves of each energy pair, then match back to the center."""
    data = {}
    names = {label(*row[:4]): row[:4] for row in probes}
    for case, key, text in inputs(probes, steps, alternate=alternate):
        spec = names[case]
        x = _read(root/'corrected'/case/key, text, *spec)
        y = _read(root/'parent'/case/key, _bare(text), *spec)
        if (np.max(abs(np.subtract(x['energies'][:2], y['energies'][:2]))) > 5.e-9
                or np.max(abs(np.subtract(x['s2'], y['s2']))) > 1.e-5
                or x['pairs'] != y['pairs'] or x['labels'] != y['labels']):
            raise ValueError(f'{case}/{key}: root or reference changed with DCorr')
        data.setdefault(case, {})[key] = (x, y)
    rows = {}
    for case, points in data.items():
        center = points['center'][0]
        pairs = center['pairs']
        all_points = [r for sample in points.values() for r in sample]
        if any(v['pairs'] != pairs or v['labels'] != center['labels'] for v in all_points):
            raise ValueError(f'{case}: state character changed')
        rows[case] = dict(
            energies={k: x['energies']+y['energies'][2:] for k, (x, y) in points.items()},
            pairs=pairs, points=center['points'], labels=center['labels'], s2=center['s2'],
            stops=sorted({v['stop'] for v in all_points}), max_cycles=max(v['cycles'] for v in all_points),
            max_orbital=max(v['orbital'] for v in all_points),
            max_energy_change=max((v['energy_change'] for v in all_points
                                   if v['energy_change'] is not None), default=None),
            energy_change_count=sum(v['energy_change'] is not None for v in all_points),
            energy_stops=sum(v['energy_stop'] for v in all_points),
            min_weight=min(v['weight'] for v in all_points),
            min_gap=min(x['gap'] for x, _ in points.values()),
            min_parent_gap=min(y['gap'] for _, y in points.values()),
            max_s2_change=max(float(np.max(abs(np.subtract(v['s2'], center['s2'])))) for v in all_points))
    return dict(version='ORCA 7.0.0', units='Eh', steps=steps,
                nuclear_step_bohr=NUCLEAR_STEP, field_step_au=FIELD_STEP,
                columns=['uks', 'mp2', '1', '2', '3', 'parent_1', 'parent_2', 'parent_3'], cases=rows)


# Change the radial accuracy of one ORCA grid at a time and repeat
# the energy differences at smaller and larger steps.
DIAGNOSTIC = (
    ('ch2', 'B2PLYP', 'td', 0, ('g4', 'f2')),
    ('nh2', 'B2PLYP', 'td', 0, ('g0', 'f0')),
    ('nh2', 'SCS-WPBEPP86', 'td', 0, SMALL),
)


def diagnostic(path, *, write_only=False, probes=DIAGNOSTIC):
    data = {}
    for tag, steps in (('step', SCAN_STEPS), ('scf', STEPS), ('response', STEPS)):
        spec = {label(*v[:4]): v[:4] for v in probes}
        rows = {}
        for case, key, text in inputs(probes, steps):
            if tag == 'scf':
                text = text.replace('IntAcc 7', 'IntAcc 8')
            elif tag == 'response':
                text = text.replace('IntAccXC 7', 'IntAccXC 8')
            folder = path/tag/case/key
            if write_only:
                folder.mkdir(parents=True)
                (folder/'calc.inp').write_text(text)
                continue
            r = _read(folder, text, *spec[case])
            row = rows.setdefault(case, dict(pairs=r['pairs'], points=r['points'], energies={}))
            if row['pairs'] != r['pairs']:
                raise ValueError(f'{case}/{key}: dominant pairs changed')
            row['energies'][key] = r['energies']
        data[tag] = dict(steps=steps, cases=rows)
    return dict(version='ORCA 7.0.0', units='Eh', nuclear_step_bohr=NUCLEAR_STEP,
                field_step_au=FIELD_STEP, columns=['uks', 'mp2', '1', '2', '3'], checks=data)


def sensitivity(data=None, controls=None):
    """ORCA total slopes at five step sizes and with two denser grids."""
    if data is None:
        data = json.loads(ARCHIVE.read_text())
    if controls is None:
        controls = json.loads(CHECKS.read_text())['checks']
    for name, model, mode, frozen, axes in DIAGNOSTIC:
        case = label(name, model, mode, frozen)
        center = data['cases'][case]
        if any(c['cases'][case]['pairs'] != center['pairs'] for c in controls.values()):
            raise ValueError(f'{case}: diagnostic root mismatch')
        for axis in axes:
            field = axis[0] == 'f'
            sign = -1 if field else 1
            h = data['field_step_au' if field else 'nuclear_step_bohr']
            values = {x: np.asarray(group['cases'][case]['energies'][f'{axis}-{j}'][:5])
                      for group in (data, controls['step']) for j, x in enumerate(group['steps'])}
            sizes = sorted(k for k in values if k > 0)
            slopes = np.array([sign*(values[x]-values[-x])/(2*x*h) for x in sizes])
            grid = {k: sign*_slopes(controls[k]['cases'][case], axis, h) for k in ('scf', 'response')}
            for state in (1, 2, 3):
                total = slopes[:, 0]+slopes[:, 1]+slopes[:, state+1]
                yield dict(case=case, state=state, axis=axis,
                           steps=[h*x for x in sizes], slopes=total.tolist(),
                           extrapolated=((4*total[:-1]-total[1:])/3).tolist(),
                           grid={k: float(v[0]+v[1]+v[state+1]) for k, v in grid.items()})


LC_RADIAL = (
    ('nh2', 'WB2PLYP', 'td', 0, ('f2', 'g3', 'g6')),
    ('nh2', 'WB2GP-PLYP', 'tda', 0, ('f1', 'g1')),
)


def radial_controls(path, *, write_only=False):
    """Identical orbital targets with different SCF radial grids or solvers.

    The initial grid-7 TRAH set lacks some converged displacements. Reuse
    only the complete stencils there. Report any further SCF failures and
    never fill a gap with an energy from a different solver or grid.
    """
    spec = {label(*r[:4]): r[:4] for r in LC_RADIAL}
    controls = {}
    subset = [r[:4]+(tuple(a for a in r[4] if a in ('f2', 'g6', 'f1')),) for r in LC_RADIAL]
    field = [LC_RADIAL[0][:4]+(('f2',),)]
    for tag, probes in (('trah7', subset), ('trah8', LC_RADIAL), ('trah9', LC_RADIAL),
                        ('soscf8', subset[:1]), ('diis7', field), ('diis9', field)):
        group = {}
        for case, key, text in inputs(probes, initial=not tag.startswith('diis')):
            text = re.sub(r'  IntAcc [78]', '  IntAcc '+tag[-1], text)
            if tag.startswith('soscf'):
                text = text.replace('UKS TRAH', 'UKS NoTRAH')
            row = group.setdefault(case, dict(energies={}, failed=[]))
            pair = []
            for kind, inp in (('corrected', text), ('parent', _bare(text))):
                folder = path/tag/kind/case/key
                if write_only:
                    folder.mkdir(parents=True)
                    (folder/'calc.inp').write_text(inp)
                    continue
                report = (folder/'calc.out').read_text()
                if 'SCF NOT CONVERGED AFTER' in report:
                    if (folder/'calc.inp').read_text() != inp or 'Program Version 7.0.0' not in report:
                        raise ValueError(f'{folder}: unexpected failed control')
                    row['failed'].append([key, kind])
                    continue
                rec = _read(folder, inp, *spec[case])
                if row.setdefault('pairs', rec['pairs']) != rec['pairs']:
                    raise ValueError(f'{folder}: dominant pair changed')
                row.setdefault('points', rec['points'])
                pair.append(rec)
            if len(pair) == 2:
                x, y = pair
                if (np.max(abs(np.subtract(x['energies'][:2], y['energies'][:2]))) > 5.e-9
                        or np.max(abs(np.subtract(x['s2'], y['s2']))) > 1.e-5
                        or x['labels'] != y['labels']):
                    raise ValueError(f'{case}/{key}: root or reference changed with DCorr')
                row['energies'][key] = x['energies']+y['energies'][2:]
        controls[tag] = dict(cases=group)
    return dict(version='ORCA 7.0.0', units='Eh', nuclear_step_bohr=NUCLEAR_STEP,
                field_step_au=FIELD_STEP, steps=STEPS, controls=controls)


def radial_slopes(data=None, controls=None):
    """Return only complete four-point slopes for the LC comparisons."""
    if data is None:
        data = json.loads(ARCHIVE.read_text())
    if controls is None:
        controls = json.loads(RADIAL.read_text())['controls']
    for tag, group in list(controls.items())+[('primary', data)]:
        for name, model, mode, frozen, axes in LC_RADIAL:
            case = label(name, model, mode, frozen)
            if case not in group['cases']:
                continue
            row = group['cases'][case]
            if not row['energies']:
                continue
            if row['pairs'] != data['cases'][case]['pairs']:
                raise ValueError(f'{case}: primary and radial roots differ')
            for axis in axes:
                if not all(f'{axis}-{j}' in row['energies'] for j in range(4)):
                    continue
                h = data['nuclear_step_bohr'] if axis[0] == 'g' else -data['field_step_au']
                q = _slopes(row, axis, h)
                for state in (1, 2, 3):
                    yield dict(case=case, tag=tag, state=state, axis=axis,
                               total=q[0]+q[1]+q[1+state], ground=q[0]+q[1],
                               uncorrected=q[4+state], correction=q[1+state]-q[4+state])


TERMS = ('total', 'ground', 'excitation', 'uks', 'mp2', 'uncorrected', 'correction')


def analytic(*, cases=(), gpu=False, level=3, projection='x+y', coulomb=False,
             roots=(), grid_block=4096):
    """Compute the analytic values without access to the ORCA output."""
    from .cis_d_grad import _properties
    for name, model, mode, frozen, axes in PROBES:
        case = label(name, model, mode, frozen)
        if cases and case not in cases:
            continue
        family = model_data(model)[0]
        operator = 'orca7-nori' if family == 'nori' and not coulomb else 'coulomb'
        td = solve(molecule(name), model, mode == 'tda', level=level, gpu=gpu,
                   window='frozen' if frozen else 'full')
        for state in roots or range(1, 4):
            r = dh_td_grad.analyze(td, model, state, auxbasis=AUXBASIS, doubles=operator,
                                   projection=projection, decompose=True, grid_block=grid_block)
            values = dict(center=[r['energy'], r['ground_energy'], r['excitation'],
                                  *(r['parts'][k]['energy'] for k in TERMS[3:])])
            for kind, prop in (('g', 'gradient'), ('f', 'dipole')):
                rows = _properties(r, prop).reshape(len(TERMS), -1)
                for axis in axes:
                    if axis.startswith(kind):
                        values[axis] = rows[:, int(axis[1:])].tolist()
            yield dict(case=case, state=state, level=level, projection=projection, doubles=operator,
                       s2=r['s2'], backend=r['backend'], values=values,
                       root_residual=r['root_residual'], response_residual=r['response_residual'])


def compare(data=None, *, records=None, **kwargs):
    """Compare each of the seven components with independent ORCA probes."""
    if data is None:
        data = json.loads(ARCHIVE.read_text())
    for record in analytic(**kwargs) if records is None else records:
        case, state = record['case'], record['state']
        row = data['cases'][case]
        errors = {}
        for axis, actual in record['values'].items():
            if axis == 'center':
                ref = row['energies'][axis]
            elif axis.startswith('g'):
                ref = _slopes(row, axis, data['nuclear_step_bohr'])
            else:
                ref = -_slopes(row, axis, data['field_step_au'])
            uks, mp2, w, p = ref[0], ref[1], ref[1+state], ref[4+state]
            reference = [uks+mp2+w, uks+mp2, w, uks, mp2, p, w-p]
            errors[axis] = dict(zip(TERMS, np.subtract(actual, reference).tolist()))
        yield dict(**record, errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path)
    group.add_argument('--collect', type=Path)
    group.add_argument('--write-initial', type=Path, help='Initial TRAH thresholds, including nonconvergent trials')
    group.add_argument('--write-frozen', type=Path)
    group.add_argument('--collect-frozen', type=Path)
    group.add_argument('--write-defaults', type=Path)
    group.add_argument('--collect-defaults', type=Path)
    group.add_argument('--write-checks', type=Path)
    group.add_argument('--collect-checks', type=Path)
    group.add_argument('--sensitivity', action='store_true')
    group.add_argument('--write-radial', type=Path)
    group.add_argument('--collect-radial', type=Path)
    group.add_argument('--radial-slopes', action='store_true')
    group.add_argument('--write-alternate', type=Path, help='CH2/WB2PLYP TRAH control')
    group.add_argument('--collect-alternate', type=Path)
    group.add_argument('--analytic', action='store_true', help='Skip comparison')
    group.add_argument('--compare', type=Path, help='Read stored --analytic JSON lines')
    parser.add_argument('--strict', action='store_true', help='Try stricter LC parents in --write-defaults')
    parser.add_argument('--level', type=int, default=3)
    parser.add_argument('--root', type=int, choices=(1, 2, 3), action='append')
    parser.add_argument('--grid-block', type=int, default=4096)
    parser.add_argument('--projection', choices=('x+y', 'x'), default='x+y')
    parser.add_argument('--coulomb', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--fast-jk', action='store_true')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.write:
        write(args.write)
    elif args.write_initial:
        write(args.write_initial, initial=True)
    elif args.write_frozen:
        frozen_controls(args.write_frozen, write_only=True)
    elif args.collect_frozen:
        print(json.dumps(frozen_controls(args.collect_frozen), indent=2, allow_nan=False))
    elif args.write_defaults:
        defaults(args.write_defaults, write_only=True, strict=args.strict)
    elif args.write_checks:
        diagnostic(args.write_checks, write_only=True)
    elif args.collect_checks:
        print(json.dumps(diagnostic(args.collect_checks), indent=2, allow_nan=False))
    elif args.write_radial:
        radial_controls(args.write_radial, write_only=True)
    elif args.collect_radial:
        print(json.dumps(radial_controls(args.collect_radial), indent=2, allow_nan=False))
    elif args.radial_slopes:
        for row in radial_slopes():
            print(json.dumps(row, allow_nan=False))
    elif args.sensitivity:
        for row in sensitivity():
            print(json.dumps(row, allow_nan=False))
    elif args.write_alternate or args.collect_alternate:
        subset = [r for r in PROBES if r[:2] == ('ch2', 'WB2PLYP')]
        if args.write_alternate:
            write(args.write_alternate, subset, alternate=True)
        else:
            data = collect(args.collect_alternate, subset, alternate=True)
            print(json.dumps(data, indent=2, allow_nan=False))
    elif args.collect or args.collect_defaults:
        if args.collect:
            data = collect(args.collect)
        else:
            data = defaults(args.collect_defaults, strict=args.strict)
        print(json.dumps(data, indent=2, allow_nan=False))
    else:
        if args.fast_jk:
            import electrolites
            electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
        opts = dict(cases=args.cases, gpu=args.gpu, projection=args.projection,
                    level=args.level, coulomb=args.coulomb, roots=args.root, grid_block=args.grid_block)
        if args.compare:
            rows = compare(records=map(json.loads, args.compare.read_text().splitlines()))
        elif args.analytic:
            rows = analytic(**opts)
        else:
            rows = compare(**opts)
        for row in rows:
            print(json.dumps(row, allow_nan=False), flush=True)
