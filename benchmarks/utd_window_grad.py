"""Unrestricted canonical windows against ORCA 7 analytic and finite-difference forces."""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks import excited_population_ecp as ecp
from benchmarks import utd_population_window as pop
from benchmarks.td_window_grad_orca import _slopes

DATA = pop.DATA.with_name('utd_window_grad_orca7.json')
STEP = .001
FACTORS = (-1., -.5, .5, 1.)


def _axes(key):
    return range(9) if '-rpa-' in key else (4,)


def inputs(system='nh2'):
    for key, deck in pop.inputs():
        if not key.startswith(system+'-') or 'EField' in deck:
            continue
        yield key, deck
        header, first, geom = deck.partition('* xyz ')
        charge_mult, coords = geom.split('\n', 1)
        for index in _axes(key):
            atom, axis = divmod(index, 3)
            for i, factor in enumerate(FACTORS):
                lines = coords.splitlines()
                row = lines[atom].split()
                displacement = factor*STEP*ecp.multipole_ecp.BOHR
                row[axis+1] = f'{float(row[axis+1])+displacement:.14f}'
                lines[atom] = ' '.join(row)
                yield f'{key}-{index}-{i}', header+first+charge_mult+'\n'+'\n'.join(lines)+'\n'


def extract(root, system='nh2'):
    from pyscf import gto

    tasks = dict(inputs(system))
    cases = {}
    with np.load(pop.DATA) as arrays:
        refs = json.loads(str(arrays['cases']))
        for key in (k for k in tasks if len(k.split('-')) == 3):
            mol = pop.molecule(key)
            bounds = pop.WINDOWS[system][key.split('-')[-1]]
            center = arrays[key+'_unrelaxed']-arrays[key+'_ground']
            s = arrays[key+'_s']
            norm = np.sum(center*(s@center@s))
            probes = {}
            for name, deck in tasks.items():
                if not name.startswith(key):
                    continue
                row = pop._read(root/name, deck, bounds, [0.]*3)
                row.pop('field')
                coords = mol.atom_coords()
                if name != key:
                    axis, i = map(int, name.split('-')[-2:])
                    coords.flat[axis] += STEP*FACTORS[i]
                trial = mol.set_geom_(coords, unit='bohr', inplace=False)
                source = json.loads((root/name/'calc.json').read_text())['Molecule']
                t, pair = ecp._matrices(trial, source)
                d = pair('cis{}ur.singlet.iroot0')-pair('scf{}')
                cross = gto.intor_cross('int1e_ovlp', mol, trial)
                overlap = np.sum(center*(cross@d@cross.T))/np.sqrt(norm*np.sum(d*(t@d@t)))
                ref = refs[key]['probes'][key]
                if (not overlap > .99 or row['pair'] != ref['pair']
                        or row['mult'] != ref['mult']):
                    raise ValueError(f'check root continuity at {name}')
                if name == key:
                    if deck != refs[key]['input'] or abs(row['energy']-ref['energy']) > 1.e-10:
                        raise ValueError(f'check central energy at {name}')
                    values = (root/name/'calc.engrad').read_text().splitlines()
                    gradient = [float(v) for v in values if not v.startswith('#')
                                and len(v.split()) == 1][2:]
                probes[name] = dict(row, overlap=float(overlap))
            cases[key] = dict(gradient=gradient, probes=probes)
    return dict(step_bohr=STEP, cases=cases)


def predict(mf, result, native):
    """Propagate a density-source hypothesis to a predicted gradient shift."""
    from electrolites import utd_cpcm
    d = dict(relaxed=result['density'], orbital_response=result['orbital_response'])
    pred, residual = pop.source_test(mf, d, native)
    change = pred-d['relaxed']
    potential = mf.gen_response(hermi=1)(change)
    sc = mf.get_ovlp() @ mf.mo_coeff
    weight = np.zeros_like(sc[0])
    for s, n in enumerate(mf.mol.nelec):
        o, v = mf.mo_coeff[s, :, :n], mf.mo_coeff[s, :, n:]
        dz = 2*(sc[s, :, n:].T @ change[s] @ sc[s, :, :n])
        weight += o @ (o.T @ potential[s] @ o) @ o.T + v @ (dz*mf.mo_energy[s, :n]) @ o.T
    zero = np.zeros_like(change)

    def terms(dm, w):
        return utd_cpcm._cpu_integrals(mf, mf.make_rdm1(), dm, zero, zero, w, ((1., 0.),))
    shift = terms(change, .5*(weight+weight.T))-terms(zero, zero[0])
    return result['gradient']+shift, residual


def audit(data):
    from electrolites import utd_window_grad

    with np.load(pop.DATA) as arrays:
        for key, row in data['cases'].items():
            roots = pop.solve(key)
            out = utd_window_grad.analyze(roots)
            pred, res = predict(roots._scf, out, arrays[key+'_relaxed'])
            analytic = out['gradient'].ravel()
            native = np.array(row['gradient'])
            probes = row['probes']
            axes = list(_axes(key))
            numbers = []
            for axis in axes:
                energies = [probes[f'{key}-{axis}-{i}']['energy'] for i in range(4)]
                slopes, estimate = _slopes(energies, data['step_bohr'])
                numbers.append([*slopes, estimate])
            extrapolated = np.array(numbers)[:, 2]
            yield dict(name=key, axes=axes, numerical=numbers, analytic=analytic.tolist(),
                       energy_error=out['energy']-probes[key]['energy'], source_error=res,
                       analytic_error=float(abs(analytic[axes]-extrapolated).max()),
                       native_error=float(abs(native[axes]-extrapolated).max()),
                       predicted_error=float(abs(pred.ravel()-native).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-orca', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--write', type=Path)
    args = parser.parse_args()
    if args.run_orca:
        for task in inputs():
            ecp.run(args.run_orca, task)
    source = args.extract or args.run_orca
    data = extract(source) if source else json.loads(DATA.read_text())
    if args.write:
        if not source:
            parser.error('--write requires --run-orca or --extract')
        args.write.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')
    for row in audit(data):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
