"""Reproduce the GFN0-specific xTB 6.8.0 --cosmo pathway.

Use --run /path/to/otool_xtb or --orca /path/to/orca with separate
empty --work directories. With neither option, replay the standalone
archive and assess the derivative and charge-limiting predictions.
"""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import re

import numpy as np

from benchmarks import gfn0 as gas, gfn0_alpb as alpb, xtb_orca
from electrolites.gfn0_data import xtb_cosmo_parameters

ARCHIVE = gas.ARCHIVE.with_name('gfn0_cosmo.json')
ORCA = gas.ARCHIVE.with_name('gfn0_cosmo_orca.json')
DIELECTRICS = ('1.001', '2.0', '4.5', '80.2', '10000.0', 'infinity')


def cases():
    out = {key: row for key, row in alpb.cases().items()
           if not key.startswith('rb_') and row[1] != 'gas'}
    for name, s in alpb.FD:
        for h in (-.0005, -.00025, .00025, .0005):
            out[f'{name}_{s}_{h}'] = out[f'{name}_{s}'][0], s, h
    for eps in DIELECTRICS:
        for name in ('water', 'oh', 'ammonium', 'formaldehyde'):
            out[f'{name}_{eps}'] = gas.cases()[name], eps, 0.
    return out


def driver_cases():
    # The water driver control and its six displacements already live
    # in the shared xtb_orca7 archive.
    for key, sol in [('formaldehyde', 'acetonitrile'), ('amidogen', 'water'),
                     ('ammonium', 'water')]:
        yield key, 0, 'cosmo', sol, False, False


def solvent(arg):
    return float(arg) if arg[0].isdigit() else arg


def record(args):
    if args.orca:
        def run(case):
            return xtb_orca.evaluate(case, args.work, args.orca.resolve())
        with ThreadPoolExecutor(args.jobs) as pool:
            records = dict(pool.map(run, driver_cases()))
        args.out.write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')
        return
    systems = cases()

    def one(key):
        folder = args.work/key
        case, name, move = systems[key]
        options = case, name, move, 'cosmo'
        if args.run:
            gas.execute(args.run.resolve(), folder, *options)
        data = gas.extract(folder, *options)
        text = (folder/'run.out').read_text()
        if not re.search(r'Solvation model:\s+COSMO\b', text):
            raise ValueError(f'wrong solvent path in {folder}')
        parameter, = re.findall(r'Parameter file\s+internal (\S+)', text)
        return key, dict(data, parameter=parameter)

    with ThreadPoolExecutor(args.jobs) as pool:
        gas.write(args.out, dict(pool.map(one, systems)))


def load(path=ARCHIVE):
    archive = json.loads(path.read_text())
    records = archive['cases']
    systems = cases()
    if archive['version'] != gas.VERSION or records.keys() != systems.keys():
        raise ValueError('incomplete archive or wrong xTB version')
    for key, args in systems.items():
        if records[key]['sha256'] != gas.digest(*args, 'cosmo'):
            raise ValueError(f'stale --cosmo reference for {key}')
    return records


def replay(path, device, fd):
    from electrolites.gfn0 import GFN0

    records = load(path)
    stats = {k: {} for k in ('molecules', 'atoms', 'separated pairs', 'external FD5',
                              'native FD5')}
    for key, (case, s, move) in cases().items():
        if move:
            continue
        ref = records[key]
        name = solvent(s)
        pars = xtb_cosmo_parameters(name)
        driver = partial(GFN0, device=device, model='xtb-cosmo', solvent=name)
        mf = driver(gas.molecule(case)).run()
        gradient = mf.gradient()
        if fd:
            h = alpb.fixed_surface_step(case, s, parameters=pars)
            stats['native FD5'][key] = {'h=.001': gas.direction(case, driver, gradient),
                                        'fixed mask': gas.direction(case, driver, gradient, h)}
        err = gas.errors(mf, gradient, ref)
        if len(mf.z) == 1:
            terms = alpb.ion(mf.basis.symbols[0], mf.charge, name, parameters=pars)
            omitted = sum(terms[k] for k in ('electrostatic', 'electrostatic_solvation',
                                             'hydrogen_bond'))
            stats['atoms'][key] = dict(energy=err['energy'],
                                       residual=abs(mf.e_tot-ref['energy']-omitted))
            continue
        direct, response, hb = alpb.discrepancy(mf)
        err['hbond'] = abs(hb).max()
        err['residual'] = np.abs(gradient-ref['gradient']-direct-response-hb).max()
        if f'{key}_0.001' in records:
            f = alpb.external_fd(records, key)
            fine = alpb.external_fd(records, key, .00025)
            print('x component', key, 'native', gradient[1, 0], 'printed', ref['gradient'][1][0],
                  'FD5', f, fine, 'direct', direct[1, 0], 'response', response[1, 0])
            stats['external FD5'][key] = dict(native=abs(f-gradient[1, 0]),
                                              fine_native=abs(fine-gradient[1, 0]),
                                              external=abs(f-ref['gradient'][1][0]),
                                              fine_external=abs(fine-ref['gradient'][1][0]))
        if key.startswith('pair_'):
            distance = np.linalg.norm(mf.xyz[0]-mf.xyz[1])
            e, g0, gs = alpb.pair(mf.basis.symbols[0], mf.charge//2, name, distance,
                                  parameters=pars)
            stats['separated pairs'][key] = dict(external_dE=abs(e-ref['terms']['electrostatic']),
                                                  external_dg=abs(g0-ref['gradient'][1][2]),
                                                  native_dg=abs(gradient[1, 2]-g0-gs))
        else:
            stats['molecules'][key] = err
            status = mf.charge_stability()
            if not status.stable:
                print('negative EEQ curvature', key, status.eigenvalues[0])
    for group, rows in stats.items():
        if rows:
            print(device, group, len(rows))
            gas.summarize(rows)
    return stats


def main():
    args = gas.parser(__doc__, ARCHIVE, orca_archive=ORCA)
    if args.run or args.extract or args.orca:
        record(args)
    else:
        replay(args.out, args.device, args.fd)


if __name__ == '__main__':
    main()
