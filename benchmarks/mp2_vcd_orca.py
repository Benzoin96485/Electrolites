"""Rebuild or replay ORCA 7 controls for analytic conventional MP2 derivatives.

    python -m benchmarks.mp2_vcd_orca --write /path/to/fresh-scratch
    python -m benchmarks.mp2_vcd_orca --read /path/to/outputs --save archive.json
    python -m benchmarks.mp2_vcd_orca [--gpu]

Run orca calc.inp > calc.out separately inside each generated subdirectory.
The two AnFreq MP2 jobs deliberately test a documented coverage boundary.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.mp2_vcd import PEROXIDE, reference
from benchmarks.vibrations import hessian_data
from electrolites import mp2_vcd, vibrations

DATA = Path(__file__).with_name('data')/'mp2_vcd_orca7.json'
SCF = ('%scf ConvCheckMode 0 TolE 1e-12 TolG 1e-8 TolErr 1e-9 TolX 1e-8 '
       'TolMaxP 1e-9 TolRMSP 1e-10 MaxIter 180 end')
REJECT = 'MP2 analytic Hessian calculations are not implemented'


def inputs():
    def deck(method, job, basis='cc-pVDZ', *, vcd=False, core=False, mode='', step=None):
        tight = mode in ('scf', 'strict')
        keywords = 'ExtremeSCF NoSOSCF' if tight else 'VeryTightSCF'
        fc = 'FrozenCore' if core else 'NoFrozenCore'
        rows = [f'! {method} NoRI {fc} {keywords} NoSym NoAutoStart {basis} {job} Bohrs']
        if tight:
            rows.append(SCF)
        if mode:
            rows.append('%method Z_Tol '+('3e-5' if mode == 'scf' else '1e-11')+' end')
        if vcd:
            rows.extend(['%freq', '  doVCD true', 'end'])
        if step is not None:
            rows.append(f'%freq Increment {step} end')
        return '\n'.join([*rows, '*xyz 0 1', PEROXIDE, '*', ''])

    out = {'mp2an': deck('MP2', 'AnFreq', 'STO-3G'),
           'mp2anvcd': deck('MP2', 'AnFreq', 'STO-3G', vcd=True),
           'hf-anvcd': deck('RHF', 'AnFreq', 'STO-3G', vcd=True)}
    for mode in ('', 'scf', 'zfix', 'strict'):
        name = mode or 'grad'
        out['cc'+name] = deck('MP2', 'EnGrad', mode=mode)
        if mode in ('', 'strict'):
            key = 'cccoregrad' if not mode else 'ccstrictcore'
            out[key] = deck('MP2', 'EnGrad', mode=mode, core=True)
        for k in ((1, 2, 4, 8) if mode == 'strict' else (1,)):
            key = 'ccnum'+mode+(str(k) if mode == 'strict' else '')
            out[key] = deck('MP2', 'NumFreq', mode=mode, step=.005/k if mode else None)
    return out


def extract(directory):
    records = {}
    for name, deck in inputs().items():
        path = directory/name
        text = (path/'calc.out').read_text()
        if (path/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in text:
            raise ValueError(f'input or release mismatch in {path}')
        normal = 'ORCA TERMINATED NORMALLY' in text
        spectrum = 'VCD-Intensity' in text
        rejected = name.startswith('mp2an')
        if (rejected != (REJECT in text) or normal == rejected or spectrum != (name == 'hf-anvcd')
                or (path/'calc.hess').is_file() != (normal and 'Freq' in deck)):
            raise ValueError(f'wrong termination or property in {path}')
        record = dict(input=deck, normal=normal, vcd=spectrum)
        if rejected:
            record['diagnostic'] = REJECT
        if 'EnGrad' in deck:
            raw = [float(row) for row in (path/'calc.engrad').read_text().splitlines()
                   if not row.startswith('#') and len(row.split()) == 1]
            gradient = raw[2:]
            if raw[0] != 4 or len(gradient) != 12:
                raise ValueError(f'incomplete gradient in {path}')
            record.update(gradient=gradient, energy=raw[1])
        elif 'NumFreq' in deck:
            hess = (path/'calc.hess').read_text()

            def rows(section):
                return hess.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()[1:]

            record.update(hessian_data(path, deck, rows))
            apt = np.array([line.split() for line in rows('dipole_derivatives')], float)
            if apt.shape != (12, 3):
                raise ValueError(f'incomplete APT in {path}')
            record['apt'] = apt.tolist()
        records[name] = record
    return records


def compare(data, gpu=False):
    mf = reference(basis='cc-pvdz')
    scf_energy = mf.e_tot
    if gpu:
        mf = mf.to_gpu()
    result = mp2_vcd.kernel(mf)
    core = mp2_vcd.tensors(mf, frozen=2)
    h = result['hessian'].transpose(0, 2, 1, 3).reshape(12, 12)
    apt = result['apt'].reshape(12, 3)
    errors = {}
    for name, deck in inputs().items():
        r = data[name]
        if r['input'] != deck:
            raise ValueError(f'stale input for {name}')
        if 'gradient' in r:
            ref = core if 'core' in name else result
            errors[name] = dict(gradient=float(abs(ref['gradient'].ravel()-r['gradient']).max()),
                                energy=abs(scf_energy+ref['e_corr']-r['energy']))
        elif 'apt' in r:
            obs = np.zeros_like(h)
            obs[np.triu_indices(len(h))] = np.concatenate(r['hessian_upper'])
            obs = obs+np.triu(obs, 1).T
            freq = vibrations.ir_modes(mf.mol, result['hessian'], result['apt'],
                                        mass=r['mass'])['frequency']
            errors[name] = dict(hessian=float(abs(obs-h).max()),
                                apt=float(abs(r['apt']-apt).max()),
                                frequency=float(abs(freq-r['frequency'][-6:]).max()))
    return errors


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--read', type=Path)
    cli.add_argument('--save', type=Path)
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    if args.save and not args.read:
        cli.error('--save requires --read')
    if args.write:
        args.write.mkdir(parents=True)
        for key, text in inputs().items():
            path = args.write/key
            path.mkdir()
            (path/'calc.inp').write_text(text)
        return
    data = extract(args.read) if args.read else json.loads(DATA.read_text())
    if args.save:
        args.save.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))
                             .replace('],[', '],\n[').replace('},', '},\n')+'\n')
    print(json.dumps(compare(data, args.gpu), allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
