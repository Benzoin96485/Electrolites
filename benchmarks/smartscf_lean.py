"""ORCA 7.0.0 LeanSCFStart and Lean2AH controls, with offline UHF audit.

    python -m benchmarks.smartscf_lean
    python -m benchmarks.smartscf_lean --run DIR --orca /path/to/orca
    python -m benchmarks.smartscf_lean --collect DIR

The ORCA launcher can exit successfully even after a fatal LEANSCF error.
The output and the whole input are checked before retaining any energy.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from benchmarks.smartscf import ROUGH, reference
from benchmarks.smartscf_kdiis import STEP
from benchmarks.smartscf_start import inputs as ao_inputs, native, occupied

DATA = Path(__file__).with_name('data') / 'smartscf_lean_orca7.json'
REFERENCE = {name.lower()+'-pure-diis': spec for name, spec in ROUGH.items()}


def inputs():
    for key, text in ao_inputs():
        if key == 'rhf_alias':
            continue
        for opening in ('LeanSCFStart', 'Lean2AH'):
            deck = text.replace(' SmartSCF\n', ' '+opening+'\n')
            yield key+'-'+opening.lower(), deck
            if opening == 'Lean2AH' and key != 'rhf':
                yield key+'-pure-diis', deck.replace(' Lean2AH', ' NoSOSCF Lean2AH')
            if key != 'rhf':
                continue
            for tag, threshold in (('early', '1'), ('late', '1e-12')):
                yield key+'-'+opening.lower()+'-'+tag, deck.replace(
                    '%scf\n', '%scf\n SmartHandoverThresh '+threshold+'\n')
            if opening == 'Lean2AH':
                yield 'rhf-pure-diis', deck.replace(' Lean2AH', ' NoSOSCF Lean2AH')
                yield 'rhf-repeat', deck
                xyz = deck[deck.index('* xyz'):]
                for stage in ('Lean2AH', 'NoSOSCF Lean2AH', 'LeanSCFStart', 'NoSmartSCF'):
                    yield 'rhf-simple-'+stage.lower().replace(' ', '-'), '! HF def2-SVP '+stage+'\n'+xyz
                yield 'rhf-small-budget', deck.replace(' MaxIter 100', ' MaxIter 3')


def parse(folder, deck):
    text = (folder/'calc.out').read_text()
    if (folder/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in text:
        raise ValueError(f'unexpected ORCA version or input in {folder}')
    threshold = re.search(r'SmartHandoverThresh\s+\.{4}\s+(\S+)', text)
    switch = re.search(r'HANDOVER TO SMARTSCF AFTER ITER\s+(\d+)', text)
    smart = re.search(r'SmartSCF solve status: (\w+)', text)
    steps = STEP.findall(text)
    row = dict(threshold=float(threshold[1]) if threshold else None,
               handover=int(switch[1]) if switch else None,
               smart_steps=len(steps), smart_status=smart[1] if smart else None,
               failed_ah=text.count('AH micro solve failed'))
    if switch:
        if not steps:
            raise ValueError(f'missing SmartSCF steps in {folder}')
        row['first_smart'] = steps[0][4]
        row['last_smart_energy'] = float(steps[-1][1])
        row['last_smart_gradient'] = float(steps[-1][3])
    if 'Continuing with TRAH machinery' in text:
        row['resume'] = 'TRAH'
    elif 'Continuing with LeanSCF/SOSCF machinery' in text:
        last = text.split('Continuing with LeanSCF/SOSCF machinery')[-1]
        first = re.search(r'^\s*1\s+(-\d+\.\d+)\s+\S+\s+\S+\s+\S+\s+(\S+)', last, re.M)
        row.update(resume='SOSCF' if 'S-O-S-C-F' in last else 'DIIS',
                   restart_energy=float(first[1]), restart_residual=float(first[2]))
    if 'error termination in LEANSCF' in text:
        if 'FATAL ERROR ENCOUNTERED' in text and 'LAPACK ERROR' in text:
            return dict(status='LAPACK', routine=re.search(r'Routine:\s+(\w+)', text)[1],
                        info=int(re.search(r'Info code:\s+(-?\d+)', text)[1]), **row)
        if row['smart_status'] == 'MAXITER' or 'SCF NOT CONVERGED AFTER' in text:
            return dict(status='MAXITER', **row)
    converged = re.search(r'(SMART)?SCF CONVERGED AFTER\s+(\d+)', text)
    if not converged or 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError(f'unrecognized ORCA termination in {folder}')
    energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[1])
    return dict(status='SmartSCF' if converged[1] else row.get('resume', 'LeanSCF'),
                cycles=int(converged[2]), energy=energy, **row)


def collect(directory, exe=None):
    rows = {}
    for name, text in inputs():
        folder = directory/name
        if exe:
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(text)
            with (folder/'calc.out').open('w') as out:
                subprocess.run([exe, 'calc.inp'], cwd=folder, stdout=out, stderr=subprocess.STDOUT)
        row = rows[name] = parse(folder, text)
        if name in REFERENCE and 'energy' in row:
            if exe:
                with (folder/'conversion.log').open('w') as log:
                    subprocess.run([exe.with_name('orca_2json'), 'calc.gbw'], cwd=folder,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
            row['occupied'] = occupied(reference(REFERENCE[name]).mol, folder)
    return dict(program='ORCA 7.0.0', units='Eh', rows=rows)


def report(archive):
    print('control                            handover   status       E (Eh)')
    for key, row in archive['rows'].items():
        energy = f"{row['energy']:.12f}" if 'energy' in row else '--'
        print(f"{key:36s}{row['handover'] or '-':>4}      {row['status']:13s}{energy}")
    for key in REFERENCE:
        row = archive['rows'][key]
        if 'occupied' in row:
            print(key, json.dumps(native(key.split('-')[0], row), allow_nan=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument('--run', type=Path)
    source.add_argument('--collect', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--data', type=Path, default=DATA)
    opts = cli.parse_args()
    if opts.run and not opts.orca:
        cli.error('--run requires --orca')
    if opts.run or opts.collect:
        result = collect(opts.run or opts.collect, opts.orca.resolve() if opts.run else None)
        opts.data.write_text(json.dumps(result, indent=1, allow_nan=False)+'\n')
    report(json.loads(opts.data.read_text()))
