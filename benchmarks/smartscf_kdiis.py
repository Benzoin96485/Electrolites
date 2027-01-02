"""ORCA 7.0.0 MO-DIIS and explicit MO-DIIS/BFGS control matrix.

    python -m benchmarks.smartscf_kdiis
    python -m benchmarks.smartscf_kdiis --run DIR --orca /path/to/orca
    python -m benchmarks.smartscf_kdiis --collect DIR

See docs/M1_SMARTSCF_KDIIS.md. Failed iterations are never treated as
converged energies. The independent solver uses benchmarks.smartscf.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

from benchmarks.smartscf import ROUGH, reference
from benchmarks.smartscf_start import inputs as ao_inputs, native, occupied

DATA = Path(__file__).with_name('data') / 'smartscf_kdiis_orca7.json'
SYSTEMS = ('rhf', 'uhf', 'rks', 'uks', 'h2', 'n2')
PRESET = 'SmartSCF(MODIIS-BFGS)'
SADDLES = ('n2-modiis-bfgs-off', 'n2-modiis-bfgs-no-bdiis')
STEP = re.compile(r'^\s*(\d+)\s+(-\d+\.\d{10})\s+(\S+)\s+\S+\s+(\S+)'
                  r'\s+\S+\s+([\w-]+)\s+\S+', re.M)


def inputs():
    def option(text, field):
        return text.replace(' MaxIter', ' '+field+'\n MaxIter')

    for key, text in ao_inputs():
        if key not in SYSTEMS:
            continue
        combined = text.replace(' SmartSCF\n', ' '+PRESET+'\n')
        base = key+'-modiis-bfgs'
        yield key+'-modiis', combined.replace(PRESET, 'SmartSCF(MODIIS)')
        yield base, combined
        yield base+'-off', option(combined, 'SmartBFGS false')
        tag = 'no-bdiis' if key == 'rhf' else base+'-no-bdiis'
        yield tag, option(combined, 'SmartBDIIS false')
        if key not in ('h2', 'n2'):
            yield key+'-nr', combined.replace(PRESET, 'SmartSCF(NR)')
        if key == 'rhf':
            yield 'repeat', combined
            yield 'alias', combined.replace(PRESET, 'SmartSCF(KDIIS-BFGS)')
            yield 'explicit-slash', combined.replace(PRESET, 'SmartSCF(MODIIS/BFGS)')
            yield 'ao-bfgs', combined.replace(PRESET, 'SmartSCF(AODIIS-BFGS)')
            yield 'tight-limit', combined.replace('MaxIter 100', 'MaxIter 150')
            for tag, field in (('mixed', 'SmartAODIIS true'), ('no-camp-king', 'SmartCampKing false'),
                               ('reset', 'SmartResetFreq 1'), ('threshold', 'SmartBFGSStart 1e-12'),
                               ('no-monitor', 'SmartMonitor false')):
                yield tag, option(combined, field)
            yield 'block', option(text, 'SmartAODIIS false\n SmartMODIIS true\n'
                                  ' SmartBFGS true\n SmartBDIIS true')


def parse(folder, inp):
    text = (folder/'calc.out').read_text()
    if (folder/'calc.inp').read_text() != inp or 'Program Version 7.0.0' not in text:
        raise ValueError(f'unexpected input or version in {folder}')
    steps = STEP.findall(text)
    if not steps or [int(s[0]) for s in steps] != list(range(len(steps))):
        raise ValueError(f'incomplete SmartSCF trace in {folder}')
    kinds = [s[4] for s in steps]
    stationary = 0
    for s in reversed(steps[:-1]):
        if s[1] != steps[-1][1] or s[3] != steps[-1][3]:
            break
        stationary += 1
    bfgs = re.search(r'BFGS=ON\s+start: iter>=(\d+)\s+DIIS<=\S+\s+Grad<=(\S+)', text)
    launch = None if not bfgs else [int(bfgs[1]), float(bfgs[2])]
    row = dict(macro=len(steps), opening=kinds[:4], counts=dict(Counter(kinds)),
               ao='AO-DIIS=ON' in text, mo='MODIIS=ON' in text,
               bdiis='BDIIS=ON' in text, bfgs_launch=launch,
               first_gradient=float(steps[0][3]), last_smart_gradient=float(steps[-1][3]),
               last_smart_energy=float(steps[-1][1]), unchanged_tail=stationary,
               no_more_repair=text.count('no further Camp-King repair'),
               max_tail_de=max((abs(float(s[2])) for s in steps[len(steps)-stationary:]), default=0.))
    if 'SmartSCF solve status: MAXITER' in text:
        limit = int(re.search(r'MaxIter (\d+)', inp)[1])
        if len(steps) != limit or 'error termination' not in text:
            raise ValueError(f'inconsistent MAXITER report in {folder}')
        return dict(status='MAXITER', opening_energies=[float(s[1]) for s in steps[:4]],
                    opening_gradients=[float(s[3]) for s in steps[:4]],
                    restored='restoring orbitals before rejected BFGS/BDIS step' in text, **row)
    if 'SCF CONVERGED AFTER' not in text or 'ORCA TERMINATED NORMALLY' not in text:
        raise ValueError(f'unrecognized ORCA termination in {folder}')
    status = 'SmartSCF' if 'SMARTSCF CONVERGED AFTER' in text else 'continuation'
    energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[1])
    return dict(status=status, energy=energy, **row)


def collect(directory, exe=None):
    rows = {}
    for key, text in inputs():
        folder = directory/key
        if exe:
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(text)
            with (folder/'calc.out').open('w') as out:
                # Some controls exhaust their macroiteration budget. The
                # parser requires a complete trace and specific termination.
                subprocess.run([exe, 'calc.inp'], cwd=folder, stdout=out, stderr=subprocess.STDOUT)
        rows[key] = parse(folder, text)
        if key in SADDLES:
            if exe:
                with (folder/'conversion.log').open('w') as log:
                    subprocess.run([exe.with_name('orca_2json'), 'calc.gbw'], cwd=folder,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
            rows[key]['occupied'] = occupied(reference(ROUGH['N2']).mol, folder)
    return dict(program='ORCA 7.0.0', units='Eh', rows=rows)


def report(archive):
    print('control                       status        macro tail    energy (Eh)')
    for name, row in archive['rows'].items():
        result = f"{row['energy']:.12f}" if 'energy' in row else '  --'
        print(f"{name:30s}{row['status']:15s}{row['macro']:4d}{row['unchanged_tail']:5d}    {result}")
    for name in SADDLES:
        print(name, json.dumps(native('n2', archive['rows'][name]), allow_nan=False))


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
