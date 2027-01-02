"""ORCA 7 HF Raman control. Check the property completion markers and return code."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from benchmarks.composite_3c_raman_orca import tasks

DATA = Path(__file__).with_name('data')/'composite_3c_raman_mode_orca7.json'


def inputs():
    base = next(text for _, key, text in tasks() if key == 'water_hf')
    for method, token in [('hf3c', 'HF-3c'), ('minix', 'RHF MINIX NoRI NoCOSX'),
                          ('svp', 'RHF def2-SVP NoRI NoCOSX')]:
        text = base.replace('HF-3c', token)
        yield method+'_auto', text.replace('SCFMode Direct ', '')
        if method == 'hf3c':
            yield method+'_direct', text
        else:
            yield method+'_conventional', text.replace('SCFMode Direct ', 'SCFMode Conventional ')


def measure(root, key, text, exe):
    directory = root/key
    inp, log = directory/'calc.inp', directory/'calc.out'
    saved = directory/'returncode.txt'
    if exe is not None:
        directory.mkdir(parents=True)
        inp.write_text(text)
        with log.open('w') as stream:
            job = subprocess.run([exe.resolve(), 'calc.inp'], cwd=directory, stdout=stream,
                                 stderr=subprocess.STDOUT)
        saved.write_text(str(job.returncode)+'\n')
    output = log.read_text()
    if (inp.read_text() != text or 'Program Version 7.0.0' not in output
            or 'SCF CONVERGED AFTER' not in output):
        raise ValueError(f'incomplete SCF for {key}')
    energy, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', output)
    mode, = re.findall(r'SCF integral mode\s+SCFMode\s+\.+\s+(\w+)', output)
    return dict(input=text, returncode=int(saved.read_text()), mode=mode, energy=float(energy),
                normal='ORCA TERMINATED NORMALLY' in output, spectrum='RAMAN SPECTRUM' in output,
                property_error='error termination in PROPERTIES' in output,
                ilist4='Conv selected with HF exchange needed but ILIST4 passed==0' in output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--out', type=Path, default=DATA)
    args = p.parse_args()
    rows = {}
    for key, text in inputs():
        rows[key] = measure(args.directory, key, text, args.orca)
        print(key, rows[key]['mode'], rows[key]['returncode'], rows[key]['normal'], flush=True)
    args.out.write_text(json.dumps(dict(program='ORCA 7.0.0', cases=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
