"""Native magnetic response requests with and without the MP2 correction."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np

from .mp2_density_motion_orca import STRICT
from .mp2_ri_vcd_orca import BACKENDS
from .mp2_vcd import WATER

DATA = Path(__file__).with_name('data')/'mp2_magnetizability_orca7.json'
METHODS = {'hf': 'RHF NoRI', 'hfj': 'RHF RIJONX def2/J', 'hfjk': 'RHF RIJK def2/JK',
           'mp2': 'MP2 NoRI', 'all': 'MP2 NoRI', 'riall': 'RI-MP2 NoRI def2-SVP/C',
           **{k: v+' def2-SVP/C' for k, v in BACKENDS.items()}}
GAUGES = {'common': 'CenterOfNucCharge', 'london': 'GIAO'}


def inputs():
    for key, method in METHODS.items():
        for gauge, ori in GAUGES.items():
            core = 'NoFrozenCore' if key.endswith('all') else 'FrozenCore'
            lines = [f'! {method} {core} ExtremeSCF NoSOSCF NoSym NoAutoStart '
                     'def2-SVP Bohrs', '%maxcore 1100', STRICT, '%method Z_Tol 1e-11 end']
            if not key.startswith('hf'):
                lines.append('%mp2 Density relaxed end')
            lines.extend(['*xyz 0 1', WATER, '*', '%eprnmr', f' Ori {ori}',
                          ' Magnetizability true', ' Tol 1e-10', 'end', ''])
            yield f'{key}-{gauge}', '\n'.join(lines)


def generate(root, exe, workers, *, cases=inputs):
    def run(item):
        key, deck = item
        path = root/key
        path.mkdir(parents=True)
        (path/'calc.inp').write_text(deck)
        with (path/'calc.out').open('w') as stream:
            result = subprocess.run([str(exe.resolve()), 'calc.inp'], cwd=path,
                                    timeout=600, stdout=stream, stderr=subprocess.STDOUT)
        (path/'status').write_text(f'{result.returncode}\n')
        print(key, result.returncode, flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, cases()))


CORE_REJECT = '2nd derivative MP2 calculations with frozen core orbitals are not supported'
GIAO_REJECT = 'GIAO response not implemented for canonical MP2'
REJECT = {'mp2-common': CORE_REJECT, 'mp2-london': CORE_REJECT, 'all-london': GIAO_REJECT}
REFERENCES = {'exact': 'hf', 'riall': 'hf', 'j': 'hfj', 'jk': 'hfjk', 'dedicated': 'hfjk'}


def extract(root, *, cases=inputs):
    """Check both the printed method and whether a property is actually present."""
    import re
    from .magnetizability import _rows

    data = {}
    for key, deck in cases():
        path = root/key
        text = (path/'calc.out').read_text()
        prop = (path/'calc.property.txt').read_text() if (path/'calc.property.txt').exists() else ''
        if (path/'calc.inp').read_text() != deck or 'Program Version 7.0.0' not in text:
            raise ValueError(f'wrong program or input in {path}')
        code = int((path/'status').read_text())
        normal = 'ORCA TERMINATED NORMALLY' in text
        printed = 'MAGNETIZABILITY TENSOR' in text
        if (normal != (key not in REJECT) or printed != (normal and key.endswith('-london'))
                or prop.count('&mag_matrix') != int(printed)):
            raise ValueError(f'unexpected status or property count for {key}')
        row = dict(input=deck, status=code, normal=normal, printed=printed)
        if not normal:
            if (REJECT[key] not in text or
                    'ORCA finished by error termination in MP2 RESPONSE' not in text):
                raise ValueError(f'missing diagnostic for {key}')
            row['diagnostic'] = REJECT[key]
        else:
            if code or 'Magnetizability tensor calculation done' not in text:
                raise ValueError(f'incomplete property request in {path}')
            row['energy'] = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1])
            if printed:
                block = text.split('MAGNETIZABILITY TENSOR')[-1]
                row['method'] = re.search(r'Method\s+: (\w+)', block)[1]
                lines = prop.splitlines()
                start = next(i for i, s in enumerate(lines) if '&mag_matrix' in s)
                row['tensor'] = _rows(lines, start+3, 1)
        data[key] = row
    return data


def compare(data, *, gpu=False):
    """Check energies independently of the property method printed in the output."""
    from pyscf import gto
    from electrolites import mp2_magnetizability as mag
    from .mp2_ri_vcd import ri

    m = gto.M(atom=WATER, basis='def2-svp', unit='Bohr', verbose=0)
    xy = m.atom_charges() @ m.atom_coords()/m.atom_charges().sum()
    for name, deck in inputs():
        if data[name]['input'] != deck:
            raise ValueError(f'stale data for {name}')
    result = {}
    for method in ('exact', 'j', 'jk'):
        mf = ri.solve(m, method=method)
        x = mf.to_gpu() if gpu else mf
        for key in [k for k, hf in REFERENCES.items() if hf == REFERENCES[method]]:
            row = data[key+'-common']
            ref = data[key+'-london']
            scf = data[REFERENCES[key]+'-london']
            calc = mag.kernel(x, origin=xy, frozen=0 if key == 'riall' else 1, auxbasis=ri.PAIR)
            result[key] = dict(
                energy=float(abs(mf.e_tot+calc['e_corr']-row['energy'])),
                native_change=ri.maximum(np.array(ref['tensor'])-scf['tensor']),
                common_correlation=ri.maximum(calc['corr']))
        if method == 'exact':
            calc = mag.kernel(x, origin=xy)
            result['all'] = dict(
                energy=float(abs(mf.e_tot+calc['e_corr']-data['all-common']['energy'])),
                common_correlation=ri.maximum(calc['corr']))
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path)
    cli.add_argument('--folder', type=Path)
    cli.add_argument('--save', type=Path)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--gpu', action='store_true')
    args = cli.parse_args()
    if (args.run or args.save) and not args.folder:
        cli.error('--folder is required with --run or --save')
    if args.run:
        generate(args.folder, args.run, args.workers)
    records = extract(args.folder) if args.folder else json.loads(DATA.read_text())
    errors = compare(records, gpu=args.gpu)
    if args.save:
        args.save.write_text(json.dumps(records, separators=(',', ':'), allow_nan=False)
                             .replace('},', '},\n')+'\n')
    print(json.dumps(errors, indent=2, allow_nan=False))
