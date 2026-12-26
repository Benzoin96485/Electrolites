"""CSF-ROPT2 numerical gradients and ORCA 7.0.0 displaced-SCF controls.

    python -m benchmarks.csf_ropt2_gradient
    python -m benchmarks.csf_ropt2_gradient --gpu
    python -m benchmarks.csf_ropt2_gradient --gpu --cache-jk
    python -m benchmarks.csf_ropt2_gradient --controls
    python -m benchmarks.csf_ropt2_gradient --write-inputs DIR
    python -m benchmarks.csf_ropt2_gradient --phase-seeds DIR
    python -m benchmarks.csf_ropt2_gradient --collect DIR --output data.json
"""
import argparse
import json
from pathlib import Path
import re
from time import perf_counter

import numpy as np

from benchmarks import csf_cepa0, csf_ch_branch
from benchmarks.csf_ropt2 import collect, reference
from electrolites import csf_ropt2

DATA = Path(__file__).with_name('data')/'csf_ropt2_gradient_orca7.json'
GRADIENTS = ('gradient', 'gradientfine', 'gradientcepa')
CEPA = {'ch': [(0, 2)], 'lih': [(0, 2)], 'h4': [(i, j) for i in range(4) for j in range(3)]}
POINTS = ('hnobase', 'hnomode', 'hnoenergy', 'hnoboth', 'hnoctrl')
ENGRAD = ('chgrad0', 'chgrad1', 'h4grad0', 'h4grad1', 'chgradjk0', 'chgradjk1')


def _gradient(folder, item):
    text = (folder/'calc.out').read_text()
    if 'CARTESIAN GRADIENT (NUMERICAL)' not in text or 'Central differences' not in text:
        raise ValueError(f'expected a numerical gradient in {folder}')
    step = float(re.search(r'Numerical increment\s*\.\.\.\s*(\S+) bohr', text)[1])
    engrad = (folder/'calc.engrad').read_text().split('# The atomic numbers')[0]
    n, e, *values = [float(s) for s in engrad.splitlines() if s.strip() and not s.startswith('#')]
    if step != .005 or abs(e-item['e_tot']) > 1.e-9 or len(values) != 3*n:
        raise ValueError(f'unexpected engrad data in {folder}')
    item.update(step=step, gradient=np.asarray(values).reshape(-1, 3).tolist())


def _failure(folder, message):
    text = (folder/'calc.out').read_text()
    if 'ORCA TERMINATED NORMALLY' in text or message not in text:
        raise ValueError(f'unexpected termination in {folder}')
    return dict(deck=(folder/'calc.inp').read_text(), diagnostic=message)


def collect_all(root):
    runs = {name: collect(root/name) for name in GRADIENTS+POINTS+csf_ch_branch.GROUPS}
    runs['cepactrl'] = csf_cepa0.collect(root/'cepactrl')
    for group in GRADIENTS:
        for name, item in runs[group]['cases'].items():
            _gradient(root/group/name, item)
    for group in POINTS:
        for name, item in runs[group]['cases'].items():
            text = (root/group/name/'calc.out').read_text()
            mode = re.search(r'Convergence Check Mode ConvCheckMode\s+\.+\s+(\S+)', text)
            cycles = re.search(r'SCF CONVERGED AFTER\s+(\d+) CYCLES', text)
            orbital = re.search(r'Last Orbital Gradient\s+\.+\s+(\S+)', text)
            item.update(mode=mode[1], cycles=int(cycles[1]), orbital_gradient=float(orbital[1]))
    failed = {
        'gradienttight': {
            name: _failure(root/'gradienttight'/name, 'SCF NOT CONVERGED AFTER 599 CYCLES')
            for name in runs['gradientfine']['cases']},
        'cepa': {
            name: _failure(root/'cepa'/name, 'only implemented for RIJK-MP2 or NumGrad')
            for name in ENGRAD}}
    return dict(runs=runs, failed=failed)


def write_inputs(data, root):
    runs = {k: v['cases'] for k, v in data['runs'].items()}
    for group, cases in {**data['failed'], **runs}.items():
        for name, item in cases.items():
            folder = root/group/name
            folder.mkdir(parents=True, exist_ok=True)
            (folder/'calc.inp').write_text(item['deck'])


def cepa_pair(data, name, atom, axis):
    """Differentiate small-block alternatives at the same ORCA orbitals."""
    archive = data['runs']['cepactrl']
    energies = []
    for sign in 'pm':
        key = f'{name}{atom}{axis}{sign}'
        item = archive['cases'][key]
        mf, ref, kw = reference(archive, key)
        block = csf_cepa0._small_block(mf, ref, kw['auxbasis'])
        for label in ('a', 'v'):
            np.testing.assert_allclose(block[label], item['block'][label], atol=1.e-10, rtol=0)
        linear, multiply, stored = csf_cepa0.algebra(block)
        out = csf_ropt2.kernel(mf, ref, internal='cepa0', **kw)
        base = out['e_ref']+out['e_ext']
        if (abs(linear-out['e_cepa0']) > 1.e-10
                or abs(stored-item['e_internal']) > 1.e-10
                or abs(base+stored-item['e_tot']) > 1.e-9):
            raise AssertionError(key)
        energies.append(np.array([item['e_tot'], base+linear, base+multiply, base+stored]))
    center = data['runs']['gradientcepa']['cases'][name]
    return (energies[0]-energies[1])/(2*center['step'])


def controls(data):
    """Audit ORCA single points without changing their occupied orbitals."""
    for group in POINTS:
        archive = data['runs'][group]
        worst, largest = 0., 0.
        for name, item in archive['cases'].items():
            mf, ref, options = reference(archive, name)
            # Permit a loose SCF here only to measure its stationarity error.
            out = csf_ropt2.kernel(mf, ref, stationarity_tol=.01, **options)
            worst = max(worst, abs(out['e_tot']-item['e_tot']))
            largest = max(largest, out['residual'])
        print(f'{group} fixed-orbital max energy difference {worst:.3g} Eh, '
              f'max SCF orbital gradient {largest:.3g} Eh')
        if worst > 1.e-9:
            raise AssertionError(group)
        for name in sorted(k[:-1] for k in archive['cases'] if k.endswith('p')):
            plus, minus = (archive['cases'][name+t]['e_tot'] for t in 'pm')
            print(f'   {name} {(plus-minus)/.01: .10f} Eh/bohr')
    print('CEPA controls, Eh/bohr     NumGrad     ORCA pair        linear       product       storage')
    for name, coords in CEPA.items():
        gradient = data['runs']['gradientcepa']['cases'][name]['gradient']
        for atom, axis in coords:
            g = gradient[atom][axis]
            pair, linear, multiply, stored = cepa_pair(data, name, atom, axis)
            print(f'{name}{atom}{axis} {g:29.9f} {pair:13.9f} {linear:13.9f} '
                  f'{multiply:13.9f} {stored:13.9f}')
            # ORCA enforces translation on the final atom of H4. The
            # single points displace that atom explicitly.
            tolerance = 2.e-6 if atom == 3 else 3.e-7
            if abs(g-stored) > tolerance or abs(pair-stored) > 1.e-8 or abs(g-linear) < 1.e-4:
                raise AssertionError(name)
    csf_ch_branch.controls(data['runs'])


def torque(mol, grad):
    return float(np.linalg.norm(np.cross(mol.atom_coords(), grad).sum(0)))


def compare(data, gpu=False, cache_jk=False):
    """Same second-order stencil, independently relaxed CSF at each point."""
    for group in GRADIENTS:
        if gpu and group != 'gradientfine':
            continue
        archive = data['runs'][group]
        print(f'{group} differences in Eh/bohr, torques in Eh')
        print('case                  max |dG|  torque ORCA    torque EL    overlap   max residual   cycles   seconds')
        for name, item in archive['cases'].items():
            if gpu and name not in ('ch_exact', 'ch2t_ri', 'lih', 'hnos_ri_fc_cisd'):
                continue
            mf, ref, options = reference(archive, name, gpu)
            if 'DoCEPA true' in item['deck']:
                options['internal'] = 'cepa0'
            start = perf_counter()
            result = csf_ropt2.numerical_gradient(
                mf, ref, step=item['step'], order=2, return_info=True,
                cache_jk=cache_jk, **options)
            elapsed = perf_counter()-start
            cycles = sum(s['cycles'] for s in result['samples'])
            gradient = result['gradient']
            error = float(abs(gradient-item['gradient']).max())
            t0, t1 = (torque(mf.mol, g) for g in (item['gradient'], gradient))
            print(f"{name:20} {error:9.3g} {t0:12.3g} {t1:12.3g} "
                  f"{result['min_overlap']:10.6f} {result['max_residual']:14.3g} "
                  f"{cycles:8d} {elapsed:9.3f}", flush=True)
            if gpu and cache_jk:
                cpu_mf, cpu_ref, kw = reference(archive, name)
                cpu = csf_ropt2.numerical_gradient(cpu_mf, cpu_ref, step=item['step'], order=2, **kw)
                delta = float(abs(cpu-gradient).max())
                print(f'    maximum difference from uncached CPU {delta:.3g} Eh/bohr', flush=True)
                if delta > 3.e-8:
                    raise AssertionError(f'CPU/GPU disagreement in {name}')
            if group == 'gradientcepa':
                for atom, axis in CEPA[name]:
                    linear = cepa_pair(data, name, atom, axis)[1]
                    if abs(gradient[atom, axis]-linear) > 1.e-6:
                        raise AssertionError(f'CEPA linear derivative mismatch for {name}')
            if group == 'gradientfine' and error > 2.e-6:
                raise AssertionError(name)
            if result['min_overlap'] < .995 or result['max_residual'] > 1.1e-10:
                raise AssertionError(f'poor tracking in {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write-inputs', type=Path)
    group.add_argument('--phase-seeds', type=Path)
    group.add_argument('--collect', type=Path)
    group.add_argument('--gpu', action='store_true')
    group.add_argument('--controls', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cache-jk', action='store_true')
    args = parser.parse_args()
    if args.phase_seeds:
        csf_ch_branch.phase_seeds(args.phase_seeds)
        return
    if args.collect:
        if not args.output:
            parser.error('--collect needs --output')
        data = collect_all(args.collect)
        args.output.write_text(json.dumps(data, separators=(',', ':'))+'\n')
        return
    data = json.loads(DATA.read_text())
    if args.write_inputs:
        write_inputs(data, args.write_inputs)
        return
    if not args.gpu:
        controls(data)
    if not args.controls:
        compare(data, args.gpu, args.cache_jk)


if __name__ == '__main__':
    main()
