"""Reproduce the optional water C-PCM/DRACO frequency and translation controls.

Needs local DRACO data. --orca supplies a licensed ORCA 7 executable for
a new run. Without it only exact-input replay from a scratch tree is used.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import numpy as np
from pyscf import gto, scf

from benchmarks.draco_orca import cases, deck, parse, run
from benchmarks.vibrations import hessian_data
from electrolites import draco, draco_hessian


def _read(path, inp):
    output = (path/'case.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in output or 'Program Version 7.0.0' not in output:
        raise ValueError(f'incomplete ORCA 7 calculation at {path}')
    text = (path/'case.hess').read_text()

    def rows(section):
        return text.split('$'+section+'\n')[1].split('\n\n')[0].splitlines()[1:]

    data = hessian_data(path, inp, rows)
    h = np.zeros((9, 9))
    for i, values in enumerate(data['hessian_upper']):
        h[i, i:] = h[i:, i] = values
    apt = np.array([line.split() for line in rows('dipole_derivatives')], float)
    return data, h, apt


def _compare(folder, executable, workers):
    case = dict(cases('eeq', True))['eeq-cpcm-water-water']

    def prepare(name, inp, guard=False):
        path = folder/name
        if executable:
            try:
                run(executable, path, inp)
            except subprocess.CalledProcessError:
                if not guard:
                    raise
        if (path/'case.inp').read_text() != inp:
            raise ValueError(f'changed ORCA input in {path}')
        return path

    guard = prepare('Freq', deck(case).replace('EnGrad', 'Freq'), guard=True)
    if 'Analytic Hessian is not available' not in (guard/'case.out').read_text():
        raise ValueError('expected the ORCA 7.0.0 analytical DRACO frequency guard')
    for step in (.005, .0025, .00125, .000625, .0003125):
        title = 'NumFreq' if step == .005 else f'Num{step}'

        def numerical(name, trans):
            suffix = '' if name == 'NumFreq' else (
                f'\n%freq CentralDiff true Increment {step} TransInvar {trans} end')
            inp = deck(case).replace('EnGrad', 'NumFreq'+suffix)
            return _read(prepare(name, inp), inp)

        data, h, apt = numerical(title, 'true')
        mol = gto.M(atom=list(zip(data['atoms'], data['bohr'])), unit='Bohr',
                    basis='def2-svp', verbose=0)
        mf = draco.attach(scf.RHF(mol), 'water', eps=80.151, width_table='jpcb2005',
                          switch_cutoff=1.e-7)
        mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=175)
        result = draco_hessian.vibrational(mf, mass=data['mass'])
        matrix = result['hessian'].transpose(0, 2, 1, 3).reshape(9, 9)
        fd = draco_hessian.analyze(mf, method='gradient', step=step, strict_surface=False)
        fd_matrix = fd['hessian'].transpose(0, 2, 1, 3).reshape(9, 9)
        row = dict(step=step, points=result['points'], switches=len(fd['surface_changes']),
                   response_numfreq=abs(matrix-h).max(), response_stencil=abs(matrix-fd_matrix).max(),
                   apt=abs(apt-result['dipole_derivative'].reshape(9, 3)).max(),
                   frequency=abs(result['modes']['all_frequencies']-data['frequency'][6:]).max())
        if step in (.005, .00125):
            row['transinvar_change'] = abs(numerical(f'Full{step}', 'false')[1]-h).max()
        if step in (.005, .00125, .000625):
            def gradient(job):
                index, sign = job
                x = np.array(data['bohr'])
                x.flat[index] += sign*step
                geom = '; '.join(symbol+' '+' '.join(f'{v:.13f}' for v in xyz)
                                 for symbol, xyz in zip(data['atoms'], x))
                inp = deck(case, geom).replace('! HF', '! Bohrs HF')
                return parse(prepare(f'direct{step}_{index}_{sign}', inp), case)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                values = list(pool.map(gradient, [(i, s) for i in range(9) for s in (1, -1)]))
            gradients = np.array([v['gradient'] for v in values]).reshape(9, 2, 9)
            direct = (gradients[:, 0]-gradients[:, 1])/(2.*step)
            sym = .5*(direct+direct.T)
            # Explicitly test the hypothesis that the last atom's rows
            # were reconstructed by translation before symmetrization.
            direct[6:] = -direct[:3]-direct[3:6]
            row.update(direct_points=sorted({v['points'] for v in values}),
                       response_engrad=abs(matrix-sym).max(), numfreq_engrad=abs(h-sym).max(),
                       numfreq_translated=abs(h-.5*(direct+direct.T)).max())
        print(json.dumps(row), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--workers', type=int, default=1)
    args = cli.parse_args()
    _compare(args.folder, args.orca.resolve() if args.orca else None, args.workers)


if __name__ == '__main__':
    main()
