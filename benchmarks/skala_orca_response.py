"""Check ORCA 7.0.0 Skala response requests and independent finite fields."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from benchmarks.skala_orca import SYSTEMS

REQUESTS = {'tda': '%tddft nroots 3 tda true end',
            'casida': '%tddft nroots 3 tda false end', 'polar': '%elprop polar 1 end'}


def inputs(grid=2, uncut=False):
    cutoff = 'WeightCut 0.0 ' if uncut else ''
    full = grid == 2 and not uncut
    fields = [h*np.eye(3)[0] for h in (-.002, .002)]
    if full:
        fields = [np.zeros(3)] + [
            h*v for j, v in enumerate(np.eye(3))
            for step in ((.004, .002, .001) if j == 0 else (.002,))
            for h in (-step, step)]
    for name, (mult, symbol, xyz) in SYSTEMS.items():
        geom = ''.join(f'{a} {x} {y} {z}\n' for a, (x, y, z) in zip(symbol+'HH', xyz))
        for kind in ((*REQUESTS, 'field') if full else ('field',)):
            vectors = fields if kind == 'field' else [None]
            for i, v in enumerate(vectors):
                args = REQUESTS[kind] if v is None else (
                    '%scf efield '+', '.join(f'{a:.5f}' for a in v)+' end')
                text = (f'! Skala def2-SVP DefGrid{grid} TightSCF NoRI NoSym\n'
                        f'%method NThreads_Skala 3 {cutoff}end\n{args}\n* xyz 0 {mult}\n{geom}*\n')
                yield f'{name}-{kind}-{i}', text, kind, v


def calculate(options, job):
    key, text, kind, field = job
    folder = options.work/key
    if options.collect:
        if (folder/'job.inp').read_text() != text:
            raise ValueError(f'input changed in {folder}')
    else:
        folder.mkdir()
        (folder/'job.inp').write_text(text)
        with (folder/'job.log').open('w') as out:
            run = subprocess.run([options.orca.resolve(), 'job.inp'], cwd=folder, stdout=out,
                                 stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1'))
        (folder/'status').write_text(str(run.returncode))
    status = int((folder/'status').read_text())
    log = (folder/'job.log').read_text(errors='replace')
    if 'Program Version 7.0.0 ' not in log or 'Call to otool_skala did not succeed' in log:
        raise ValueError(f'unsupported version or helper failure for {key}')
    if kind != 'field':
        reason = 'Polarizabilities' if kind == 'polar' else 'excited state calculations'
        warning = f'WARNING: Skala DFT functional is not compatible with {reason}'
        if (status != 25 or warning not in log or 'Skipping actual calculation' not in log
                or 'FINAL SINGLE POINT ENERGY' in log or 'SCF CONVERGED AFTER' in log):
            raise ValueError(f'unexpected response support or unrelated failure for {key}')
        return dict(status=status, warning=warning)
    if (status != 0 or 'ORCA TERMINATED NORMALLY' not in log or 'SCF CONVERGED AFTER' not in log
            or 'not fully converged' in log):
        raise ValueError(f'failed finite field for {key}')
    weight, = re.findall(r'Integration weight cutoff\s+WCut\s+\.+\s+(\S+)', log)
    if float(weight) != (0. if options.no_weight_cut else 1.e-14):
        raise ValueError(f'wrong quadrature weight threshold for {key}')
    if np.any(field):
        applied, = re.findall('An Electric Field will be added: (.+?) au', log)
        np.testing.assert_array_equal(field, np.fromstring(applied, sep=' '))
    e, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', log)
    ngrid = re.findall(r'Total number of grid points\s+\.+\s+(\d+)', log)
    dipole, = re.findall(r'Total Dipole Moment\s*:\s*(.+)', log)
    props = (folder/'job.property.txt').read_text().split('&dipoleTotal ', 1)[1]
    mu = [float(line.split()[1]) for line in props.splitlines()[3:6]]
    np.testing.assert_allclose(mu, np.fromstring(dipole, sep=' '), atol=1.e-9, rtol=0)
    return dict(status=status, field=field.tolist(), dipole=mu, energy=float(e), ngrid=int(ngrid[-1]))


def grid_convergence(options):
    """Compare fixed-nuclei analytic responses on successively finer PySCF grids."""
    from importlib.metadata import version
    from pyscf import gto
    from benchmarks.skala_check import MOLECULES
    from electrolites import skala
    versions = {p: version(p) for p in ('pyscf', 'torch', 'pyscf-dispersion')}
    data = dict(basis='def2-svp', device=options.device, versions=versions, cases={})
    for level in options.levels:
        for name, atom, spin in MOLECULES:
            mol = gto.M(atom=atom, basis='def2-svp', spin=spin, verbose=0)
            mf = skala.ks(mol, options.checkpoint, level=level, device=options.device)
            mf.kernel(dm0=mf.get_init_guess())
            if not mf.converged:
                raise RuntimeError(f'SCF failure at {name} level {level}')
            response = mf.polarizability()
            row = dict(level=level, spin=spin, atom=atom, energy=float(mf.e_tot),
                       ngrid=int(mf.grids.size), alpha=response['dipole_dipole'].tolist(),
                       residual=response['residual'], reciprocity_error=response['reciprocity_error'])
            if level in (3, 6):
                h0, p = mf.get_hcore(), mf.make_rdm1()
                r = mol.intor_symmetric('int1e_r', comp=3)
                nuclear = mol.atom_charges() @ mol.atom_coords()
                row['field_x'] = []
                for step in (-.002, .002):
                    trial = mf.copy()
                    trial.chkfile = None
                    trial.get_hcore = lambda *args: h0+step*r[0]
                    trial.kernel(dm0=p)
                    if not trial.converged:
                        raise RuntimeError('SCF failure in applied field')
                    d = trial.make_rdm1()
                    mu = nuclear-np.einsum('xij,ji->x', r, d.sum(0) if spin else d)
                    row['field_x'].append(dict(step=step, dipole=mu.tolist()))
            data['cases'][f'{name}-{level}'] = row
            print(name, level, row['ngrid'], row['alpha'][0], row['residual'], flush=True)
            options.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--orca', type=Path)
    mode.add_argument('--collect', action='store_true')
    mode.add_argument('--checkpoint', type=Path, help='run the native grid comparison')
    parser.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    parser.add_argument('--levels', nargs='+', type=int, default=(1, 2, 3))
    parser.add_argument('--grid', type=int, choices=(2, 3), default=2,
                        help='ORCA DefGrid2 full set or DefGrid3 x-field subset')
    parser.add_argument('--no-weight-cut', action='store_true', help='x-field subset with WeightCut 0')
    parser.add_argument('--work', type=Path)
    parser.add_argument('--jobs', default=1, type=int)
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    if options.checkpoint:
        return grid_convergence(options)
    if options.jobs < 1:
        parser.error('--jobs must be positive')
    if options.work is None:
        parser.error('specify --work for the ORCA controls')
    options.work.mkdir(parents=True, exist_ok=True)
    if not options.collect and any(options.work.iterdir()):
        parser.error('work directory must be empty')
    jobs = list(inputs(options.grid, options.no_weight_cut))
    with ThreadPoolExecutor(options.jobs) as pool:
        records = pool.map(lambda job: calculate(options, job), jobs)
        cases = {job[0]: row for job, row in zip(jobs, records)}
    data = dict(orca='7.0.0', basis='def2-svp', grid=f'DefGrid{options.grid}', systems=SYSTEMS,
                weight_cut=0. if options.no_weight_cut else 1.e-14,
                requests=REQUESTS if options.grid == 2 and not options.no_weight_cut else {}, cases=cases)
    options.out.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
