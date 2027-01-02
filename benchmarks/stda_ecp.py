"""Def2 scalar ECP tests for sTDA and sTD-DFT, including orbital replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data.nist import BOHR, HARTREE2EV

from benchmarks.stda import extract, _groups
from benchmarks.stda_solvent import _read_orbitals
from benchmarks.stda_grad_orca import _selection
from electrolites import stda, stda_grad
from electrolites._population import host

DATA = Path(__file__).with_name('data')/'stda_ecp_orca7.npz'

CASES = {
    'hio': ('PBE0', 0, 'I 0 0 0; O .13 0 1.91; H .85 .31 2.32'),
    'pbh2': ('HF', 0, 'Pb 0 0 .1; H .2 1.16 1.22; H -.1 -1.24 1.29'),
    'sbh2': ('PBE0', 1, 'Sb 0 0 0; H 0 1.24 1.21; H .17 -1.19 1.31'),
    'agh': ('PBE0', 0, 'Ag 0 0 0; H .3 .1 1.61'),
    'xehf': ('HF', 0, 'Xe 0 0 .1; F .1 .27 3.14; H .26 .1 4.04'),
}
MODES = ('sTDA', 'sTDDFT')
STEPS = (-4, -2, 0, 2, 4)


def deck(name, mode, h):
    xc, spin, atoms = CASES[name]
    rows = atoms.split('; ')
    elem, x, y, z = rows[-1].split()
    rows[-1] = f'{elem} {x} {y} {float(z)+h*BOHR*.001:.15f}'
    method = ('UKS ' if spin else '')+xc
    cutoff = 18 if xc == 'HF' else 12
    xyz = '\n'.join(rows)
    return (f'! {method} def2-SVP NoRI NoFrozenCore NoAutoStart VeryTightSCF DefGrid3\n'
            f'%tddft\n Mode {mode}\n EThresh {cutoff}\n PThresh 1e-4\nend\n'
            f'*xyz 0 {spin+1}\n{xyz}\n*\n')


def inputs():
    for name in CASES:
        for mode in MODES:
            for h in STEPS:
                yield f'{name}_{mode}_{h}', deck(name, mode, h)


def run(root, orca, jobs, tasks):
    orca = orca.resolve()

    def calc(task):
        key, text = task
        folder = root/key
        folder.mkdir(parents=True)
        (folder/'calc.inp').write_text(text)
        with (folder/'calc.out').open('w') as stream:
            result = subprocess.run([orca, 'calc.inp'], cwd=folder, stdout=stream,
                                    stderr=subprocess.STDOUT)
        success = not result.returncode and 'ORCA TERMINATED NORMALLY' in (folder/'calc.out').read_text()
        if success:
            with (folder/'export.log').open('w') as stream:
                subprocess.run([orca.with_name('orca_2json'), 'calc.gbw'], cwd=folder,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        print(key, success, flush=True)
        return success

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        status = list(pool.map(calc, tasks))
    if not all(status):
        raise RuntimeError(f'{status.count(False)} ORCA failures')


def setup(text, *, level=5):
    header, xyz = text.split('*xyz 0 ')
    spin, coords = xyz.split('\n', 1)
    xc, atoms = header.split()[int(spin)], coords.split('*')[0]
    elem = atoms.split()[0]
    mol = gto.M(atom=atoms, spin=int(spin)-1, basis='def2-svp', ecp={elem: 'def2-svp'},
                verbose=0, parse_arg=False)
    if xc == 'HF':
        mf = scf.RHF(mol)
    else:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc.lower())
        mf.grids.level = level
        mf.small_rho_cutoff = 0.
    opts = {k.lower(): float(v) for k, v in re.findall(r'(EThresh|PThresh) +(\S+)', text)}
    opts.update(tda='sTDA' in text, mo_window=2*(1+.8*stda.parameters(mf).ax)*opts['ethresh'])
    return mf, opts


def collect(root, path):
    cases, arrays = {}, {}
    for key, text in inputs():
        folder = root/key
        output = (folder/'calc.out').read_text()
        if text != (folder/'calc.inp').read_text():
            raise ValueError(f'unexpected input in {key}')
        row = extract(folder)
        mf, _ = setup(text)
        core = int(re.search(r'Def2-ECP \(replacing (\d+) core electrons', output)[1])
        if core != mf.mol.atom_nelec_core(0):
            raise ValueError(f'ECP mismatch in {key}')
        c, e = _read_orbitals(folder, mf.mol)
        energies = re.findall(r'FINAL SINGLE POINT ENERGY\s+(-?\d+\.\d+)', output)
        cases[key] = dict(input=text, energy=float(energies[-1]), core=core, states=row['states'],
                          selected=row['selected'], primary=row['primary'])
        # Share an orbital array only when the two native exports are identical.
        stem = key.replace('sTDDFT', 'sTDA')
        if stem != key and (not np.array_equal(c, arrays[stem+'_c']) or
                            not np.array_equal(e, arrays[stem+'_e'])):
            stem = key
        cases[key]['orbitals'] = stem
        arrays[stem+'_c'], arrays[stem+'_e'] = c, e
    np.savez_compressed(path, metadata=json.dumps(cases, allow_nan=False), **arrays)


def replay(name, mode, archive, cases, gpu=False):
    """Native orbital spectra, oscillator strengths and stable-root slopes."""
    errors, groups, rows, selected = [], [], [], []
    for h in STEPS:
        key = f'{name}_{mode}_{h}'
        row = cases[key]
        stem = row['orbitals']
        mf, opts = setup(row['input'])
        mf.mo_coeff, mf.mo_energy = archive[stem+'_c'], archive[stem+'_e']
        mf.mo_occ = mf.get_occ()
        mf.converged = True
        if gpu:
            mf = mf.to_gpu()
        result = stda.analyze(mf, multipoles=False, **opts)
        if (result['ecp_core_electrons'][0] != row['core'] or
                np.any(result['ecp_core_electrons'][1:]) or result['velocity_convention'] != 'canonical'):
            raise ValueError(f'unexpected ECP or property convention for {key}')
        selected.append(_selection(result))
        spin = result['configurations'][:, 0]
        for field, mask in (('selected', spin >= 0), ('primary', result['primary'])):
            counts = [int((mask & (spin == m)).sum()) for m in range(len(row[field]))]
            if counts != row[field]:
                raise ValueError(f'{key} {field} differs, {counts} vs {row[field]}')
        states = np.asarray(row['states'])
        calc = np.column_stack([result[k] for k in ('energy_ev', 'f_length', 'f_velocity')])
        if len(states) != len(calc):
            raise ValueError(f'root count changed in {key}')
        delta = calc-states[:, :3]
        errors.extend(abs(delta))
        groups.extend(abs(delta[i:j, 1:].sum(axis=0)) for i, j in _groups(states[:, 0], .001))
        rows.append([row['energy'], states[0, 0]/HARTREE2EV, result['energy'][0],
                     states[1, 0]-states[0, 0]])
    rows = np.array(rows)
    slopes = np.stack(((rows[4]-rows[0])/.008, (rows[3]-rows[1])/.004))[:, :3]
    return dict(max_abs=np.max(errors, axis=0), grouped=np.max(groups, axis=0),
                stable=all(np.array_equal(v, selected[2]) for v in selected),
                min_gap=rows[:, 3].min(), slopes=slopes, roots=len(errors)), selected[2]


def solve(name, mode, gpu=False, level=5):
    mf, opts = setup(deck(name, mode, 0), level=level)
    if gpu:
        mf = mf.to_gpu()
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-8
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'SCF failed for {name}')
    return mf, opts


def compare(name, mode, archive, cases, gpu=False):
    """Report the raw and orbital-replay slopes separately."""
    result, reference = replay(name, mode, archive, cases, gpu)
    if not result['stable']:
        return dict(result, excluded='selection changes at a displaced point')
    mf, opts = solve(name, mode, gpu=gpu)
    try:
        grad = stda_grad.analyze(mf, **opts)
    except NotImplementedError as exc:
        if 'different pair selections' not in str(exc):
            raise
        return dict(result, excluded=str(exc))
    slopes = result['slopes']
    if not np.array_equal(_selection(grad), reference):
        raise ValueError(f'changed central configuration space in {name} {mode}')
    g = grad['gradient'][-1, 2]
    return dict(result, gradient=g, delta_replayed=g-slopes[:, 0]-slopes[:, 2],
                delta_printed=g-slopes[:, 0]-slopes[:, 1],
                delta_excitation=grad['excitation_gradient'][-1, 2]-slopes[:, 2])


def directional(name, mode, *, gpu=False, level=1, singlet=True, full=False):
    """Move all atoms and resolve the SCF and root at each point."""
    mf, opts = solve(name, mode, gpu=gpu, level=level)
    if full:
        opts = dict(ethresh=np.inf, tda=mode == 'sTDA')
    opts.update(singlet=singlet)
    grad = stda_grad.analyze(mf, **opts)
    xyz = mf.mol.atom_coords()
    v = np.random.default_rng(983).normal(size=xyz.shape)
    v /= np.linalg.norm(v)
    dm = host(mf.make_rdm1())
    samples = []
    for t in (2, 1, -1, -2):
        mol = mf.mol.set_geom_(xyz+t*.001*v, unit='Bohr', inplace=False)
        trial = mf.to_cpu() if gpu else mf.copy()
        trial = trial.reset(mol)
        trial.chkfile = None
        trial.conv_tol, trial.conv_tol_grad = 1.e-13, 1.e-10
        trial.max_cycle = 150
        trial.kernel(dm0=dm)
        if not trial.converged:
            raise ValueError('unconverged displaced SCF')
        displaced = stda.analyze(trial, nroots=2, multipoles=False, **opts)
        if (not np.array_equal(_selection(grad), _selection(displaced))
                or np.diff(displaced['energy'])[0] < 1.e-5):
            raise ValueError('selection or root character must be rechecked')
        samples.append((trial.e_tot, displaced['energy'][0]))
    g0, g1 = np.array([-1., 8., -8., 1.]) @ samples/.012
    errors = [(grad[key]*v).sum()-slope for key, slope in
              (('ground_gradient', g0), ('excitation_gradient', g1), ('gradient', g0+g1))]
    return dict(errors=np.asarray(errors), translation=abs(grad['gradient'].sum(axis=0)).max(),
                energy=grad['excitation'], counts=len(grad['configurations']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--orca', type=Path)
    p.add_argument('--root', type=Path)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--archive', type=Path, default=DATA)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--replay', action='store_true')
    p.add_argument('--displace', action='store_true')
    p.add_argument('names', nargs='*')
    args = p.parse_args()
    if args.orca:
        run(args.root, args.orca, args.jobs, inputs())
    if args.root:
        collect(args.root, args.archive)
    with np.load(args.archive) as archive:
        cases = json.loads(str(archive['metadata']))
        for name in args.names or CASES:
            for mode in MODES:
                if args.displace:
                    print(name, mode, directional(name, mode, gpu=args.gpu,
                                                  full=name in ('pbh2', 'agh', 'xehf')), flush=True)
                elif args.replay:
                    print(name, mode, replay(name, mode, archive, cases, args.gpu)[0], flush=True)
                else:
                    print(name, mode, compare(name, mode, archive, cases, args.gpu), flush=True)
