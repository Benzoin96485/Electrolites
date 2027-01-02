"""Matched valence double-hybrid electric controls on RbH and RbH+."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto
from pyscf.gto.basis import parse_gaussian

from benchmarks import dh_dynamic as controls
from benchmarks import magnetizability_ecp as systems
from benchmarks import mp2_magnetizability_orca as native
from benchmarks.mp2_hyper_raman_orca import _property
from benchmarks.triplet_grad import _polish
from electrolites import dh_dynamic, mp2_polar

DATA = Path(__file__).with_name('data')/'dh_ecp_dynamic_orca7.json'
RECIPES = {'b2': 'B2PLYP', 'pbe': 'PBE0-DH'}


def inputs():
    _, atoms, pos = systems.spec('rbh')
    for key, deck in controls.inputs():
        if key.endswith('q'):
            continue
        xyz = '\n'.join(f'{s} {x:.8f} {y:.8f} {z:.8f}' for s, (x, y, z) in zip(atoms, pos))
        spin = int(key[0])
        head = deck.split('* xyz')[0]
        head = head.replace('FrozenCore', 'NoFrozenCore Bohrs NoAutoStart NoSym')
        head = head.replace('%scf TolE 1e-12 TolG 1e-8 TolX 1e-8 end', '%maxcore 1100\n'+native.STRICT)
        head = head.replace('1e-9', '1e-10')
        calc = f'{head}* xyz {spin} {spin+1}\n{xyz}\n*\n'
        yield key, calc
        if not key.endswith('0'):
            continue
        dense = calc.replace('Z_GridXC 6 Z_IntAccXC 5.0', 'AngularGrid 7 IntAcc 7 GridPruning 0 '
                             'HGridReduced false Z_GridXC 7 Z_IntAccXC 7')
        yield key+'a', dense
        for n in (-2, -1, 1, 2):
            text = dense.replace('Polar true', 'Polar false')
            yield f'{key}a-{n}', text.replace(
                '%scf ', f'%scf EField 0,0,{.00025*n:.8f} EFieldOrigin 0,0,0 ')


def collect(root, *, cases=inputs):
    data = controls.extract(root, cases=cases)
    for key, row in data['runs'].items():
        path = root/key
        if bool(int((path/'status').read_text())) != ('error' in row):
            raise ValueError(f'unexpected status for {key}')
        if 'error' in row:
            continue
        text = (path/'calc.out').read_text()
        if 'replacing 28 core electrons' not in text:
            raise ValueError(f'missing ECP for {key}')
        energy, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)
        row['energy'] = float(energy)
        electrons, = re.findall(r'Number of Electrons\s+NEL\s+\.{4}\s+(\d+)', text)
        if int(electrons) != 10-int(key[0]):
            raise ValueError(f'electron count for {key}')
        props = (path/'calc.property.txt').read_text()
        dipole = _property(props, 'MP2_Dipole_Moment', 'dipoleTotal', 1).ravel()
        if '-' in key:
            np.testing.assert_allclose(dipole, row['dipole'], rtol=0, atol=5.1e-10)
        row['dipole'] = dipole.tolist()
    return data


def slopes(data, key):
    """Native dense-grid dipole derivative parallel to the bond."""
    def z(n):
        return data['runs'][f'{key}a-{n}']['dipole'][2]

    rough = (z(2)-z(-2))/.001
    fine = (z(1)-z(-1))/.0005
    return np.array([rough, fine, (4*fine-rough)/3])


def reference(key, aux, *, gpu=False, grid=770, radial=110):
    spin = int(key[0])
    xc, os, ss = controls.RECIPES[RECIPES[key[1:-1]]]
    _, atoms, pos = systems.spec('rbh')
    mol = gto.M(atom=list(zip(atoms, pos)), charge=spin, spin=spin, verbose=0, unit='bohr',
                basis='def2-svp', ecp={'Rb': 'def2-svp'})
    if mol.atom_nelec_core(0) != 28:
        raise ValueError('expected a 28-electron ECP')
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    mf.small_rho_cutoff = 0
    mf.grids.atom_grid = (radial, grid)
    mf.grids.prune = None
    mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-8, max_cycle=160)
    if not mf.converged:
        raise RuntimeError(f'SCF failed at {key}')
    _polish(mf, tol=2.e-11)
    if gpu:
        mf = mf.to_gpu()
    opts = dict(auxbasis={s: parse_gaussian.load(aux, s) for s in set(atoms)},
                c_os=os, c_ss=ss, tol=1.e-9)
    return mf, opts


def evaluate(key, aux, *, gpu=False, grid=770, dynamic=False):
    mf, opts = reference(key, aux, gpu=gpu, grid=grid)
    st = mp2_polar.polarizability(mf, **opts)
    out = dict(backend=st['backend'], energy=st['e_tot'], dipole=st['dipole'].tolist(),
               alpha=st['polarizability'].tolist(), ks=st['scf_polarizability'].tolist(),
               residual=st['residual'])
    if dynamic:
        d = dh_dynamic.polarizability(mf, [0., .04, .13j], **opts)
        out.update(static=abs(st['polarizability']-d['polarizability'][0]).max(),
                   isotropic=d['isotropic'].tolist(), dyn_residual=d['residual'])
    return out


def curvature(data, key):
    """Native dense-grid energy curvature parallel to the bond."""
    center = data['runs'][key+'a']['energy']

    def step(n):
        return data['runs'][f'{key}a-{n}']['energy']-center

    rough = -(step(2)+step(-2))/.0005**2
    fine = -(step(1)+step(-1))/.00025**2
    return np.array([rough, fine, (4*fine-rough)/3])


def compare(key, data, out):
    for name, deck in inputs():
        if name.startswith(key) and data['runs'][name]['input'] != deck:
            raise ValueError(f'inconsistent reference deck at {name}')
    a = np.array(out['alpha'])
    ans = {}
    for setting in ('', 'a'):
        row = data['runs'][key+setting]
        ans[setting or 'defgrid'] = dict(
            ks=abs(np.array(out['ks'])-row['scf_polarizability']).max(),
            total=abs(a-row['polarizability']).max(), energy=out['energy']-row['energy'],
            dipole=abs(np.array(out['dipole'])-row['dipole']).max())
    fields = slopes(data, key)
    dense = np.array(data['runs'][key+'a']['polarizability'])
    ans['native_z'] = (fields-dense[2, 2]).tolist()
    ans['energy_z'] = (curvature(data, key)-dense[2, 2]).tolist()
    ans['computed_z'] = a[2, 2]-fields[-1]
    return ans


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--collect', type=Path)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--aux', type=Path, help='path to Psi4 def2-svp-ri.gbs including heavy elements')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--dynamic', action='store_true')
    p.add_argument('--grid', type=int, default=770)
    p.add_argument('--cases', nargs='+', default=[k for k, _ in inputs() if k.endswith('0')])
    args = p.parse_args()
    if args.run:
        if not args.orca or args.collect:
            p.error('use --run with --orca and without --collect')
        native.generate(args.run, args.orca, args.jobs, cases=inputs)
    if args.run or args.collect:
        records = collect(args.run or args.collect)
        args.data.write_text(json.dumps(records, indent=2, allow_nan=False)+'\n')
    else:
        if not args.aux:
            p.error('use --aux to give the path to the complete def2-svp-ri.gbs')
        data = json.loads(args.data.read_text())
        for name in args.cases:
            out = evaluate(name, args.aux, gpu=args.gpu, grid=args.grid, dynamic=args.dynamic)
            out['errors'] = compare(name, data, out)
            print(name, json.dumps(out, allow_nan=False), flush=True)
