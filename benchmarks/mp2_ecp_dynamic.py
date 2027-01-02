"""D04 scalar-ECP RI-MP2 electric dipole polarizability controls."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import gto, scf
from pyscf.gto.basis import parse_gaussian

from benchmarks import magnetizability_ecp as systems
from benchmarks import mp2_dynamic as controls
from benchmarks import mp2_magnetizability_orca as native
from benchmarks.mp2_hyper_raman_orca import _property
from benchmarks.triplet_grad import _polish
from electrolites import mp2_dynamic, mp2_polar

DATA = Path(__file__).with_name('data')/'mp2_ecp_dynamic_orca7.json'
CASES = {'hi': ('hi', 0), 'rbh': ('rbh', 0), 'rbh_cat': ('rbh', 1)}


def inputs():
    for name, (geom, spin) in CASES.items():
        charge, atoms, pos = systems.spec(geom)
        xyz = '\n'.join(f'{s} {x:.8f} {y:.8f} {z:.8f}' for s, (x, y, z) in zip(atoms, pos))
        for tag in ('hf', 'mp'):
            head = 'UHF' if spin else 'RHF'
            if tag == 'mp':
                head += ' RI-MP2 NoFrozenCore def2-SVP/C'
            for suffix, expr in [('0', ''), ('r', ' Freq_r 0.08'), ('i', ' Freq_i 0.08')]:
                lines = [f'! {head} def2-SVP NoRI NoCOSX ExtremeSCF NoSOSCF NoSym NoAutoStart Bohrs',
                         '%maxcore 1100', native.STRICT, '%method Z_Tol 1e-11 end']
                if tag == 'mp':
                    lines.append('%mp2 Density relaxed end')
                lines.extend([f'%elprop Polar true Origin 0,0,0 Tol 1e-10{expr} end',
                              f'* xyz {charge+spin} {spin+1}', xyz, '*', ''])
                yield f'{name}-{tag}{suffix}', '\n'.join(lines)


def collect(root):
    data = controls.extract(root, cases=inputs)
    for key, row in data['runs'].items():
        path = root/key
        status = int((path/'status').read_text())
        if bool(status) != ('error' in row):
            raise ValueError(f'unexpected status for {key}')
        if status:
            continue
        text = (path/'calc.out').read_text()
        if 'replacing 28 core electrons' not in text:
            raise ValueError(f'missing ECP for {key}')
        energy, = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)
        row['energy'] = float(energy)
        electrons, = re.findall(r'Number of Electrons\s+NEL\s+\.{4}\s+(\d+)', text)
        row['nelectron'] = int(electrons)
        if key.endswith('-mp0'):
            props = (path/'calc.property.txt').read_text()
            row['dipole'] = _property(props, 'MP2_Dipole_Moment', 'dipoleTotal', 1).ravel().tolist()
    return data


def compare(name, data, aux, *, gpu=False):
    geom, spin = CASES[name]
    charge, atoms, pos = systems.spec(geom)
    mol = gto.M(atom=list(zip(atoms, pos)), charge=charge+spin, spin=spin, verbose=0,
                unit='bohr', basis='def2-svp', ecp={atoms[0]: 'def2-svp'})
    if mol.atom_nelec_core(0) != 28:
        raise ValueError('expected a 28-electron ECP')
    rows = {}
    for key, deck in inputs():
        if not key.startswith(name+'-'):
            continue
        row = data['runs'][key]
        if row['input'] != deck or row.get('nelectron', mol.nelectron) != mol.nelectron:
            raise ValueError(f'inconsistent deck or electron count at {key}')
        rows[key.split('-')[-1]] = row
    mf = (scf.UHF if spin else scf.RHF)(mol)
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
    if not mf.converged:
        raise RuntimeError(f'SCF did not converge for {name}')
    _polish(mf)
    if gpu:
        mf = mf.to_gpu()
    opts = dict(auxbasis={s: parse_gaussian.load(aux, s) for s in set(atoms)})
    static = mp2_polar.polarizability(mf, **opts)
    r = mp2_dynamic.polarizability(mf, [0., .08, .08j], **opts)
    out = dict(backend=r['backend'], residual=r['residual'], iso=r['isotropic'].tolist(),
               energy=r['e_tot']-rows['mp0']['energy'],
               static=abs(static['polarizability']-r['polarizability'][0]).max(),
               dipole=abs(r['dipole']-rows['mp0']['dipole']).max(),
               mp0=abs(r['polarizability'][0]-rows['mp0']['alpha_au']).max())
    for i, suffix in enumerate('0ri'):
        out['hf'+suffix] = abs(r['scf_polarizability'][i]-rows['hf'+suffix]['alpha_au']).max()
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--collect', type=Path)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--aux', type=Path, help='path to Psi4 def2-svp-ri.gbs including heavy elements')
    p.add_argument('--gpu', action='store_true')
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
        for name in CASES:
            print(name, json.dumps(compare(name, data, args.aux, gpu=args.gpu), allow_nan=False),
                  flush=True)
