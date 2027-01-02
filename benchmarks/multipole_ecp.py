"""Static fields, multipoles and the velocity convention of scalar-ECP ORCA jobs."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from benchmarks import multipole as base
from benchmarks.stda_ecp import run
from benchmarks.triplet_grad import _polish
from electrolites import multipole as mp

DATA = base.DATA.with_name('multipole_ecp_orca7.json')
BOHR = .5291772083  # ORCA 7.0.0 Angstrom per bohr for both positions and origins
SYSTEMS = {
    'rbh': (0, 0, 'Rb .15 .12 -.23; H -.16 .3 2.13'),
    'hi': (0, 0, 'I .17 .08 .04; H .24 .04 1.68'),
    'rbp': (1, 0, 'Rb .73 -.88 .25'),
    'teh2p': (1, 1, 'Te .12 -.13 .2; H .22 1.49 -.17; H -.36 -.15 1.79'),
}


def inputs():
    templates = json.loads(base.DATA.read_text())['cases']
    for label, (charge, spin, atoms) in SYSTEMS.items():
        for kind in ('both', 'stat', 'real', 'imag', 'beta'):
            source = 'stat' if kind == 'beta' else kind
            deck = templates['h2o-rhf-'+source]['input'].split('* xyz')[0]
            deck = deck.replace('VeryTightSCF', 'ExtremeSCF NoSOSCF')
            deck = deck.replace('TolE 1e-11', 'TolE 5e-13\n TolErr 1e-11')
            deck = deck.replace('2e-9', '1e-11').replace('1e-9', '1e-12')
            deck = deck.replace('Tol 1e-10', 'Tol 1e-11')
            if kind == 'beta':
                deck = deck.split(' PolarDipQuad')[0]+' Hyperpol true\nend\n'
            if spin:
                deck = deck.replace('! RHF', '! UHF')
            xyz = atoms.replace('; ', '\n')
            yield f'{label}-{kind}', deck+f'* xyz {charge} {spin+1}\n{xyz}\n*\n'


def collect(root):
    data = base.extract(root)
    for name, deck in inputs():
        if (data['cases'][name]['input'] != deck or
                'replacing 28 core electrons' not in (root/name/'calc.out').read_text()):
            raise ValueError(f'changed field or ECP at {name}')
    return data


def reference(name, deck, gpu=False):
    charge, spin, atoms = SYSTEMS[name.split('-')[0]]
    xyz = [(s, np.array(pos, float)/BOHR) for s, *pos in
           (line.split() for line in atoms.split(';'))]
    mol = gto.M(atom=xyz, unit='Bohr', basis='def2-svp', ecp={xyz[0][0]: 'def2-svp'},
                charge=charge, spin=spin, verbose=0)
    if mol.atom_nelec_core(0) != 28:
        raise ValueError('unexpected ECP')
    mf = (scf.UHF if spin else scf.RHF)(mol)
    if name.endswith('-both'):
        mf = mp.with_field(mf, base._vector(deck, 'QField'), efield=base._vector(deck, 'EField'),
                           origin=base._vector(deck, 'EFieldOrigin')/BOHR)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=180)
    if not mf.converged:
        raise RuntimeError('SCF convergence')
    _polish(mf, tol=5.e-13)
    return mf.to_gpu() if gpu else mf


def compare(name, row, gpu=False):
    deck = row['input']
    if deck != dict(inputs())[name]:
        raise ValueError('changed benchmark input')
    mf = reference(name, deck, gpu)
    origin = base._vector(deck, 'Origin')/BOHR
    result = mp.moments(mf, origin=origin)
    errors = dict(energy=abs(float(mf.e_tot)-row['energy']))
    if 'frequency' in row:
        freq = row['frequency']*(1j if row['imaginary'] else 1)
        result.update(mp.polarizability(mf, freq, origin=origin))
        if 'velocity' in row:
            other = mp.velocity_polarizability(mf, origin=origin, ecp_velocity='nonlocal')
            errors['nonlocal'] = float(abs(other['velocity']-row['velocity']).max())
    elif 'beta' in row:
        result['beta'] = mp.hyperpolarizability(mf, origin=origin)
    for key, value in row.items():
        if isinstance(value, list):
            errors[key] = float(abs(result[key]-value).max())
    return errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--gpu', action='store_true', help='GPU response on a common CPU SCF')
    parser.add_argument('--fast-jk', action='store_true')
    args = parser.parse_args()
    if args.orca and not args.root:
        parser.error('--orca requires --root')
    if args.root:
        if args.orca:
            run(args.root, args.orca, args.jobs, inputs())
        args.data.write_text(json.dumps(collect(args.root), indent=1, allow_nan=False)+'\n')
    else:
        if args.fast_jk and args.gpu:
            import electrolites
            electrolites.patch('fastj', 'fastk', 'fastjk')
        for name, row in json.loads(args.data.read_text())['cases'].items():
            print(name, json.dumps(compare(name, row, args.gpu)), flush=True)
