"""Check spherical valence stockholders with standard and numerical ECP bases."""
import argparse
import json

import numpy as np
from pyscf import gto, scf
from pyscf.data.elements import ELEMENTS

from benchmarks.hirshfeld_heavy import converge, molecule
from electrolites import stockholder
from electrolites._hirshfeld_valence import ValenceHF

SYSTEMS = ('rbcl', 'srf', 'hi', 'i2m', 'xef2', 'csi', 'baf', 'lao', 'hfo', 'auh',
           'hgcl2', 'bih3', 'ath', 'rnhp')
HEAVY = tuple(ELEMENTS[106:109]+ELEMENTS[113:119])


def atom_scan():
    """Check all 50 ECP elements Rb–Rn with standard orbital bases."""
    for z in range(37, 87):
        name = ELEMENTS[z]
        basis = 'stuttgart_rsc' if 58 <= z <= 70 else 'crenbl' if z == 71 else 'def2-svp'
        m = gto.M(atom=[(name, (0., 0., 0.))], basis=basis, ecp=basis, spin=z % 2, verbose=0)
        if not m.atom_nelec_core(0):
            raise ValueError(f'missing {name} potential')
        atom = ValenceHF(m, np)
        d = atom.diagnostics
        yield dict(symbol=name, basis=basis, nelec=m.nelectron,
                   trace=float(d['proatom_electrons'][0]), energy=float(d['proatom_energy'][0]),
                   angular=d['proatom_angular'][0].tolist(), residual=float(d['proatom_residual'][0]))


def probe(symbol, scale=1., distance=3.5):
    """An explicit numerical stress test. No optimized orbital basis is assumed."""
    z = gto.charge(symbol)
    potential = 'crenbl' if z <= 108 else 'ecpds92mdfbso'
    shells = [(0, 8, .035, 2.6), (1, 7, .035, 2.6), (2, 5, .08, 3.)]
    if z <= 108:
        shells.append((3, 5, .22, 2.8))
    basis = gto.expand_etbs([(ell, n, a*scale, b) for ell, n, a, b in shells])
    return gto.M(atom=[(symbol, (0., 0., 0.)), ('H', (0., 0., distance))],
                 unit='Bohr', spin=(z+1) % 2, basis={symbol: basis, 'H': 'def2-svp'},
                 ecp={symbol: potential}, verbose=0)


def product(mol):
    """Superpose two neutral atoms. Assign one unpaired spin to H as a marker."""
    val = ValenceHF(mol, np)
    dm = np.zeros((2, mol.nao, mol.nao))
    (a, heavy), (b, hydrogen) = val.sites
    dm[:, a, a] = .5*(heavy @ heavy.T)
    dm[0, b, b] = hydrogen @ hydrogen.T
    return dm


def analyze(mf, dm, level, gpu=False, *, model='valence_hf'):
    if gpu:
        import cupy
        dm = cupy.asarray(dm)
    a = stockholder.hirshfeld(mf, dm=dm, level=level, proatoms=model)
    if a['backend'] != ('gpu' if gpu else 'cpu'):
        raise AssertionError('unexpected density backend')
    return a


def numerical(name, levels, gpu=False, scale=1., bonded=False):
    m = probe(name, scale)
    dm = product(m)
    if bonded:
        # Make an even-electron scalar control for every site. Check the
        # stationary restricted solution without assuming a physical spin.
        m.charge, m.spin = m.spin, 0
        mf = scf.RHF(m)
        mf.conv_tol = 1.e-11
        mf.max_cycle = 75
        energy = float(mf.kernel(dm0=dm.sum(axis=0)))
        if not mf.converged:
            raise RuntimeError(f'unconverged RHF control for {name} and scale {scale}')
        dm = mf.make_rdm1()
    else:
        mf, energy = scf.UHF(m), None
    for level in levels:
        a = analyze(mf, dm, level, gpu)
        yield dict(symbol=name, level=level, scale=scale, gpu=gpu,
                   energy=energy, net=m.charge, valence=int(m.atom_charge(0)),
                   charge=float(a['charges'][0]),
                   spin=float(a['spin'][0]), electrons=float(a['electron_error']),
                   spin_error=float(a['spin_error']), residual=float(a['proatom_residual'].max()))


def molecular(name, levels, gpu=False):
    m = molecule(name)
    mf = converge(m)
    dm = mf.make_rdm1()
    for level in levels:
        a = analyze(mf, dm, level, gpu)
        old = analyze(mf, dm, level, gpu, model='orca7')
        yield dict(molecule=name, level=level, gpu=gpu, energy=float(mf.e_tot),
                   charges=a['charges'].tolist(), spin=a['spin'].tolist(),
                   calibrated=old['charges'].tolist(),
                   change=float(abs(a['charges']-old['charges']).max()),
                   electrons=float(a['electron_error']), spin_error=float(a['spin_error']),
                   residual=float(a['proatom_residual'].max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--atoms', action='store_true', help='only run CPU neutral atoms Rb–Rn')
    parser.add_argument('--level', nargs='+', type=int, default=[1, 3, 5])
    parser.add_argument('--case', nargs='+', choices=SYSTEMS+HEAVY, default=SYSTEMS+HEAVY)
    parser.add_argument('--bonded', action='store_true', help='use stationary RHF for numerical bases')
    parser.add_argument('--scale', type=float, default=1.)
    args = parser.parse_args()
    if args.atoms:
        for row in atom_scan():
            print(json.dumps(row), flush=True)
        return
    for name in args.case:
        if name in HEAVY:
            records = numerical(name, args.level, args.gpu, args.scale, args.bonded)
        else:
            records = molecular(name, args.level, args.gpu)
        for record in records:
            print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
