"""Matched conventional scalar-ECP TDA and TDHF gradients from ORCA 7.0.0."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from benchmarks import excited_population_ecp as pop, utd_cpcm
from benchmarks.triplet_grad import _polish
from electrolites import soc_td, td_ecp_grad
from electrolites._population import array_module

DATA = pop.DATA.with_name('td_ecp_grad_orca7.json')
PROBE = 'rbh-triplet-tda'
STEPS = (-.002, -.001, -.0005, .0005, .001, .002)


def inputs(*, displaced=False):
    for key, deck in pop.inputs():
        yield key, deck
        if not key.startswith('teh2p'):
            name = key.replace('-', '-triplet-', 1)
            deck = deck.replace(' IRoot 1\n', ' IRoot 1\n Triplets true\n IRootMult Triplet\n')
            yield name, deck
            if displaced and name == PROBE:
                for i, h in enumerate(STEPS):
                    z = 2.13+h*pop.multipole_ecp.BOHR
                    yield f'{name}-g{i}', deck.replace('H -.16 .3 2.13', f'H -.16 .3 {z:.14f}')


def molecule(name):
    return pop.molecule(name.replace('-triplet-', '-'))


def extract(root):
    from pyscf import gto
    rows = {}
    for key, deck in inputs(displaced=True):
        path = root/key
        name, _, index = key.partition('-g')
        mol = molecule(name)
        if index:
            xyz = mol.atom_coords()
            xyz[1, 2] += STEPS[int(index)]
            mol = mol.set_geom_(xyz, unit='bohr', inplace=False)
        out = (path/'calc.out').read_text()
        triplet = '-triplet-' in key
        sector = 'triplet' if triplet else 'singlet'
        if (deck != (path/'calc.inp').read_text() or not all(t in out for t in (
                'Program Version 7.0.0', 'ORCA TERMINATED NORMALLY', 'SCF CONVERGED AFTER',
                'CONVERGENCE OF RESIDUAL NORM REACHED', 'EXCITED STATE GRADIENT DONE',
                f'replacing {mol.atom_nelec_core(0)} core electrons',
                f'calc.cispur.{sector}.iroot0', f'calc.cispre.{sector}.iroot1'))):
            raise ValueError(f'check input or convergence at {key}')
        occ = mol.nelec if mol.spin else mol.nelec[:1]
        ranges = re.findall(r'Operator (\d+):\s+Orbitals\s+(\d+)\.+\s*(\d+)\s+to\s+(\d+)\.+\s*(\d+)', out)
        if [tuple(map(int, r)) for r in ranges] != [(s, 0, n-1, n, mol.nao-1)
                                                    for s, n in enumerate(occ)]:
            raise ValueError(f'check full orbital spaces at {key}')
        scf = float(re.search(r'Last Orbital Gradient\s*\.\.\.\s+(\S+)', out)[1])
        residual = float(re.findall(r'Maximum residual norm\s*:\s*(\S+)', out)[-1])
        z_residual = float(re.findall(r'\|\|err\|\|_max\s*=\s*(\S+)', out)[-1])
        if not (abs(scf) < 1.e-8 and 0. <= residual <= 1.e-10 and 0. <= z_residual <= 1.e-10):
            raise ValueError(f'check residuals at {key}')
        ground, excitation, label = re.search(
            r'E\(SCF\)\s*=\s*(\S+)\s+Eh\s+DE\(CIS\)\s*=\s*(\S+)\s+Eh \((.+?)\s+1\)', out).groups()
        # TDA lists triplets starting at state 5, RPA restarts from 1.
        states = re.findall(r'^STATE\s+\d+:\s+E=\s+([\d.]+) au.*?Mult (\d+)', out, re.M)
        if (len(states) != (8 if triplet else 4)
                or label != ('Triplet root' if triplet else 'Root')
                or int(states[-4][1]) != (3 if triplet else mol.spin+1)
                or abs(float(excitation)-float(states[-4][0])) > 6.e-7):
            raise ValueError(f'check root at {key}')
        gap = min(abs(float(e)-float(excitation)) for e, _ in states[-3:])
        lines = (path/'calc.engrad').read_text().splitlines()
        values = [float(x) for x in lines if not x.startswith('#') and len(x.split()) == 1]
        energy = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', out)[1])
        if (len(values) != 2+3*mol.natm or values[0] != mol.natm or abs(energy-values[1]) > 1.e-11
                or abs(energy-float(ground)-float(excitation)) > 1.1e-9):
            raise ValueError(f'check total energy at {key}')
        source = json.loads((path/'calc.json').read_text())['Molecule']
        s, pair = pop._matrices(mol, source)
        pair('cis{}re.'+sector+'.iroot1')
        row = dict(input=deck, energy=energy, excitation=float(excitation),
                   gradient=np.reshape(values[2:], (-1, 3)).tolist(), gap=gap,
                   scf_residual=scf, td_residual=residual, z_residual=z_residual)
        if name == PROBE:
            pairs = re.findall(r'(\d+a) ->\s*(\d+a)\s*:\s*([\d.]+)',
                               out.split('STATE  5:')[1].split('STATE  6:')[0])
            i, a, weight = max(pairs, key=lambda entry: float(entry[2]))
            if (i, a) != ('4a', '5a'):
                raise ValueError(f'check dominant excitation at {key}')
            d = pair('cis{}ur.triplet.iroot0')-pair('scf{}')
            norm = np.sum(d*(s@d@s))
            if not index:
                ref, d0, norm0 = mol, d, norm
                row['probes'] = []
            cross = gto.intor_cross('int1e_ovlp', ref, mol)
            overlap = np.sum(d0*(cross@d@cross.T))/np.sqrt(norm*norm0)
            if not overlap > .999:
                raise ValueError(f'check root at {key}')
            row.update(pair=[i, a], weight=float(weight), overlap=float(overlap))
            if index:
                rows[PROBE]['probes'].append(dict(row, step_bohr=STEPS[int(index)]))
                continue
        rows[key] = row
    return rows


def solve(name, *, gpu=False, mol=None):
    from pyscf import scf
    if mol is None:
        mol = molecule(name)
    mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    if gpu:
        from gpu4pyscf import tdscf  # noqa: F401
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=180)
    if not mf.converged:
        raise RuntimeError('SCF convergence')
    _polish(mf, tol=2.e-12)
    tda = name.endswith('-tda')
    td = (mf.TDA() if tda else mf.TDHF()).set(nstates=4)
    if mol.spin:
        return utd_cpcm._dense(td, tda, action=True)
    td.singlet = '-triplet-' not in name
    n = mol.nelectron//2
    soc_td._dense(td, n, mol.nao-n, tda, 4, array_module(mf.mo_coeff), 1.e-9, use_action=gpu)
    return td


def audit(rows):
    for key, ref in rows.items():
        result = td_ecp_grad.analyze(solve(key))
        g = result['gradient']
        if key == PROBE:
            energies = [r['energy'] for r in ref['probes']]
            slopes = [(energies[-i-1]-energies[i])/(2*abs(h)) for i, h in enumerate(STEPS[:3])]
            extrapolated = [(4*b-a)/3 for a, b in zip(slopes, slopes[1:])]
            extra = dict(hz=float(g[1, 2]), slopes=slopes, extrapolated=extrapolated)
        else:
            extra = {}
        yield dict(name=key, energy=result['energy']-ref['energy'],
                   excitation=result['excitation']-ref['excitation'],
                   gradient=float(abs(g-ref['gradient']).max()),
                   translation=float(abs(g.sum(axis=0)).max()),
                   root=result['root_residual'], orbital=result['orbital_residual'], **extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-orca', type=Path)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--write', type=Path)
    args = parser.parse_args()
    if args.run_orca:
        for task in inputs(displaced=True):
            pop.run(args.run_orca, task)
    source = args.extract or args.run_orca
    rows = extract(source) if source else json.loads(DATA.read_text())
    if args.write:
        if not source:
            parser.error('--write requires --run-orca or --extract')
        args.write.write_text(json.dumps(rows, allow_nan=False, indent=2)+'\n')
    for row in audit(rows):
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
