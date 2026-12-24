"""Compare Delta-SCF transition dipoles and GMH couplings with ORCA 7.0.0.

The stored numbers come from AutoDeltaSCF Compound jobs with spin
purification, UHF or UKS, def2-SVP, VeryTightSCF and NORI for PBE0. The replay repeats
all SCF calculations with PySCF and needs no ORCA files:

    python -m benchmarks.nonorthogonal [case ...]

--extract DIR writes the reference from ORCA outputs DIR/<case>/calc.out.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data.nist import HARTREE2EV

from electrolites import nonorthogonal as no

DATA = Path(__file__).with_name('data')/'nonorthogonal_orca7.json'
CASES = {'h2co_hf': 'mass', 'h2co_hf_nuc': 'charge', 'h2co_pbe0': 'mass', 'h2coh_hf': 'mass',
         'h2coh_hf_nuc': 'charge'}


def extract(root):
    out = {}
    for name, origin in CASES.items():
        text = (root/name/'calc.out').read_text()
        if 'Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text:
            raise ValueError(f'unfinished reference {name}')
        xyz = (root/name/'inp.xyz').read_text().split('\n', 2)[2].strip()
        lines = re.findall(r'0-1A  ->  \d-1A(.*)', text)
        table = np.array([[float(x) for x in line.split()] for line in lines])
        gmh = text.split('Generalized Mulliken-Hush diabatic couplings')[1].splitlines()[3:6]
        out[name] = dict(
            atom=xyz, charge=int('coh' in name), xc='pbe0' if 'pbe0' in name else None,
            origin=origin,
            e_mixed=[float(x) for x in re.findall(r'^MIXED \S+\s+(\S+)', text, re.M)],
            e_triplet=[float(x) for x in re.findall(r'^TRIPLET\s+(\S+)', text, re.M)],
            energy_ev=table[:, 0].tolist(), f=table[:, 3].tolist(),
            dipole=table[:, 5:].tolist(), gmh_ev=[float(x.split()[1]) for x in gmh])
    DATA.write_text(json.dumps(out, indent=1)+'\n')


def orca_convention(ground, mixed, triplet, gap, origin):
    """sqrt(2) times the raw electronic dipole, and GMH with vector norms and
    the purified excited-state dipole 2 mu(mixed) - mu(triplet)."""
    m = no.matrices([ground, mixed], origin=origin)
    mu_triplet = no.matrices([triplet], origin=origin)['dipole'][:, 0, 0]
    d = m['dipole']
    point = no.gauge_origin(ground.mol, origin)
    nuc = ground.mol.atom_charges() @ (ground.mol.atom_coords()-point)
    t = np.sqrt(2)*(d[:, 0, 1]-m['overlap'][0, 1]*nuc)
    delta = 2*d[:, 1, 1]-mu_triplet-d[:, 0, 0]
    size = np.linalg.norm(t)
    return t, gap*size/np.hypot(np.linalg.norm(delta), 2*size)


def run(row):
    mol = gto.M(atom=row['atom'], charge=row['charge'], basis='def2-svp', verbose=0)
    mf = scf.RHF(mol)
    if row['xc']:
        mf = dft.RKS(mol, xc=row['xc'])
        mf.grids.level = 6
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    states, records = no.search(mf, 3, conv_tol=1e-11, conv_tol_grad=2e-7, max_cycle=200)
    out = []
    for k, rec in enumerate(records):
        if rec['status'] != 'accepted':
            raise RuntimeError(f'candidate {k} {rec["status"]}')
        state = next(s for s in states[1:] if s.energy == rec['energy'])
        gap = (rec['energy']-states[0].energy)*HARTREE2EV
        d, coupling = orca_convention(states[0], rec['mixed'], rec['triplet'], gap, row['origin'])
        out.append(dict(rec, energy_ev=gap, dipole_orca=d, gmh_orca=coupling,
                        line=no.transition(states[0], state)))
    return out


def compare(row, result):
    """Largest deviations: SCF energies (Eh), gap (eV), dipole (e a0), GMH (eV)."""
    mixed = max(abs(r['e_mixed']-e) for r, e in zip(result, row['e_mixed']))
    triplet = max(abs(r['e_triplet']-e) for r, e in zip(result, row['e_triplet']))
    # ORCA prints the lines by energy and the couplings by excitation number.
    lines = sorted(result, key=lambda r: r['energy_ev'])
    dipole = max(min(np.max(abs(r['dipole_orca']-s*np.array(d))) for s in (-1, 1))
                 for r, d in zip(lines, row['dipole']))
    gmh = max(abs(r['gmh_orca']-g) for r, g in zip(result, row['gmh_ev']))
    gap = max(abs(r['energy_ev']-e) for r, e in zip(lines, row['energy_ev']))
    return dict(energy=max(mixed, triplet), gap=gap, dipole=dipole, gmh=gmh)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.extract:
        extract(args.extract)
    data = json.loads(DATA.read_text())
    for name in args.cases or data:
        row = data[name]
        result = run(row)
        print(name, {k: f'{v:.1e}' for k, v in compare(row, result).items()})
        for r, f in zip(sorted(result, key=lambda r: r['energy_ev']), row['f']):
            line = r['line']
            print(f"  {r['pair']} {r['energy_ev']:.6f} eV  f ORCA {f:.6f}"
                  f"  length {line['f_length']:.6f}  velocity {line['f_velocity']:.6f}"
                  f"  overlap {line['overlap']:.5f}")
