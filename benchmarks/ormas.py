"""RAS and ORMAS CASSCF against ORCA 7.0.0 (docs/M4_ORMAS.md).

ORCA does not optimize the active-active rotations, so its energy depends
on the path of the optimization.  The CI is therefore compared at ORCA's own
final orbitals, and the orbital optimization starts from them.

    python -m benchmarks.ormas                 # replay the stored data
    python -m benchmarks.ormas --collect DIR   # from <case>/calc.{inp,out,json}
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import fci, gto, mcscf, scf

from electrolites import ormas

DATA = Path(__file__).with_name('data')/'ormas_orca7.json'
BOHR = 0.5291772083                # ORCA's conversion factor
ORDER = {'s': [''], 'p': ['x', 'y', 'z'], 'd': ['xy', 'yz', 'z2', 'xz', 'x2y2']}


def molecule(deck):
    header, *atoms = deck.split('* xyz ')[1].splitlines()
    charge, mult = map(int, header.split())
    xyz = [[x.split()[0], [float(y)/BOHR for y in x.split()[1:]]]
           for x in atoms[:-1]]
    return gto.M(atom=xyz, charge=charge, spin=mult-1, unit='Bohr',
                 basis='cc-pvdz', verbose=0)


def orbitals(mol, data):
    """ORCA's (orca_2json) orbitals in PySCF's AO order."""
    mos = data['Molecule']['MolecularOrbitals']
    where = {tuple(x.split()): i for i, x in enumerate(mos['OrbitalLabels'])}
    rows, count = [], {}
    for ib in range(mol.nbas):
        ia, ang = mol.bas_atom(ib), 'spd'[mol.bas_angular(ib)]
        for _ in range(mol.bas_nctr(ib)):
            n = count[ia, ang] = count.get((ia, ang), 0) + 1
            atom = f'{ia}{mol.atom_symbol(ia)}'
            rows += [where[atom, f'{n}{ang}{x}'] for x in ORDER[ang]]
    c = np.array([x['MOCoefficients'] for x in mos['MOs']]).T[rows]
    err = abs(c.T @ mol.intor('int1e_ovlp') @ c - np.eye(c.shape[1])).max()
    if err > 1e-6:
        raise ValueError(f'the orbitals are not orthonormal ({err:.1e})')
    return c


def spaces(deck):
    m = re.search(r'RAS\((\d+): (\d+) (\d+) / (\d+) / (\d+) (\d+)\)', deck)
    if m:
        ne, n1, h, n2, n3, p = map(int, m.groups())
        return ne, ormas.ras(ne, n1, h, n2, n3, p)
    ne, rest = re.search(r'ORMAS\((\d+): ([^)]*)\)', deck).groups()
    return int(ne), ormas.subspaces([[int(y) for y in x.split()]
                                     for x in rest.split('/')])


def collect(path):
    out = {}
    for folder in sorted(path.iterdir()):
        text = (folder/'calc.out').read_text()
        if ('ORCA TERMINATED NORMALLY' not in text or
                'ENERGY   HAS CONVERGED' not in text or
                'Program Version 7.0.0' not in text):
            raise ValueError(f'incomplete ORCA 7 run in {folder.name}')
        deck = (folder/'calc.inp').read_text()
        mol = molecule(deck)
        c = orbitals(mol, json.loads((folder/'calc.json').read_text()))
        ne, sp = spaces(deck)
        nocc = (mol.nelectron - ne)//2 + sum(s[0] for s in sp)
        out[folder.name] = dict(
            input=deck, mo=c[:, :nocc].round(12).tolist(),
            energy=float(re.findall(r'Final CASSCF energy\s*:\s*(\S+)', text)[-1]))
        if (folder/'csfci.out').exists():
            # the other CI step of ORCA at the same final orbitals
            text = (folder/'csfci.out').read_text()
            out[folder.name]['csfci'] = float(
                re.search(r'E\(CAS\)=\s*(\S+)', text).group(1))
    return out


def solver(ref):
    """The restricted CASSCF object and ORCA's orbitals."""
    mol = molecule(ref['input'])
    ne, sp = spaces(ref['input'])
    mf = scf.RHF(mol).run()
    mc = ormas.restrict(mcscf.CASSCF(mf, sum(s[0] for s in sp), ne), sp)
    s = mol.spin/2
    fci.addons.fix_spin_(mc.fcisolver, ss=s*(s + 1))
    mc.fcisolver.conv_tol = 1e-12
    occ = np.array(ref['mo'])
    ovlp = mol.intor('int1e_ovlp')
    # only occupied orbitals are stored: complete them
    w, v = np.linalg.eigh(ovlp)
    x = v/np.sqrt(w)
    y = x.T @ ovlp @ occ
    q, _ = np.linalg.qr(y)
    vir = np.linalg.svd(np.eye(len(q)) - q @ q.T)[0][:, :len(q) - q.shape[1]]
    return mc, np.hstack([occ, x @ vir])


def compare(ref):
    mc, mo = solver(ref)
    cas = mcscf.CASCI(mc._scf, mc.ncas, mc.nelecas)
    cas.fcisolver = mc.fcisolver
    cas.kernel(mo)
    dm = mc.fcisolver.make_rdm12(cas.ci, mc.ncas, mc.nelecas)
    mc.mo_coeff = mo
    g = mc.unpack_uniq_var(mc.get_grad(mo, dm))
    act = slice(mc.ncore, mc.ncore + mc.ncas)
    active = abs(g[act, act]).max()
    g[act, act] = 0
    opt = mc.newton()
    opt.conv_tol, opt.conv_tol_grad = 1e-9, 1e-5
    opt.max_cycle_macro = 100
    opt.kernel(mo)
    return dict(orca=ref['energy'], error=cas.e_tot - ref['energy'],
                error_csfci=cas.e_tot - ref.get('csfci', ref['energy']),
                gradient=abs(g).max(), active_gradient=active,
                optimized=opt.e_tot, converged=bool(opt.converged),
                lowering=ref['energy'] - opt.e_tot)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--collect', type=Path)
    a = p.parse_args()
    if a.collect:
        DATA.write_text(json.dumps(collect(a.collect), separators=(',', ':'))
                        + '\n')
    for name, ref in json.loads(DATA.read_text()).items():
        r = compare(ref)
        print(name, ' '.join(f'{k}={v:.3e}' if isinstance(v, float) and abs(v) < 1
                             else f'{k}={v}' for k, v in r.items()), flush=True)


if __name__ == '__main__':
    main()
