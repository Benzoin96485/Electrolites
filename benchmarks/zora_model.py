"""ZORA with the model potential of van Wuellen against ORCA 7.0.0 and the article.

    python benchmarks/zora_model.py                  # compare with the stored references
    python benchmarks/zora_model.py --gold           # Au and AuH, tables I and II of the article
    python benchmarks/zora_model.py --inputs DIR     # write the ORCA inputs
    python benchmarks/zora_model.py --collect DIR    # ORCA outputs -> data file

HF, conventional integrals, uncontracted basis sets, equal speed of light. ORCA has its own
fitted atomic densities. Nothing here is fitted to its numbers. The second and third
columns of the comparison are a diagnosis, not supported options: the exchange part of the
model potential times 1.05 * 2^(1/3), and in addition the exact 1s density of hydrogen in
place of the BP86 one. docs/M6_DKH_ZORA.md explains why.
"""
import argparse
import json
import re
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyscf import dft, gto, scf
from pyscf.data import nist
from pyscf.gto.basis import load

from electrolites import _zora_density, scalar_rel
from electrolites.scalar_rel import scalar_relativistic

DATA = Path(__file__).parent / 'data/zora_model_orca7.json'
C_ORCA = 137.0359895
R = (2.5, 2.6, 2.7, 2.8, 2.9)
BASIS = 'cc-pvdz-dk'
# name: (atoms, charge, 2S)
SYSTEMS = {'Ne': ([['Ne', 0.]], 0, 0), 'Ar': ([['Ar', 0.]], 0, 0), 'Kr': ([['Kr', 0.]], 0, 0),
           'H': ([['H', 0.]], 0, 1), 'Br-': ([['Br', 0.]], -1, 0), 'Br5+': ([['Br', 0.]], 5, 0),
           'HBr+': ([['Br', 0.], ['H', 2.7]], 1, 1),
           **{f'HBr {r}': ([['Br', 0.], ['H', r]], 0, 0) for r in R}}
X_ORCA = 1.05 * 2**(1 / 3)
# ORCA %rel lines, our functional in the model potential, relativistic atomic densities
MODES = {'default': ('', 'lda,vwn', True), 'rhoDKH': ('ModelDens rhoDKH', 'lda,vwn', True),
         'rhoHF': ('ModelDens rhoHF', 'lda,vwn', False),
         'no correlation': ('ModelPot 1,1,1,0', 'lda,', True),
         'Coulomb': ('ModelPot 1,1,0,0', None, True),
         'Coulomb rhoDKH': ('ModelPot 1,1,0,0\n ModelDens rhoDKH', None, True),
         'Coulomb rhoHF': ('ModelPot 1,1,0,0\n ModelDens rhoHF', None, False)}


def molecule(name):
    atoms, charge, spin = SYSTEMS[name]
    return gto.M(atom=[[a, (0, 0, z)] for a, z in atoms], unit='B', charge=charge, spin=spin,
                 basis={a: gto.uncontract(load(BASIS, a)) for a, _ in atoms}, verbose=0)


def orca_input(name, mode):
    mol = molecule(name)
    text = [f'! {"UHF" if mol.spin else "RHF"} ZORA NoRI NoCOSX VeryTightSCF Bohrs',
            '%scf Thresh 1e-14 TCut 1e-15 end', '%rel', f' {MODES[mode][0]}', 'end',
            '%method IntAcc 12 end', '%basis']
    for symbol, basis in mol._basis.items():
        text += [f'NewGTO {symbol}']
        for shell in basis:
            text += [f' {"SPDFG"[shell[0]]} 1', f'  1 {shell[1][0]:.12f} 1.0']
        text += ['end']
    text += ['end', f'* xyz {mol.charge} {mol.spin + 1}']
    text += [f'{a} 0 0 {z}' for a, z in SYSTEMS[name][0]] + ['*', '']
    return '\n'.join(text)


def run(mf, method='zora', **kwargs):
    mf = scalar_relativistic(mf, method, light_speed=C_ORCA, **kwargs)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return mf


def exact_hydrogen():
    """Fit of exp(-2r)/pi, the Hartree-Fock density of the hydrogen atom."""
    grid = _zora_density.RadialAtom(1)
    r, e = grid.r, np.exp(-2 * grid.r)
    return _zora_density.fit(SimpleNamespace(r=r, w=grid.w, z=1, rho=e / np.pi,
                                             coulomb=1 / r - e * (1 + 1 / r)))[:2]


@contextmanager
def model(xc, relativistic=True, hydrogen=False):
    """Functional of the model potential and variants of the atomic densities."""
    old = scalar_rel.MODEL_XC, _zora_density.table
    table = dict(_zora_density.table())
    if not relativistic:
        for z in (1, 10, 18, 35, 36):
            table[z] = _zora_density.fit(_zora_density.RadialAtom(z, light_speed=1e6).run())[:2]
    if hydrogen:
        table[1] = exact_hydrogen()
    scalar_rel.MODEL_XC, _zora_density.table = xc, lambda: table
    try:
        yield
    finally:
        scalar_rel.MODEL_XC, _zora_density.table = old


def solve_all(method='zora', **kwargs):
    out = {}
    for name in SYSTEMS:
        mol = molecule(name)
        mf = run(scf.UHF(mol) if mol.spin else scf.RHF(mol), method, **kwargs)
        out[name] = dict(energy=mf.e_tot, dipole=mf.dip_moment(unit='au', verbose=0)[2])
    return out


def collect(path):
    out = {}
    for mode in MODES:
        out[mode] = {}
        for k, name in enumerate(SYSTEMS):
            text = (path / f'{mode.replace(" ", "_")}_{k}' / 'calc.out').read_text()
            if 'TERMINATED NORMALLY' not in text:
                raise RuntimeError(f'ORCA failed for {name}, {mode}')
            e = re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', text)[-1]
            d = re.findall(r'Total Dipole Moment\s+:\s+\S+\s+\S+\s+(\S+)', text)[-1]
            out[mode][name] = dict(energy=float(e), dipole=float(d))
    DATA.write_text(json.dumps(dict(program='ORCA 7.0.0', light_speed=C_ORCA, results=out),
                               indent=1) + '\n')


def derived(x):
    """Chemical quantities of one set of energies: eV, bohr and hartree/bohr."""
    e = {k: v['energy'] for k, v in x.items()}
    p = np.polyfit(np.array(R) - 2.7, [e[f'HBr {r}'] for r in R], 4)
    d1 = np.polyder(p)
    root = [z.real for z in np.roots(d1) if abs(z.imag) < 1e-9 and abs(z) < .4]
    return {'IP(HBr) / eV': (e['HBr+'] - e['HBr 2.7']) * nist.HARTREE2EV,
            'PA(Br-) / eV': (e['Br-'] - e['HBr 2.7']) * nist.HARTREE2EV,
            'Br- -> Br5+ / eV': (e['Br5+'] - e['Br-']) * nist.HARTREE2EV,
            'r(HBr) / bohr': 2.7 + root[0], 'dE/dR(2.7) / Eh/bohr': np.polyval(d1, 0.),
            'dipole(2.7) / au': x['HBr 2.7']['dipole']}


def compare():
    ref = json.loads(DATA.read_text())['results']
    results = {}
    print('total energies / Eh: ORCA, and ours minus ORCA: as defined, '
          'scaled exchange, and exact H density')
    for mode, (_, xc, relativistic) in MODES.items():
        results[mode] = [ref[mode]]
        scaled = xc and f'{X_ORCA}*{xc}'
        for f, hydrogen in ((xc, False), (scaled, False), (scaled, True)):
            with model(f, relativistic, hydrogen):
                results[mode].append(solve_all(potential='model'))
        for n in SYSTEMS:
            o, *x = (y[n]['energy'] for y in results[mode])
            print(f'{mode:15s} {n:8s} {o:16.8f}', ' '.join(f'{y - o:11.2e}' for y in x), flush=True)
    print('derived quantities: ORCA, ours in the same order')
    for mode, x in results.items():
        for k, *v in zip(derived(x[0]), *(derived(y).values() for y in x)):
            print(f'{mode:15s} {k:22s}', ' '.join(f'{y:14.7f}' for y in v))
    print('other Hamiltonians')
    for name, kw in (('sap', dict(potential='sap')), ('nuclear', dict(potential='nuclear')),
                     ('x2c', dict(method='x2c')), ('dkh2', dict(method='dkh2'))):
        for k, v in derived(solve_all(**kw)).items():
            print(f'{name:15s} {k:22s} {v:14.7f}', flush=True)


def gold(potential='model'):
    """Ionisation energy of Au, bond length, energy and frequency of AuH: ZORA(MP), BP86."""
    basis = {'Au': gto.uncontract([b for b in load('ano', 'Au') if b[0] < 4]),
             'H': gto.uncontract(load('def2-tzvp', 'H'))}

    def energy(atom, spin=0, charge=0):
        mol = gto.M(atom=atom, unit='B', basis=basis, spin=spin, charge=charge, verbose=0)
        mf = dft.UKS(mol, xc='b88,p86') if spin else dft.RKS(mol, xc='b88,p86')
        mf.grids.atom_grid = (150, 434)
        mf = scalar_relativistic(mf, 'zora', potential=potential, grid=(800, 302))
        mf.conv_tol = 1e-9
        mf.max_cycle = 100
        mf.kernel()
        if not mf.converged:
            raise RuntimeError(f'SCF not converged: {atom}')
        return mf.e_tot
    au, ion, h = energy('Au 0 0 0', 1), energy('Au 0 0 0', 0, 1), energy('H 0 0 0', 1)
    r = np.linspace(2.65, 3.15, 6)
    p = np.polyfit(r - 2.9, [energy(f'Au 0 0 0; H 0 0 {x}') for x in r], 5)
    x = min(np.roots(np.polyder(p)), key=abs).real
    mass = 196.96657 * 1.00782503 / (196.96657 + 1.00782503) * nist.AMU2AU
    print(f'{potential:8s} IP(Au) {(ion - au) * nist.HARTREE2EV:.3f} eV (article 9.72)  '
          f'r(AuH) {(2.9 + x) * nist.BOHR * 100:.2f} pm (152)  '
          f'D(AuH) {(au + h - np.polyval(p, x)) * nist.HARTREE2EV:.3f} eV (3.39)  '
          f'omega {np.sqrt(np.polyval(np.polyder(p, 2), x) / mass) * nist.HARTREE2WAVENUMBER:.0f}'
          ' cm^-1 (2277)', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', type=Path)
    ap.add_argument('--collect', type=Path)
    ap.add_argument('--gold', action='store_true')
    args = ap.parse_args()
    if args.inputs:
        for mode in MODES:
            for k, name in enumerate(SYSTEMS):
                path = args.inputs / f'{mode.replace(" ", "_")}_{k}'
                path.mkdir(parents=True)
                (path / 'calc.inp').write_text(orca_input(name, mode))
    elif args.collect:
        collect(args.collect)
    elif args.gold:
        gold()
    else:
        compare()


if __name__ == '__main__':
    main()
