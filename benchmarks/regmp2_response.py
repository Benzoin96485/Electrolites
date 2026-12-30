"""Finite differences of ORCA 7.0.0 fixed-orbital regularized MP2 energies.

Write input trees with --write DIR. For each directory run the input as
orca case.inp >case.out. Collect single points with --read DIR --save FILE.
The default uses the small archive of total energies.
"""
import argparse
from pathlib import Path
import json
import re

import numpy as np
from pyscf import gto, scf
from pyscf.lib.parameters import BOHR

from .oomp2 import GEOMETRY
from .regmp2_kappa import same_spin
from electrolites.oomp2 import MP2


AUX = 'def2-svp-ri'
BASIS = 'def2-svp'
FIT = 'def2-universal-jkfit'
STEP = 0.001
FIELD = np.array([.2, -.3, .9])
MOVE = np.array([[.1, .3, -.25], [-.2, .15, .55], [.35, -.15, -.3]])
OPTIONS = {'kappa': 1.1, 'sigma': .5, 'sigma2': .5}
PATH = Path(__file__).with_name('data')/'regmp2_response.json'


def molecule(name):
    atom, spin = GEOMETRY[name]
    return gto.M(atom=atom, basis=BASIS, spin=spin, verbose=0)


def cases():
    for name in GEOMETRY:
        mol = molecule(name)
        for frozen in (0, 1):
            for kind in OPTIONS:
                yield f'{name}-{frozen}-{kind}', mol, frozen, kind


def probes(mol, frozen, kind):
    ref = 'UHF' if mol.spin else 'RHF'
    core = 'FrozenCore' if frozen else 'NoFrozenCore'
    par = 'Kappa' if kind == 'kappa' else 'Sigma'
    header = (f'! {ref} RI-MP2 NoRI {core} ExtremeSCF NoSym def2-SVP def2-SVP/C\n'
              f'%mp2 DoRegMP2 true RegMP2Type {list(OPTIONS).index(kind)} '
              f'RegMP2{par} {OPTIONS[kind]} end\n')
    for quantity in ('move', 'field'):
        for i, step in enumerate((-2, -1, 1, 2)):
            h = STEP*step
            xyz = mol.atom_coords()
            inp = header
            if quantity == 'field':
                field = ','.join(f'{x:.12f}' for x in h*FIELD)
                inp += f'%scf\n EField {field}\n EFieldOrigin 0,0,0\nend\n'
            else:
                xyz = xyz + h*MOVE
            inp += f'* xyz 0 {1+mol.spin}\n'
            for j, pos in enumerate(xyz*BOHR):
                inp += mol.atom_symbol(j)+' '+' '.join(f'{x:.14f}' for x in pos)+'\n'
            yield f'{quantity}-{i}', inp+'*\n'


def slope(energies):
    return np.dot([1., -8., 8., -1.], np.array(energies)-energies[0])/(12*STEP)


def correction(mp, kind):
    if not mp.uhf or kind != 'kappa':
        return 0.
    return sum(same_spin(b, e[n:]-e[mp.frozen:n, None], OPTIONS[kind])[1]
               for b, e, n in zip(mp._r['b'], mp._r['e'], mp.nocc))


def model(mol, frozen, kind, *, backend='cpu', fit=False, field=None):
    if backend == 'gpu':
        from gpu4pyscf import scf as driver
    else:
        driver = scf
    mf = (driver.UHF if mol.spin else driver.RHF)(mol)
    if fit:
        mf = mf.density_fit(auxbasis=FIT)
    if field is not None:
        h = mf.get_hcore()+np.einsum('a,aij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *args: h
    mf.direct_scf_tol = 1.e-14
    mf.run(conv_tol=1.e-12 if backend == 'gpu' else 1.e-13,
           conv_tol_grad=1.e-8 if backend == 'gpu' else 1.e-9, max_cycle=180)
    return MP2(mf, AUX, frozen=frozen, **{kind: OPTIONS[kind]}).run()


def comparison(mol, frozen, kind, row, backend='cpu'):
    base = model(mol, frozen, kind, backend=backend)
    delta_r, delta_f = [], []
    if mol.spin and kind == 'kappa':
        for h in STEP*np.array([-2., -1., 1., 2.]):
            m = mol.set_geom_(mol.atom_coords()+h*MOVE, unit='Bohr', inplace=False)
            delta_r.append(correction(model(m, frozen, kind), kind))
            delta_f.append(correction(model(mol, frozen, kind, field=h*FIELD), kind))
    g = np.sum(base.gradient()*MOVE)
    mu = base.dipole(unit='AU') @ FIELD
    native_g = slope([row[f'move-{i}'] for i in range(4)])
    native_mu = -slope([row[f'field-{i}'] for i in range(4)])
    err = np.array([native_g-g, native_mu-mu])
    shift = np.array([slope(delta_r), -slope(delta_f)]) if delta_r else np.zeros(2)
    return np.array([g, mu]), err, shift


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--write', type=Path)
    group.add_argument('--read', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    data = {} if args.write or args.read else json.loads(PATH.read_text())
    for name, mol, frozen, kind in cases():
        for part, inp in probes(mol, frozen, kind):
            if args.write:
                dest = args.write/(name+'-'+part)
                dest.mkdir(parents=True, exist_ok=True)
                (dest/'case.inp').write_text(inp)
            elif args.read:
                src = args.read/(name+'-'+part)
                if (src/'case.inp').read_text() != inp:
                    raise ValueError(f'changed input in {src}')
                text = (src/'case.out').read_text()
                if ('ORCA TERMINATED NORMALLY' not in text or
                        not re.search(r'Program Version\s+7\.0\.0', text)):
                    raise ValueError(f'incomplete calculation in {src}')
                val = re.findall(r'FINAL SINGLE POINT ENERGY\s+([-0-9.]+)', text)[-1]
                data.setdefault(name, {})[part] = float(val)
        if not args.write:
            answer, err, shift = comparison(mol, frozen, kind, data[name],
                                            backend='gpu' if args.gpu else 'cpu')
            print(name, 'gradient,dipole', answer, 'native minus physical', err, 'rest', err-shift)
    if args.save:
        args.save.write_text(json.dumps(data, indent=1)+'\n')


if __name__ == '__main__':
    main()
