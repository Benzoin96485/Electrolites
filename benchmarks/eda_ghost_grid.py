"""Rebuild counterpoise electrostatics using exported native fragment densities.

The input tree comes from benchmarks.eda_multifragment. Use --substitute
to reconverge just one density, holding the other and all operators fixed.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from pyscf import dft, scf

from benchmarks import eda_multifragment as study
from benchmarks import eda_spin_endpoint as spin

CASES = ('aqua', 'linear', 'bent', 'three')
# ORCA orders m = 0, +1, -1, +2, -2, ... with a different f(±3) phase.
PERM = ([0], [1, 2, 0], [4, 2, 0, 1, 3], [6, 4, 2, 0, 1, 3, 5])


def density(mol, path, *, units='Angs', key='scfp'):
    """Transform the exported real spherical density. Check against both S and N."""
    a = json.loads(path.read_text())['Molecule']
    if (units not in ('Angs', 'Bohrs') or a['CoordinateUnits'] != units or a['HFTyp'] != 'RHF' or
            a['Multiplicity'] != 1 or a['Charge'] != mol.charge):
        raise ValueError(f'{path}: wrong state or units')
    coords = mol.atom_coords(unit='Angstrom' if units == 'Angs' else 'Bohr')
    np.testing.assert_allclose([b['Coords'] for b in a['Atoms']], coords,
                               rtol=0., atol=1.e-8)
    np.testing.assert_array_equal([b['NuclearCharge'] for b in a['Atoms']], mol.atom_charges())
    labels = a['MolecularOrbitals']['OrbitalLabels']
    shells = [(int(re.match(r'\d+', s)[0]), 'spdf'.index(s.split()[1][1])) for s in labels]
    indices, signs = [], []
    for atom, l in sorted(set(shells)):
        ids = np.flatnonzero([s == (atom, l) for s in shells]).reshape(-1, 2*l+1)
        indices.extend(ids[:, PERM[l]].ravel())
        phase = [-1, 1, 1, 1, 1, 1, -1] if l == 3 else [1]*(2*l+1)
        signs.extend(phase*len(ids))
    order = np.ix_(indices, indices)
    phase = np.outer(signs, signs)
    s = mol.intor_symmetric('int1e_ovlp')
    exported = np.array(a['S-Matrix'])[order]*phase
    np.testing.assert_allclose(exported, s, atol=6.e-9, rtol=0.)
    if key not in ('scfp', 'pmp2re', 'pmp2ur'):
        raise ValueError('unknown exported density')
    d = np.array(a['Densities'][key])[order]*phase
    np.testing.assert_allclose(d, d.T, rtol=0., atol=1.e-11)
    if key == 'scfp':
        np.testing.assert_allclose(.5*d@s@d, d, rtol=0., atol=5.e-9)
    np.testing.assert_allclose((d*s).sum(), mol.nelectron, rtol=0., atol=4.e-8)
    return d


def electrostatic(mol, fragments, densities):
    """Cross energy using nuclear repulsion, one-electron operators and full J."""
    a, b = fragments
    x, y = densities
    va, vb = [scf.hf.get_hcore(k)-k.intor_symmetric('int1e_kin') for k in fragments]
    j = scf.hf.get_jk(mol, x, with_k=False)[0]
    return (mol.energy_nuc()-a.energy_nuc()-b.energy_nuc()
            + (vb*x+va*y+j*y).sum())


def substitute(mol, fragments, dm, i, mode):
    from electrolites.eda_nocv import refine_grid
    f = dft.RKS(fragments[i], xc='PBE0')
    f.conv_tol, f.conv_tol_grad, f.direct_scf_tol = 1.e-12, 1.e-8, 1.e-14
    f.grids.level = 6
    f.small_rho_cutoff = 0.
    center = mol.atom_symbol(0)
    if mode == 'center':
        refine_grid(f, center)
    elif mode == 'ligands':
        refine_grid(f, [mol.atom_symbol(i) for i in range(1, mol.natm)])
    elif mode != 'default':
        f.grids.prune = None
        if mode != 'full':
            f.grids.atom_grid = {center: (int(mode), 974)}
    x = dm[i]
    s = f.get_ovlp()
    g = f.get_fock(dm=x)
    grad = abs(g@x@s-s@x@g).max()
    f.kernel(dm0=x)
    if not f.converged:
        raise RuntimeError('failed fragment SCF')
    a = f.make_rdm1()
    trial = list(dm)
    trial[i] = a
    shift = electrostatic(mol, fragments, trial)-electrostatic(mol, fragments, dm)
    return dict(fragment=i+1, mode=mode, points=len(f.grids.weights), density=abs(x-a).max(),
                gradient=grad, shift=shift)


def radial_input(folder, name, angular, radial):
    text = (folder/'refine'/f'{name}-PBE0-1'/'calc_frag2.inp').read_text()
    old = 'AngularGrid 7 IntAcc 10'
    if text.count(old) != 1:
        raise ValueError(f'{name}: expected refined ligand input')
    return text.replace(old, f'AngularGrid {angular} IntAcc {radial}')


RADIAL = [(7, 14), (7, 18), (8, 12)]


def radial_controls(folder, name, mol, fragments, dm, exporter):
    for ang, rad in RADIAL:
        job = folder/'ghostgrid'/f'{name}-{ang}-{rad}'
        if radial_input(folder, name, ang, rad) != (job/'calc.inp').read_text():
            raise ValueError('changed radial control')
        out = (job/'calc.out').read_text()
        ok = 'ORCA TERMINATED NORMALLY' in out
        if 'Program Version 7.0.0' not in out or (job/'status').read_text().strip() != '0':
            raise ValueError(f'{job}: unexpected version or status')
        if ang == 8:
            if ok or 'unknown parameters for the chosen AngularGrid' not in out:
                raise ValueError('changed negative control')
            yield dict(name=name, angular=ang, radial=rad, normal=ok)
            continue
        if not ok:
            raise ValueError(f'{job}: failed radial control')
        if exporter:
            (job/'calc.json.conf').write_text(json.dumps(spin.CONFIG))
            subprocess.run([str(exporter.resolve()), 'calc.gbw'], cwd=job,
                           check=True, stdout=subprocess.DEVNULL)
        d = density(fragments[1], job/'calc.json')
        diff = electrostatic(mol, fragments, [dm[0], d])-electrostatic(mol, fragments, dm)
        yield dict(name=name, angular=ang, radial=rad, normal=ok, shift=diff)


def audit(folder, name, exporter=None, substitute_modes=(), radial=False):
    from electrolites.eda_nocv import _ghosted_mol
    m = study.molecule(name)
    frag = [_ghosted_mol(m, [0], m.charge, 0),
            _ghosted_mol(m, list(range(1, m.natm)), 0, 0)]
    for sub, xc in [('cases', 'HF'), ('cases', 'PBE0'), ('refine', 'PBE0')]:
        path = folder/sub/f'{name}-{xc}-1'
        result = study.native(path, name, xc, True, refine=sub == 'refine')
        if exporter:
            spin.export(path, exporter)
        dm = [density(k, path/f'calc_frag{i+1}.json') for i, k in enumerate(frag)]
        ref = result['terms']['electrostatic']
        value = electrostatic(m, frag, dm)
        yield dict(name=name, family=sub, xc=xc, reference=ref, residual=value-ref)
    for mode in substitute_modes:
        for i in ((0, 1) if mode == 'default' else (1,)):
            yield dict(name=name, **substitute(m, frag, dm, i, mode))
    if radial:
        yield from radial_controls(folder, name, m, frag, dm, exporter)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--folder', type=Path, required=True)
    p.add_argument('--exporter', type=Path)
    p.add_argument('--case', choices=CASES, nargs='+', default=CASES)
    p.add_argument('--write-radial', action='store_true')
    p.add_argument('--radial', action='store_true')
    p.add_argument('--substitute', nargs='+', default=[],
                   choices=['default', 'center', 'ligands', 'full', '260', '520'])
    args = p.parse_args()
    for name in args.case:
        if args.write_radial:
            for a, r in RADIAL:
                d = args.folder/'ghostgrid'/f'{name}-{a}-{r}'
                d.mkdir(parents=True)
                (d/'calc.inp').write_text(radial_input(args.folder, name, a, r))
            continue
        for row in audit(args.folder, name, args.exporter, args.substitute, args.radial):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
