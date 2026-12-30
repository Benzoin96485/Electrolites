"""Canonical CCSD in a reconstructed ORCA 7.0.0 cavity.

Use --write DIR to make independent input directories. Run ORCA on
case.inp in each one, saving case.out. Directories with case.json.conf
also need 'orca_2json case.gbw -json'. Use --read DIR --save FILE to
compare AO densities and regenerate the compact energy and dipole archive.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf.lib.parameters import BOHR
from pyscf.scf.hf import dip_moment

from electrolites.cc_pcm import CCSD
from .solvent_corr import EPS, GEOMETRY, molecule, reference

PATH = Path(__file__).with_name('data')/'cc_pcm.json'
SCHEMES = ('pte', 'pte(s)', 'ptes-half')
MOVE = np.array([[.1, .3, -.25], [-.2, .15, .55], [.35, -.15, -.3]])
FIELD = np.array([.2, -.3, .9])
CONFIG = {'1elIntegrals': ['S'], 'MOCoefficients': True, 'BasisSet': True, 'Densities': ['all']}
STEP = .002


def systems():
    for name in GEOMETRY:
        for nf in (0, 1):
            yield name, nf


def cases():
    for name, nf in systems():
        spin, xyz = GEOMETRY[name]
        ref = 'UHF' if spin else 'RHF'
        core = 'FrozenCore' if nf else 'NoFrozenCore'
        mol = molecule(name)
        for k in ('vac', 0, 1, 2, 'default'):
            key = f'{name}-{nf}-{k}'
            pcm = ' CPCM' if k != 'vac' else ''
            ccm = '' if k == 'default' else f' CPCMccm {k}\n'
            solv = f'%cpcm\n epsilon {EPS}\n{ccm}end\n' if pcm else ''
            head = f'! {ref} CCSD NoRI def2-SVP VeryTightSCF {core} NoAutoStart{pcm}\n'
            scf = '%scf\n TolE 1e-11\n TolG 1e-8\n Thresh 1e-13\n TCut 1e-14\nend\n'
            geo = f'* xyz 0 {spin+1}\n{xyz}*\n'
            cc = '%mdci STol 1e-9 MaxIter 100'
            yield key, head+scf+solv+cc+' end\n'+geo, False
            yield key+'-d', head+scf+solv+cc+' Density Unrelaxed end\n'+geo, True
            if k in ('vac', 'default'):
                continue
            head = head.replace('VeryTightSCF', 'ExtremeSCF')
            scf = '%scf\n Thresh 1e-14\n TCut 1e-15\n MaxIter 250\n'
            tail = 'end\n'+solv+'%mdci STol 1e-10 MaxIter 150'
            yield key+'-tight', head+scf+tail+' Density Unrelaxed end\n'+geo, True
            if nf != spin:
                continue
            for probe in ('move', 'field'):
                for n in (-2, -1, 1, 2):
                    h = n*STEP
                    part, geom = '', geo
                    if probe == 'move':
                        geom = f'* xyz 0 {spin+1}\n'
                        for at, pos in enumerate((mol.atom_coords()+h*MOVE)*BOHR):
                            geom += mol.atom_symbol(at)+' '+' '.join(f'{x:.14f}' for x in pos)+'\n'
                        geom += '*\n'
                    else:
                        part = ' EField '+','.join(f'{x:.12f}' for x in h*FIELD)+'\n'
                        part += ' EFieldOrigin 0,0,0\n'
                    yield f'{key}-{probe}{n}', head+scf+part+tail+' end\n'+geom, False


def write(folder):
    for key, inp, density in cases():
        d = folder/key
        d.mkdir(parents=True, exist_ok=True)
        (d/'case.inp').write_text(inp)
        if density:
            (d/'case.json.conf').write_text(json.dumps(CONFIG)+'\n')


def _one(text, pattern):
    return float(re.findall(pattern+r'\s*([+\-.0-9]+)', text)[-1])


def extract(folder):
    energies, densities = {}, {}
    for tag, inp, density in cases():
        d = folder/tag
        if (d/'case.inp').read_text() != inp:
            raise ValueError(f'{tag} input mismatch')
        out = (d/'case.out').read_text()
        if ('ORCA TERMINATED NORMALLY' not in out or 'not fully converged' in out
                or not re.search(r'Program Version\s+7\.0\.0', out)):
            raise RuntimeError(f'{tag} needs a completed ORCA 7.0.0 output')
        row = energies[tag] = dict(total=_one(out, 'FINAL SINGLE POINT ENERGY'),
                                   ref=_one(out, r'Total Energy\s+:'))
        if '-vac' not in tag:
            row['method'] = re.findall(r'CPCM scheme\s+\.\.\.\s+(\S+)', out)[-1]
            if row['method'] != 'PTE':
                row['extra'] = _one(out, r'C-PCM corr\. term .+? \.\.\.')
        if density:
            if 'Unrelaxed density' not in out:
                raise RuntimeError(f'no unrelaxed dipole for {tag}')
            mu = re.findall(r'Total Dipole Moment\s*:\s*([^\n]+)', out)[-1]
            row['dipole'] = [float(x) for x in mu.split()]
            data = json.loads((d/'case.json').read_text())['Molecule']
            den = data['Densities']
            # This order applies only to (O,N), H, H in def2-SVP.
            p = [0, 1, 2, 4, 5, 3, 7, 8, 6, 13, 11, 9, 10, 12, 14, 15, 17, 18, 16, 19, 20, 22, 23, 21]
            idx = np.ix_(p, p)
            s = np.array(data['S-Matrix'])[idx]
            x = np.array(den['mdcip'])[idx]
            y = np.array(den.get('mdcir', np.zeros_like(x)))[idx]
            densities[tag] = np.stack((x+y, x-y))*.5
            row['trace'] = [float(np.sum(s*a)) for a in (x, y)]
    return energies, densities


def polarized(mol, field=0.):
    """Refine occupied-virtual stationarity before the final canonical SCF."""
    from scipy.linalg import expm
    from scipy.optimize import root

    mf = reference(mol)
    if field:
        h = mf.get_hcore()+field*np.einsum('x,xij->ij', FIELD, mol.intor('int1e_r'))
        en = mol.energy_nuc()-field*(mol.atom_charges() @ mol.atom_coords() @ FIELD)
        mf.get_hcore = lambda *args: h
        mf.energy_nuc = lambda *args: en
    mf.direct_scf_tol = 1.e-15
    c, occ = mf.mo_coeff, mf.mo_occ
    mask = (occ[..., :, None] == 0) & (occ[..., None, :] > 0)

    def rotated(x):
        step = np.zeros(mask.shape)
        step[mask] = x
        return c @ expm(step-step.swapaxes(-1, -2))

    def residual(x):
        mo = rotated(x)
        f = mf.get_fock(dm=mf.make_rdm1(mo, occ))
        return (mo.swapaxes(-1, -2) @ f @ mo)[mask]

    sol = root(residual, np.zeros(mask.sum()), method='krylov',
               options={'fatol': 2.e-11, 'maxiter': 20})
    if not sol.success:
        raise RuntimeError(sol.message)
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 2.e-9
    mf.kernel(dm0=mf.make_rdm1(rotated(sol.x), occ))
    if not mf.converged:
        raise RuntimeError('tight PCM SCF did not converge')
    return mf


def derivative(data, key):
    return sum(a*data[key+str(n)]['total']
               for n, a in [(-2, 1), (-1, -8), (1, 8), (2, -1)])/(12*STEP)


def compare(name, nf, data, densities=None, device='cpu'):
    """Signed differences from ORCA. Compare only the unrelaxed dipole to printed moments."""
    mol = molecule(name)
    driver = CCSD(polarized(mol), frozen=nf, device=device, tol=2.e-10)
    for k, label in enumerate((*SCHEMES, 'ptes')):
        key = f'{name}-{nf}-{min(k, 2)}'
        r = driver.kernel(label, gradient=True)
        tag = key+'-tight'
        target = data[tag]
        mu = dip_moment(mol, r.dm_unrelaxed.sum(axis=0), unit='AU', verbose=0)
        err = dict(total=r.e_tot-target['total'], extra=r.e_field-target.get('extra', 0.),
                   dipole=np.max(abs(mu-target['dipole'])))
        if densities is not None:
            err['matrix'] = np.max(abs(r.dm_unrelaxed-densities[tag]))
        if nf == mol.spin:
            err['gradient'] = np.sum(r.gradient*MOVE)-derivative(data, key+'-move')
            err['field'] = np.dot(r.dipole, FIELD)+derivative(data, key+'-field')
        yield label, {k: float(x) for k, x in err.items()}


def finite(name, device):
    """Use the reconstructed cavity at every point, including for PTED."""
    nf = GEOMETRY[name][0]
    mol = molecule(name)
    labels = (*SCHEMES, 'ptes', 'pted')
    model = CCSD(polarized(mol), frozen=nf, tol=2.e-10, device=device)
    center = [model.kernel(z, gradient=True) for z in labels]
    for kind in ['move', 'field']:
        def energy(x):
            m = mol
            if kind == 'move':
                m = mol.set_geom_(mol.atom_coords()+x*MOVE, unit='Bohr', inplace=False)
            mf = polarized(m, field=x if kind == 'field' else 0.)
            p = CCSD(mf, frozen=nf, tol=2.e-10, device=device)
            return np.array([p.kernel(z).e_tot for z in labels])
        exact = [np.sum(r.gradient*MOVE) if kind == 'move' else -r.dipole @ FIELD
                 for r in center]
        estimate = (energy(-2*STEP)-8*energy(-STEP)+8*energy(STEP)-energy(2*STEP))/(12*STEP)
        for label, r, v in zip(labels, center, exact-estimate):
            print(name, nf, label, kind, r.e_tot, 'analytic minus finite', v, flush=True)
        if not np.max(abs(exact-estimate)) < 2.e-7:
            raise AssertionError(f'{name} {kind} derivative')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--write', type=Path)
    inputs.add_argument('--read', type=Path)
    inputs.add_argument('--finite', choices=GEOMETRY)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.save and not args.read:
        parser.error('--save requires --read')
    if args.write:
        write(args.write)
        return
    device = 'gpu' if args.gpu else 'cpu'
    if args.finite:
        finite(args.finite, device)
        return
    limits = dict(total=2.e-9, extra=1.e-9, dipole=1.e-8, matrix=1.e-8,
                  gradient=4.e-7, field=4.e-7)
    data, densities = extract(args.read) if args.read else (json.loads(PATH.read_text()), None)
    for name, nf in systems():
        for label, errors in compare(name, nf, data, densities, device):
            print(name, nf, label, errors, flush=True)
            if label in SCHEMES and not all(abs(v) < limits[k] for k, v in errors.items()):
                raise AssertionError(f'{name} {nf} {label} exceeds ORCA comparison tolerance')
    if args.save:
        args.save.write_text(json.dumps(data, indent=1)+'\n')


if __name__ == '__main__':
    main()
