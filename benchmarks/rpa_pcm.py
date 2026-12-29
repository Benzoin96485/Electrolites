"""Build the ORCA 7 RI-RPA solvent controls and replay the energy and properties."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import dft, gto, scf
from pyscf.lib import param
from pyscf.solvent import smd

from benchmarks.rpa import CASES, GEOM
from benchmarks.solvent_corr import Cavity, EPS
from electrolites.rpa import RPA

DATA = Path(__file__).with_name('data')/'rpa_pcm_orca7.json'
NAMES = ['water HF', 'NH2 HF', 'water PBE', 'NH2 PBE', 'NH2 PBE0',
         'water PBE_S1', 'water PBE0_S2', 'NH2 PBE_S1', 'water PBE_W1',
         'water TPSS_W1']


def deck(name, solvent):
    key, xc, sigma, nw, _ = CASES[name]
    spin, xyz = GEOM[key]
    ref = ('U' if spin else 'R') + ('HF' if xc is None else 'KS ' + xc)
    extra = '' if sigma is None else f' DFTRPAC RPA_Sigma\n Sigma_DataSet "{sigma}"\n'
    token, block = {
        'vac': ('', ''),
        'cpcm': (' CPCM', f'%cpcm\n epsilon {EPS}\nend\n'),
        'smd': (' SMD(water)', ''),
    }[solvent]
    return (f'! {ref} def2-SVP def2-SVP/C NORI VeryTightSCF DefGrid3 RPAC EnGrad'
            f' NoFrozenCore NoAutoStart{token}\n'
            f'%method\n RPACNPoints {nw}\n Density 2\n Z_Tol 1e-9\n{extra}end\n'
            f'%scf TolE 1e-11 TolG 1e-9 end\n{block}* xyz 0 {spin+1}\n{xyz}*\n')


def paths(root):
    for name in NAMES:
        for solvent in ('vac', 'cpcm', 'smd'):
            yield root / (name.replace(' ', '_')+'-'+solvent), name, solvent


def write(root):
    for d, name, solvent in paths(root):
        d.mkdir(parents=True, exist_ok=True)
        (d / 'calc.inp').write_text(deck(name, solvent))


def collect(root):
    out = {'version': 'ORCA 7.0.0', 'energy': 'Eh', 'gradient': 'Eh/Bohr', 'dipole': 'au',
           'source': 'FINAL SINGLE POINT ENERGY includes CDS, RPA-Total energy excludes it',
           'cases': {}}
    for d, name, solvent in paths(root):
        inp = deck(name, solvent)
        text = (d/'calc.out').read_text()
        echo = re.findall(r'^\|\s*\d+> (.*)$', text, re.M)
        if ('ORCA TERMINATED NORMALLY' not in text or 'Program Version 7.0.0 ' not in text
                or (d/'calc.inp').read_text() != inp or echo[:-1] != inp.splitlines()
                or echo[-1].strip() != '****END OF INPUT****'):
            raise ValueError(f'{d}: verify job, version and input')

        def last(label):
            return float(re.findall(label + r'\s*[:.]*\s+([+-]?\d+\.\d+)', text)[-1])

        dip = re.findall(r'Total Dipole Moment\s*:\s*(\S+)\s+(\S+)\s+(\S+)', text)
        total = last('FINAL SINGLE POINT ENERGY')
        hf = last('RPA-Reference energy')
        rpa = last('RPA-Total energy')
        cds = last(r'SMD CDS \(Gcds\)') if solvent == 'smd' else 0.
        engrad = (d/'calc.engrad').read_text()
        check = float(engrad.split('current total energy in Eh\n#\n')[1].split('#')[0])
        g = engrad.split('gradient in Eh/bohr\n#\n')[1].split('#')[0].split()
        if (len(g) != 9 or len(dip) != 2 or abs(rpa + cds - total) > 2e-11
                or abs(check - total) > 2e-11):
            raise ValueError(f'{d}: incomplete or inconsistent properties')
        case = dict(e_hf=hf, e_corr=rpa-hf, e_cds=cds, e_tot=total,
                    dipole=list(map(float, dip[-1])), gradient=list(map(float, g)))
        if solvent != 'vac':
            surface = (d/'calc.cpcm').read_text().splitlines()
            case.update(points=int(surface[1].split()[0]),
                        area=float(next(x.split()[0] for x in surface if '# Area' in x)),
                        dielectric=last('CPCM Dielectric'))
        if solvent == 'smd':
            grad = np.loadtxt(d/'calc.smd.grd', skiprows=1)
            if grad.shape != (3, 3):
                raise ValueError(f'{d}: incorrect CDS gradient shape')
            case['cds_gradient'] = grad.ravel().tolist()
        out['cases'].setdefault(name, {})[solvent] = case
    return out


class Water(Cavity):
    """CPCM part of SMD(water) in these ORCA 7 H, O and N controls."""

    LEB = {1: (110, 4.901), 7: (194, 4.903), 8: (110, 4.901)}

    def radius(self, q):
        return {1: 1.20, 7: 1.89, 8: 1.52}[q]/param.BOHR


Water.__name__ = 'PCM'


def compute(name, solvent, *, displacement=None, field=0., grid=(99, 590)):
    """Reconstruct the ORCA cavity from atomic radii, grids and geometry."""
    key, xc, sigma, nw, x0 = CASES[name]
    spin, xyz = GEOM[key]
    mol = gto.M(atom=xyz, basis='def2-svp', spin=spin, verbose=0)
    if displacement is not None:
        mol.set_geom_(mol.atom_coords() + displacement, unit='Bohr')
    if xc is None:
        mf = scf.UHF(mol) if spin else scf.RHF(mol)
    else:
        mf = dft.UKS(mol, xc=xc) if spin else dft.RKS(mol, xc=xc)
        mf.grids.atom_grid, mf.grids.prune, mf.small_rho_cutoff = grid, None, 0.
    cds = 0.
    gcds = np.zeros((mol.natm, 3))
    if solvent == 'smd':
        cav = Water(mol)
        cav.eps = 78.355
        model = smd.SMD(mol)
        model.solvent = 'water'
        cds, gcds = smd.get_cds_legacy(model)
        mf = mf.PCM(cav)
    elif solvent == 'cpcm':
        cav = Cavity(mol)
        cav.eps = EPS
        mf = mf.PCM(cav)
    elif solvent != 'vac':
        raise ValueError(solvent)
    if field:
        h = mf.get_hcore() + field*mol.intor_symmetric('int1e_r', comp=3)[2]
        mf.get_hcore = lambda *args: h
        nuc = mol.energy_nuc() - field*(mol.atom_charges() @ mol.atom_coords()[:, 2])
        mf.energy_nuc = lambda: nuc
    mf.set(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=180).kernel()
    if not mf.converged:
        raise RuntimeError(f'{name} {solvent}: unconverged SCF')
    mp = RPA(mf, auxbasis='def2-svp-ri', sigma=sigma, nw=nw, x0=x0).run()
    return mp, cds, gcds


def compare(name, solvent):
    expected = json.loads(DATA.read_text())['cases'][name][solvent]
    mp, cds, gcds = compute(name, solvent)
    dip = mp.dip_moment()
    grad = mp.gradient(grid_response=True) + gcds
    row = dict(e_hf=mp.e_hf, e_corr=mp.e_corr, e_cds=cds, e_tot=mp.e_tot+cds,
               dipole=dip, gradient=grad.ravel())
    if solvent != 'vac':
        cav = mp.field.pcm
        dm = mp._solvent_ref.make_rdm1()
        row.update(area=cav.surface['area'].sum(),
                   dielectric=mp.field(dm if dm.ndim == 2 else dm.sum(0))[0])
        if len(cav.surface['area']) != expected['points']:
            raise AssertionError(f'{name} {solvent}: wrong cavity point count')
    if solvent == 'smd':
        row['cds_gradient'] = gcds.ravel()
    return {k: np.asarray(v)-expected[k] for k, v in row.items()}


def replay(names, models):
    for name in names:
        for model in models:
            diffs = compare(name, model)
            print(f'{name:15s} {model:5s}', ' '.join(
                f'{k}={v:.2e}' if v.ndim == 0 else f'{k}={abs(v).max():.2e}'
                for k, v in diffs.items()), flush=True)
            # Reproduce the default-grid archive, including known response
            # grid differences. Tighter comparisons are in rpa_pcm_grid.
            if name.endswith(' HF'):
                e, g, mu = 1.e-8, 2.e-8, 3.e-8
            elif CASES[name][2] is None:
                e, g, mu = 2.e-8, 1.e-6, 4.e-6
            else:
                e, g, mu = 4.e-7, 1.5e-5, 1.e-5
            limits = dict(e_tot=e, e_hf=8.e-8, e_corr=4.e-7, gradient=g, dipole=mu,
                          e_cds=2.e-9, area=3.e-6, dielectric=6.e-8, cds_gradient=4.e-9)
            for key, delta in diffs.items():
                np.testing.assert_allclose(delta, 0., rtol=0, atol=limits[key],
                                           err_msg=f'{name} {model} {key}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--write', type=Path)
    mode.add_argument('--collect', type=Path)
    mode.add_argument('--replay', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=NAMES, default=NAMES)
    parser.add_argument('--models', nargs='+', choices=['vac', 'cpcm', 'smd'],
                        default=['vac', 'cpcm', 'smd'])
    args = parser.parse_args()
    if args.write:
        write(args.write)
    elif args.collect:
        print(json.dumps(collect(args.collect), indent=2, allow_nan=False))
    else:
        replay(args.cases, args.models)
