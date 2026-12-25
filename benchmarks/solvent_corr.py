"""Correlation methods with C-PCM against ORCA 7.0.0 on the cavity of ORCA.

    python -m benchmarks.solvent_corr                 # compare with stored values
    python -m benchmarks.solvent_corr --inputs DIR    # write the ORCA inputs
    python -m benchmarks.solvent_corr --collect DIR   # read the outputs into the JSON

``Cavity`` rebuilds the default Gaussian van der Waals surface of ORCA and uses
its potential of point charges, so solvated energies can be compared directly.
"""
import json
import pathlib
import re
import sys

import numpy as np
from pyscf import dft, gto, scf
from pyscf.dft import gen_grid
from pyscf.solvent import pcm
from scipy.special import erf

from electrolites import eda_nocv, solvent_corr

DATA = pathlib.Path(__file__).with_name('data')/'solvent_corr_orca7.json'
EPS, EPS_WATER = 78.3553, 80.151       # the second value is that of CPCM(Water)
GEOMETRY = {'h2o': (0, 'O 0 0 0\nH .1 .75 .52\nH 0 -.78 .6\n'),
            'nh2': (1, 'N 0 0 0\nH 0 .802 .614\nH .1 -.803 .617\n')}
DIMER = [('O', 1, -1.551007, -.114520, 0.), ('H', 1, -1.934259, .762503, 0.),
         ('H', 1, -.599677, .040712, 0.), ('O', 2, 1.350625, .111469, 0.),
         ('H', 2, 1.680398, -.373741, -.758561), ('H', 2, 1.680398, -.373741, .758561)]
# keywords after the reference and the extra input blocks
METHODS = {
    'ccsdt': ('CCSD(T) NoRI', '%mdci STol 1e-9 MaxIter 100 end\n'),
    'qcisdt': ('QCISD(T) NoRI', '%mdci STol 1e-9 MaxIter 100 end\n'),
    'mp2': ('MP2 NoRI EnGrad', '%mp2 Density Relaxed end\n'),
    'kappa': ('RI-MP2 NoRI def2-SVP/C',
              '%mp2\n DoRegMP2 true\n RegMP2Type 0\n RegMP2Kappa 1.1\nend\n'),
    'oo': ('OO-RI-MP2 NoRI def2-SVP/C', ''),
    'b2plyp': ('RI-B2PLYP NoRI NoCOSX def2-SVP/C DefGrid3 EnGrad', '%mp2 Density Relaxed end\n'),
    'rpa': ('PBE NoRI def2-SVP/C DefGrid3 RPAC EnGrad',
            '%method\n RPACNPoints 60\n Density 2\n Z_Tol 1e-9\nend\n')}
TERMS = {'interaction': 'Bond Energy', 'orbital_ts': 'Orbital Energy',
         'electrostatic': 'Electrostatic Energy', 'pauli_kinetic_potential': 'Pauli Energy',
         'delta_xc0': r'Delta E\^0\(XC\)', 'solvent': 'Delta CPCM Dielectric'}


class Cavity(pcm.PCM):
    """Default C-PCM surface of ORCA 7: ISWIG switching, 110 (H), 194 (N, O)
    points, points with a switching function below 1e-7 removed. The charges
    are Gaussian in S and points in the solute potential."""
    LEB = {1: (110, 4.901), 7: (194, 4.903), 8: (194, 4.903)}

    def build(self, ng=None):
        super().build(ng)
        mol, x = self.mol, self.mol.atom_coords()
        z = [gto.charge(mol.atom_symbol(i)) for i in range(mol.natm)]
        rad = [1.2*pcm.modified_Bondi[q] for q in z]
        rows, slices, n0 = [], [], 0
        for i, (q, r) in enumerate(zip(z, rad)):
            ng, xi = self.LEB[q]
            u = gen_grid.MakeAngularGrid(ng)
            p, w = x[i]+r*u[:, :3], 4*np.pi*u[:, 3]
            zeta, f = xi/(r*np.sqrt(w)), np.ones(ng)
            for k in range(mol.natm):
                if k != i:
                    d = np.linalg.norm(p-x[k], axis=1)
                    f *= 1-.5*(erf(zeta*(rad[k]-d))+erf(zeta*(rad[k]+d)))
            keep = f > 1e-7
            rows.append(np.c_[p, f, zeta, w, w*r*r*f, np.full(ng, r), u[:, :3]][keep])
            slices.append([n0, n0+keep.sum()])
            n0 += keep.sum()
        t = np.vstack(rows)
        self.surface.update(grid_coords=t[:, :3], switch_fun=t[:, 3], charge_exp=t[:, 4],
                            weights=t[:, 5], area=t[:, 6], R_vdw=t[:, 7], norm_vec=t[:, 8:],
                            gslice_by_atom=slices)
        s = pcm.get_D_S(self.surface, with_S=True, with_D=False)[1]
        f = (self.eps-1)/self.eps
        self._intermediates = dict(S=s, D=None, A=None, K=s, R=-f*np.eye(n0), f_epsilon=f)
        self.surface['charge_exp'] = np.full(n0, 1e9)       # points in the potential
        grid = gto.fakemol_for_charges(t[:, :3], expnt=self.surface['charge_exp']**2)
        self.v_grids_n = mol.atom_charges() @ gto.mole.intor_cross(
            'int2c2e', gto.fakemol_for_charges(x), grid)


Cavity.__name__ = 'PCM'         # the name selects the solvent model


# ------------------------------------------------------------------ ORCA
def inputs(path):
    base = 'def2-SVP VeryTightSCF NoFrozenCore NoAutoStart'
    tight = '%scf\n TolE 1e-11\n TolG 1e-8\n Thresh 1e-13\n TCut 1e-14\nend\n'
    jobs = {}
    for mol, (spin, xyz) in GEOMETRY.items():
        for key, (kw, block) in METHODS.items():
            ref = 'UR'[spin == 0] + ('KS' if key in ('b2plyp', 'rpa') else 'HF')
            for s in ('vac', '0', '1', '2') if key == 'ccsdt' else ('vac', 'cpcm'):
                extra = f' CPCMccm {s}\n' if s.isdigit() else ''
                solv = '' if s == 'vac' else f'%cpcm\n epsilon {EPS}\n{extra}end\n'
                jobs[f'{mol}_{key}_{s}'] = (
                    f'! {ref} {kw} {base}{"" if s == "vac" else " CPCM"}\n{tight}{solv}{block}'
                    f'* xyz 0 {spin+1}\n{xyz}*\n')
    for xc, grid in (('HF', ''), ('PBE', ' DefGrid3')):
        kw = f'{xc} def2-SVP VeryTightSCF NoRI{grid} CPCM(Water)'
        jobs[f'eda_{xc}'] = (f'! {kw} EDA NoAutoStart\n%eda\n Frag1 "{kw}"\n Frag2 "{kw}"\nend\n'
                             '* xyz 0 1\n' + ''.join(f'{a}({i}) {x} {y} {z}\n'
                                                     for a, i, x, y, z in DIMER) + '*\n')
    for name, text in jobs.items():
        d = pathlib.Path(path)/name
        d.mkdir(parents=True, exist_ok=True)
        (d/'calc.inp').write_text(text)


def collect(path):
    out = {}
    for d in sorted(pathlib.Path(path).iterdir()):
        text = (d/'calc.out').read_text() if (d/'calc.out').exists() else ''
        if 'ORCA TERMINATED NORMALLY' not in text:
            print('skipped', d.name)
            continue

        def last(pattern, default=None):
            found = re.findall(pattern+r'\s*[.:]*\s*(-?\d+\.\d+)', text)
            return float(found[-1]) if found else default
        if d.name.startswith('eda'):
            out[d.name] = {k: last(v) for k, v in TERMS.items()}
            continue
        r = {'e_tot': last('FINAL SINGLE POINT ENERGY')}
        for key, pattern in (('e_ccsd', r'E\(CCSD\)'), ('term', r'included in E\(CORR\)\)')):
            if last(pattern) is not None:
                r[key] = last(pattern)
        if (d/'calc.engrad').exists():
            g = (d/'calc.engrad').read_text().split('gradient in Eh/bohr')[1].split('atomic')[0]
            r['gradient'] = [float(x) for x in re.findall(r'-?\d+\.\d+', g)]
        out[d.name] = r
    DATA.write_text(json.dumps(out, indent=1)+'\n')


# ------------------------------------------------------------ comparison
def molecule(name, coords=None):
    spin, xyz = GEOMETRY[name]
    mol = gto.M(atom=xyz, spin=spin, basis='def2-svp', verbose=0)
    return mol if coords is None else mol.set_geom_(coords, unit='Bohr', inplace=False)


def reference(mol, xc=None, solvent=True, eps=EPS):
    if xc is None:
        mf = (scf.UHF if mol.spin else scf.RHF)(mol)
    else:
        mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc=xc)
        mf.grids.atom_grid, mf.grids.prune = (99, 590), None
    if solvent:
        cav = Cavity(mol)
        cav.eps = eps
        mf = mf.PCM(cav)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-7, 200
    mf.run()
    if not mf.converged:
        raise RuntimeError('SCF not converged')
    return mf


def compute(key, mol, solvent):
    from electrolites import oomp2
    ri = 'def2-svp-ri'
    if key == 'b2plyp':
        mf = reference(mol, '.53*HF + .47*B88, .73*LYP', solvent)
        return solvent_corr.MP2(mf, ri, c_os=.27, c_ss=.27).run().e_tot
    if key == 'rpa':
        return solvent_corr.RPA(reference(mol, 'PBE', solvent), auxbasis=ri, nw=60,
                                x0=2.5).run().e_tot
    mf = reference(mol, None, solvent)
    if key == 'mp2':
        from pyscf import mp
        ref = solvent_corr.in_field(mf) if solvent else mf
        return float(mf.e_tot + mp.MP2(ref).kernel()[0])
    if key == 'kappa':
        return solvent_corr.MP2(mf, ri, kappa=1.1).run().e_tot
    if key == 'oo':
        return (solvent_corr if solvent else oomp2).OOMP2(mf, ri).run().e_tot
    from electrolites import cc_family
    return cc_family.kernel(solvent_corr.in_field(mf) if solvent else mf, 'qcisd(t)').e_tot


def derivative(key, mol, direction, h=2e-3):
    x = mol.atom_coords()
    e = [compute(key, mol.set_geom_(x+t*h*direction, unit='Bohr', inplace=False), True)
         for t in (1, -1, 2, -2)]
    return (8*(e[0]-e[1])-(e[2]-e[3]))/(12*h)


def main():
    ref = json.loads(DATA.read_text())
    print('Eh, this work and difference from ORCA')
    for name in GEOMETRY:
        mol = molecule(name)
        mf = reference(mol)
        for s, scheme in enumerate(solvent_corr.SCHEMES):
            cc = solvent_corr.CCSD(mf, scheme).run()
            e = cc.e_tot
            t = e + cc.ccsd_t()
            r = ref.get(f'{name}_ccsdt_{s}')
            line = f'{name} CCSD(T) {scheme:7s} {t:16.9f}  solvent term {cc.e_solvent:12.9f}'
            if r is not None:
                line += (f'  CCSD {e-r["e_ccsd"]:+.1e}  CCSD(T) {t-r["e_tot"]:+.1e}'
                         f'  term {cc.e_solvent-r.get("term", 0.):+.1e}')
            print(line)
        rng = np.random.default_rng(3)
        direction = rng.normal(size=(mol.natm, 3))
        for key in ('qcisdt', 'mp2', 'kappa', 'oo', 'b2plyp', 'rpa'):
            v, c = ref[f'{name}_{key}_vac'], ref[f'{name}_{key}_cpcm']
            ev, ec = compute(key, mol, False), compute(key, mol, True)
            line = (f'{name} {key:7s} {ec:16.9f}  vacuum {ev-v["e_tot"]:+.1e}  C-PCM '
                    f'{ec-c["e_tot"]:+.1e}  shift {ec-ev-c["e_tot"]+v["e_tot"]:+.1e}')
            if 'gradient' in c:
                g = np.reshape(c['gradient'], (-1, 3))
                line += (f'  slope {derivative(key, mol, direction):.7f}'
                         f' (ORCA {float((g*direction).sum()):.7f})')
            print(line)
    mol = gto.M(atom=[(a, r) for a, _, *r in DIMER], basis='def2-svp', verbose=0)
    for xc in (None, 'PBE'):
        r = eda_nocv.eda(reference(mol, xc, eps=EPS_WATER), [[0, 1, 2], [3, 4, 5]], conv_tol=1e-12)
        q = ref[f'eda_{xc or "HF"}']
        print(f'EDA water dimer {xc or "HF"}:',
              ', '.join(f'{k} {r[k]:.7f} ({r[k]-q[k]:+.1e})' for k in TERMS))


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] in ('--inputs', '--collect'):
        (inputs if sys.argv[1] == '--inputs' else collect)(sys.argv[2])
    else:
        main()
