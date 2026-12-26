"""Replay ORCA 7 RI-FIC and DLPNO-NEVPT2 cutoff scans.

Run without arguments to check the archive. Use --run-orca NEW_DIRECTORY
to regenerate the archive in scratch, leaving the checked-in data intact.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import df, gto, mcscf, scf
from scipy.linalg import solve_triangular

from electrolites.caspt2_gpu import ORCA_NAMES
from electrolites.dlpno_nevpt2 import dlpno_nevpt2

DATA = Path(__file__).with_name('data') / 'dlpno_nevpt2_orca7.json'
BASIS = 'cc-pvdz'
AUX = 'cc-pvdz-ri'
CUTS = ('FIC', '0', '1e-13', '1e-8', '1e-6', '1e-5')
CASES = {
    'CH2': ('C 0 0 0.1; H 0 1.9 -0.9; H 0 -1.8 -1.0', 0, 2),
    'NH2': ('N 0 0 0.1; H 0 1.9 -0.9; H 0 -1.8 -1.0', 1, 3),
    'NH3': ('N 0.02 0.01 0.10; H 0.09 1.89 -0.67; H 1.52 -0.92 -0.57; '
            'H -1.61 -0.97 -0.54', 0, 2),
}


def _input(atom, spin, n, cut):
    pt = ' TrafoStep RI\n PTMethod FIC_NEVPT2' if cut == 'FIC' else f""" PTMethod DLPNO_NEVPT2
 PTSettings
  TCutPNO {cut}
  TCutDO 1e-7
  TCutMKN 1e-8
  TCutDOij 1e-8
  LMP2TolE 1e-11
  LMP2TolR 1e-10
  MaxIter 100
 end"""
    xyz = atom.replace('; ', '\n ')
    return f"""! cc-pVDZ cc-pVDZ/C TightSCF FrozenCore Bohrs
%maxcore 1800
%casscf
 nel {n}
 norb {n}
 mult {spin+1}
 nroots 1
 MaxIter 100
{pt}
end
* xyz 0 {spin+1}
 {xyz}
*
"""


def _unmarked(out):
    """Count incomplete local iterations independently of ORCA exit status."""
    missing = expected = solves = 0
    for number, line in re.findall(r'LMP2-Iter=\s*(\d+):([^\n]*)', out):
        i = int(number)
        if i == 0:
            solves += 1
            missing += bool(expected)
        elif i != expected:
            raise ValueError('broken LMP2 iteration sequence')
        expected = 0 if '=> CONVERGED' in line else i + 1
    if not solves and 'DLPNO-NEVPT2 CALCULATION FOR' in out:
        raise ValueError('missing local convergence diagnostics')
    return missing + bool(expected)


def _parse(path, *, diagnostic=False):
    out = path.read_text()
    if 'ORCA TERMINATED NORMALLY' not in out or 'Program Version 7.0.0' not in out:
        raise RuntimeError(f'expected a successful ORCA 7.0.0 calculation in {path}')
    missing = _unmarked(out)
    if missing and not diagnostic:
        raise RuntimeError(f'{missing} unconverged local equations in {path}')

    def number(pattern):
        hits = re.findall(pattern + r'\s*=\s*([-.\d]+)', out)
        if len(hits) != 1:
            raise ValueError(f'expected one {pattern} in {path}')
        return float(hits[0])

    e0 = number(r'Reference\s+Energy\s*:\s*E0')
    e2 = number(r'Total Energy Correction\s*:\s*dE')
    terms = {k: number(r'Class ' + v + r'\s*:\s*dE') for k, v in ORCA_NAMES.items()}
    if abs(e2 - sum(terms.values())) > 5e-12:
        raise ValueError(f'inconsistent class sum in {path}')
    return e0, dict(e2=e2, terms=terms)


def regenerate(root):
    """Run fresh jobs, writing only a new scratch directory."""
    from pyscf.tools import molden
    orca, converter = shutil.which('orca'), shutil.which('orca_2mkl')
    if not orca or not converter:
        raise ValueError('put ORCA 7.0.0 and orca_2mkl on PATH')
    root.mkdir()
    data = {}
    for label, (atom, spin, n) in CASES.items():
        mol = gto.M(atom=atom, basis=BASIS, unit='Bohr', spin=spin, verbose=0)
        case = data[label] = dict(atom=atom, spin=spin, n=n, results={})
        for cut in CUTS:
            path = root / (label + '-' + cut)
            path.mkdir()
            (path / 'case.inp').write_text(_input(atom, spin, n, cut))
            with (path / 'case.out').open('w') as log:
                subprocess.run([orca, 'case.inp'], cwd=path, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            energy, row = _parse(path / 'case.out')
            if abs(case.setdefault('e0', energy) - energy) > 2e-10:
                raise ValueError(f'different reference at {label} {cut}')
            case['results'][cut] = row
            if cut == 'FIC':
                subprocess.run([converter, 'case', '-molden'], cwd=path,
                               stdout=subprocess.DEVNULL, check=True)
                # Only use the coefficients. The cc-pVDZ basis and the
                # AO metric come from PySCF, with spherical s, p and d.
                c = molden.load(str(path / 'case.molden.input'), verbose=0)[2]
                s = mol.intor_symmetric('int1e_ovlp')
                if np.max(abs(c.T @ s @ c - np.eye(mol.nao))) > 1e-8:
                    raise ValueError(f'{label} orbitals do not match cc-pVDZ')
                case['occupied'] = c[:, :(mol.nelectron-n)//2+n].tolist()
    (root / DATA.name).write_text(json.dumps(data, indent=2) + '\n')
    return data


class _ActiveRI(mcscf.casci.CASCI):
    """ORCA TrafoStep RI with exact JK and RI (tu|vw) in the CAS."""

    def get_h2eff(self, mo_coeff=None):
        mo = self.mo_coeff if mo_coeff is None else mo_coeff
        if mo.shape[1] != self.ncas:
            mo = mo[:, self.ncore:self.ncore+self.ncas]
        return self.fit.ao2mo(mo)


def reference(case):
    spin, n = case['spin'], case['n']
    mol = gto.M(atom=case['atom'], unit='Bohr', basis=BASIS, spin=spin, verbose=0)
    c = np.asarray(case['occupied'])
    factor = np.linalg.cholesky(mol.intor_symmetric('int1e_ovlp'))
    metric_c = factor.T @ c
    if np.max(abs(metric_c.T @ metric_c - np.eye(c.shape[1]))) > 1e-8:
        raise ValueError('archive and AO metric disagree')
    q = np.linalg.qr(metric_c, mode='complete')[0]
    v = solve_triangular(factor.T, q[:, c.shape[1]:])
    mc = _ActiveRI(scf.ROHF(mol), n, n)
    mc.fit = df.DF(mol, AUX).build()
    mc.fix_spin_(ss=spin / 2 * (spin / 2 + 1))
    mc.canonicalization = False
    mc.kernel(np.column_stack([c, v]))
    return mc


def replay(data):
    for label, case in data.items():
        mc = reference(case)
        for cut, row in case['results'].items():
            res = dlpno_nevpt2(mc, nfrozen=1, auxbasis=AUX, t_cut_mkn=0,
                               t_cut_do=0, t_cut_pno=0 if cut == 'FIC' else float(cut))
            de0 = res.e_ref - case['e0']
            de = res.e_corr - row['e2']
            dc = max(abs(res.e_class[k] - v) for k, v in row['terms'].items())
            print(f'{label} {cut:>6s}  E2 {res.e_corr:.12f}  dE0 {de0:.2e}  '
                  f'dE2 {de:.2e}  max class {dc:.2e}')
            if abs(de0) > 1e-9 or max(abs(de), dc) > 2e-10:
                raise RuntimeError(f'{label} {cut} differs from the archive')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-orca', type=Path)
    args = parser.parse_args()
    replay(regenerate(args.run_orca) if args.run_orca else json.loads(DATA.read_text()))
