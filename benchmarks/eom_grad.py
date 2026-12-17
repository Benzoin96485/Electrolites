"""Compare analytic DF EOM-EE-CCSD gradients with ORCA 7 AUTOCI."""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np
from pyscf import gto, scf


DATA = Path(__file__).with_name('data') / 'eom_grad_orca7.json'


def extract(folder):
    """Read one calc.inp and control.out per directory, requiring matched roots."""
    data = {}
    for path in sorted(Path(folder).glob('*/calc.inp')):
        inp = path.read_text()
        out = path.with_name('control.out').read_text()
        # ORCA 7 manual section 3.13.5 excludes FrozenCore for AUTOCI EOM.
        # A normally terminated job alone does not validate this setting.
        flags = ('cc-pVDZ AUTOCI-EOM-CCSD', 'NoFrozenCore', 'EnGrad', 'NoSym')
        hf = re.search(r'!\s*(RHF|UHF)\s+cc-pVDZ', inp)
        if not hf or not all(flag in inp for flag in flags) or re.search(r'\bFrozenCore\b', inp):
            raise ValueError(f'unexpected input in {path}')
        required = ('Program Version 7.0.0', 'ORCA TERMINATED NORMALLY',
                    'EOM-CCSD converged', 'EOM-CCSD LHS converged',
                    'Z-vector equation converged', 'CARTESIAN GRADIENT (ANALYTIC)')
        if not all(flag in out for flag in required):
            raise ValueError(f'incomplete gradient in {path.parent}')
        n = int(re.search(r'NRoots\s*=\s*(\d+)', inp)[1])
        root = int(re.search(r'IRoot\s*=\s*(\d+)', inp)[1])
        current = int(re.search(r'Current IROOT is\s*\.\.\.\s*(\d+)', out)[1])
        vals = np.array(re.findall(
            r'Total energy:\s*([-\d.]+) au\s+Excitation energy:\s*([-\d.]+) au', out),
            dtype=float)
        if (current != root or not 1 <= root <= n or vals.shape != (2*n, 2)
                or np.min(vals[:, 1]) < 1e-6 or np.max(abs(vals[:n]-vals[n:])) > 1e-7):
            raise ValueError(f'inconsistent left and right roots in {path.parent}')
        header, atom = inp.split('* xyz ')[1].split('*')[0].strip().split('\n', 1)
        charge, mult = map(int, header.split())
        labels = [line.split()[0] for line in atom.splitlines()]
        lines = out.split('CARTESIAN GRADIENT (ANALYTIC)')[1].splitlines()
        g = np.array([line.split()[1:] for line in lines[2:2+len(labels)]], dtype=float)
        if g.shape != (len(labels), 3) or not np.isfinite(g).all():
            raise ValueError(f'invalid Cartesian gradient in {path.parent}')
        blocks = [b for b in out.split('DIPOLE MOMENT')[1:]
                  if re.search(r'Method\s*:\s*AUTOCI', b)
                  and re.search(r'Level\s*:\s*Relaxed density', b)]
        if len(blocks) != 1:
            raise ValueError(f'expected one relaxed AUTOCI dipole in {path.parent}')
        dipole = re.search(r'Total Dipole Moment\s*:\s*([^\n]+)', blocks[0])
        if not dipole or len(dipole[1].split()) != 3:
            raise ValueError(f'invalid relaxed dipole in {path.parent}')
        mu = list(map(float, dipole[1].split()))
        if not np.isfinite(mu).all():
            raise ValueError(f'nonfinite relaxed dipole in {path.parent}')
        data[path.parent.name] = dict(atom=atom, spin=mult-1, charge=charge, reference=hf[1],
                                      nroots=n, index=root-1, energy=vals[root-1, 0],
                                      excitation=vals[root-1, 1], gradient=g.tolist(), dipole=mu)
    if not data:
        raise ValueError('no controls found')
    return data


def run(case, auxbasis=None, *, frozen=None):
    from electrolites.dfccsd import DFCCSD
    from electrolites.dfuccsd import DFUCCSD

    mol = gto.M(atom=case['atom'], spin=case['spin'], charge=case['charge'],
                basis='cc-pvdz', verbose=0)
    uhf = case['reference'] == 'UHF'
    mf = (scf.UHF if uhf else scf.RHF)(mol)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-9, max_cycle=200)
    assert mf.converged
    mc = (DFUCCSD if uhf else DFCCSD)(mf, auxbasis=auxbasis, frozen=frozen)
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    result = mc.eomee_grad(case['index'], nroots=case['nroots'])
    coeff = np.asarray(mc.mo_coeff)
    dm = coeff @ np.asarray(result.dm1) @ coeff.swapaxes(-1, -2)
    if uhf:
        dm = dm.sum(axis=0)
    dipole = scf.hf.dip_moment(mol, dm, unit='AU', verbose=0)
    return result, dipole


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extract', type=Path)
    parser.add_argument('--auxbasis')
    parser.add_argument('cases', nargs='*')
    args = parser.parse_args()
    if args.extract:
        print(json.dumps(extract(args.extract), indent=2))
        raise SystemExit
    rows = json.loads(DATA.read_text())
    print('case  |dE|  |domega|  max|dg|  max|sum(g)|  seconds  density_error  max|dmu|')
    for name in args.cases or rows:
        row = rows[name]
        start = time.perf_counter()
        result, dipole = run(row, args.auxbasis)
        de = abs(result.energy - row['energy'])
        dw = abs(result.excitation - row['excitation'])
        dg = np.max(abs(result.gradient - row['gradient']))
        ds = np.max(abs(result.gradient.sum(axis=0)))
        du = np.max(abs(dipole - row['dipole']))
        print(name, de, dw, dg, ds, time.perf_counter() - start, result.density_error, du,
              flush=True)
        assert abs(result.density_error) < 1e-8
        assert ds < 1e-8
        if args.auxbasis is None:
            assert max(de, dw, dg) < 1e-3
            assert du < 1e-2
        elif args.auxbasis.lower() == 'cc-pv5z-ri':
            assert max(de, dw, dg) < 1e-5
            assert du < 1e-4
    print('all passed')
