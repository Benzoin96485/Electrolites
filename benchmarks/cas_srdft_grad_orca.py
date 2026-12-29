"""ORCA energy slopes and independent CAS-srDFT forces on the same geometry.

python -m benchmarks.cas_srdft_grad_orca
python -m benchmarks.cas_srdft_grad_orca --reopt
python -m benchmarks.cas_srdft_grad_orca --run /path/to/orca --directory NEW_DIR

The EnGrad controls check availability. Only energies enter the ORCA slopes.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

from pyscf import gto, mcscf, scf

from benchmarks.cas_srdft import setting
from benchmarks.cas_srdft_grad import overlaps
from benchmarks.ormas import BOHR
from electrolites.cas_srdft import CASsrDFT

DATA = Path(__file__).with_name('data')/'cas_srdft_grad_orca7.json'
CASES = {
    'lih': (1.55, 'Li', 'H', 2, 2, 1, 'srLDA'),
    'n2': (1.60, 'N', 'N', 6, 6, 1, 'srPBE'),
    'o2': (1.21, 'O', 'O', 8, 6, 3, 'srPBE0'),
}
STEPS = dict(center=0., m2=-.002, p2=.002, m1=-.001, p1=.001, grad=0.)


def deck(case, tag):
    r, left, right, ne, ncas, mult, xc = CASES[case]
    control = ' EnGrad' if tag == 'grad' else ''
    return f"""! TRAH VeryTightSCF DefGrid3 def2-SVP def2/JK NoAutoStart{control}
! {xc}
%method
 RangeSepMu 0.4
end
%casscf
 nel {ne}
 norb {ncas}
 mult {mult}
 nroots 1
 etol 1e-9
 gtol 1e-6
end
* xyz 0 {mult}
{left} 0 0 0
{right} 0 0 {r+STEPS[tag]*BOHR:.15f}
*
"""


def collect(directory, executable=None):
    result = dict(steps=STEPS, cases={})
    for name in CASES:
        row = result['cases'][name] = dict(deck=deck(name, 'center'), energies={})
        for tag in STEPS:
            folder = directory/(name+'-'+tag)
            text = deck(name, tag)
            if executable is not None:
                folder.mkdir(parents=True)
                (folder/'calc.inp').write_text(text)
                with (folder/'calc.out').open('w') as out:
                    subprocess.run([executable.resolve(), 'calc.inp'], cwd=folder,
                                   stdout=out, stderr=subprocess.STDOUT, check=tag != 'grad')
            if text.split() != (folder/'calc.inp').read_text().split():
                raise ValueError(f'wrong input for {folder}')
            output = (folder/'calc.out').read_text()
            version = re.search(r'Program Version\s+(\S+)', output)[1]
            if version != result.setdefault('version', version):
                raise ValueError('mixed ORCA versions')
            if tag == 'grad' and 'Analytic gradient is not available CASDFT' in output:
                row['engrad'] = 'unsupported'
                continue
            if 'ORCA TERMINATED NORMALLY' not in output:
                raise ValueError(f'incomplete ORCA run in {folder}')
            if tag == 'grad':
                row['engrad'] = 'terminated normally'
            else:
                row['energies'][tag] = float(re.search(r'FINAL SINGLE POINT ENERGY\s+(\S+)', output)[1])
    return result


def reference(case, step=0.):
    r, left, right, ne, ncas, mult, xc = CASES[case]
    mol = gto.M(atom=[[left, (0., 0., 0.)], [right, (0., 0., r/BOHR+step)]], unit='Bohr',
                spin=mult-1, basis='def2-svp', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    mc = mcscf.CASSCF(mf, ncas, ne).fix_spin_(ss=.25*(mult**2-1), shift=1.)
    mc.run(conv_tol=1.e-11, conv_tol_grad=1.e-6)
    if not mf.converged or not mc.converged:
        raise RuntimeError(f'reference failed for {case}')
    sr = CASsrDFT(mc, .4, xc, **setting(xc))
    sr.conv_tol, sr.conv_tol_v, sr.conv_tol_grad = 1.e-11, 3.e-7, 2.e-7
    sr.run(mc.mo_coeff)
    if not sr.converged:
        raise RuntimeError(f'CAS-srDFT failed for {case}')
    return sr


def slopes(e):
    c = (e['p2']-e['m2'])/.004
    f = (e['p1']-e['m1'])/.002
    return [c, f, (4*f-c)/3]


def compare(case, archive, reopt=False):
    row = archive['cases'][case]
    if row['deck'] != deck(case, 'center') or archive['steps'] != STEPS:
        raise ValueError('inconsistent comparison input')
    sr = reference(case)
    g = float(sr.nuc_grad_method().kernel()[1, 2])
    o = slopes(row['energies'])
    out = dict(case=case, version=archive['version'], engrad=row['engrad'], energy=sr.e_tot,
               delta_energy=sr.e_tot-row['energies']['center'], analytical=g, orca_fd=o,
               delta_gradient=g-o[-1])
    if reopt:
        local, ov = {}, []
        for tag, step in STEPS.items():
            if step:
                moved = reference(case, step)
                local[tag] = moved.e_tot
                ov.extend(overlaps(sr, moved))
        if min(ov) < .99:
            raise RuntimeError(f'root mismatch for {case}, overlaps {ov}')
        out.update(own_fd=slopes(local), error=g-slopes(local)[-1], min_overlap=min(ov))
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--save', type=Path)
    parser.add_argument('--reopt', action='store_true')
    parser.add_argument('--cases', nargs='+', choices=CASES, default=list(CASES))
    args = parser.parse_args()
    if args.run and not args.directory:
        parser.error('--run needs --directory for the new calculations')
    archive = collect(args.directory, args.run) if args.directory else json.loads(DATA.read_text())
    if args.save:
        args.save.write_text(json.dumps(archive, indent=2)+'\n')
    for case in args.cases:
        compare(case, archive, args.reopt)
