"""ORCA 7 fixed-orbital checks for the experimental quadratic FIC-MRCC model.

python -m benchmarks.fic_mrcc_orca --run NEW_DIRECTORY
python -m benchmarks.fic_mrcc_orca --collect DIRECTORY
python -m benchmarks.fic_mrcc_orca [--case ch2] [--gpu]
"""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.tools import molden

from benchmarks.fic_ddci3 import CH2, LIH, NH2
from benchmarks.fic_mrcc import dense
from electrolites.fic_mrcc import fic_mrcc

DATA = Path(__file__).with_name('data')/'fic_mrcc_orca7.json'
BEH2 = ' Be 0 0 0\n H 0 0 2.5\n H 0.1 0.1 -2.6'
H4 = ' H 0 0 0\n H 2 0 0\n H 0 2.3 0\n H 2 2.3 0'
DISTORTED = H4.rsplit('\n', 1)[0]+'\n H 1.9 2.3 .1'
GHOST = '\n H: 0.1 0.3 7.0'
# geometry, active electrons, active orbitals, twice the spin, frozen orbitals, states
CASES = {
    'ch2': (CH2, 2, 2, 0, 0, 1),
    'ch2-fc': (CH2, 2, 2, 0, 1, 1),
    'ch2-natural': (CH2, 2, 2, 0, 0, 1),
    'ch2-triplet': (CH2, 4, 4, 2, 0, 1),
    'nh2-fc': (NH2, 3, 2, 1, 1, 1),
    'beh2': (BEH2, 2, 2, 0, 0, 1),
    'lih': (LIH, 2, 2, 0, 0, 1),
    'lih2': (LIH, 2, 2, 0, 0, 2),
    'h4': (H4, 2, 2, 0, 0, 1),
    'h4open': (DISTORTED, 2, 2, 0, 0, 1),
    'h4-ghost': (H4+GHOST, 2, 2, 0, 0, 1),
    'h4open-ghost': (DISTORTED+GHOST, 2, 2, 0, 0, 1),
    'h4-321': (H4, 2, 2, 0, 0, 1),
    'h4-default': (H4, 2, 2, 0, 0, 1),
    'h4-triplet': (H4, 2, 2, 2, 0, 1),
    'lih-24': (LIH, 2, 4, 0, 0, 1),
    'beh2-23': (BEH2, 2, 3, 0, 0, 1),
}


def _basis(name):
    return '3-21G' if name == 'h4-321' else 'STO-3G'


def _mol(name):
    atom, _, _, spin, _, _ = CASES[name]
    return gto.M(atom=atom.replace('H:', 'ghost-H'), spin=spin, unit='Bohr',
                 basis=_basis(name), verbose=0)


def deck(name):
    atom, ne, na, spin, nf, nr = CASES[name]
    core = 'FrozenCore' if nf else 'NoFrozenCore'
    density = ' Density Linearized\n NatOrbs true\n' if name == 'ch2-natural' else ''
    cutoffs = '' if name == 'h4-default' else ' NThresh 1e-6\n D3TPre 0\n D4TPre 0\n D5TPre 0\n'
    return f"""! {_basis(name)} VeryTightSCF NoRI NoCOSX {core} NoSym KeepDens Bohrs NoAutoStart
%maxcore 1400
%casscf
 nel {ne}
 norb {na}
 mult {spin+1}
 nroots {nr}
 MaxIter 100
end
%autoci
 CIType FIC-MRCC
{cutoffs} STol 1e-9
{density} MaxIter 100
end
* xyz 0 {spin+1}
{atom}
*
"""


def run_case(path, name):
    exe = shutil.which('orca')
    if not exe:
        raise ValueError('put ORCA 7.0.0 on PATH with orca_2mkl')
    path.mkdir()
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        (path/'case.inp').write_text(deck(name))
        shutil.copy(path/'case.inp', work)
        with (path/'case.out').open('w') as fp:
            job = subprocess.run([exe, 'case.inp'], cwd=work, stdout=fp, stderr=subprocess.STDOUT)
        (path/'returncode').write_text(str(job.returncode))
        if (work/'case.property.txt').exists():
            shutil.copy(work/'case.property.txt', path)
        if name == 'ch2-natural':
            nat, = work.glob('case.mult.1.root.0.*.nat')
            shutil.copy(nat, work/'natural.gbw')
        for base in ('case', 'natural') if name == 'ch2-natural' else ('case',):
            subprocess.run([Path(exe).with_name('orca_2mkl'), base, '-molden'], cwd=work,
                           stdout=subprocess.DEVNULL, check=True)
            shutil.copy(work/(base+'.molden.input'), path)


def _orbitals(path, mol):
    # ORCA uses Bq for a ghost centre. PySCF parses X-H in the atom table.
    text = path.read_text()
    if 'Bq' in text and not np.any(mol.atom_charges() == 0):
        raise ValueError('unexpected ghost centre')
    with tempfile.NamedTemporaryFile(mode='w') as f:
        f.write(re.sub(r'^Bq(\s+)', r'X-H\1', text, flags=re.M))
        f.flush()
        src, _, mo, _, _, _ = molden.load(f.name, verbose=0)
    np.testing.assert_allclose(src.atom_coords(), mol.atom_coords(), atol=1.e-9, rtol=0.)
    return mo


def collect(path, name):
    inp = (path/'case.inp').read_text()
    out = (path/'case.out').read_text()
    rc = int((path/'returncode').read_text())
    if inp != deck(name) or 'Program Version 7.0.0' not in out:
        raise ValueError(f'input or ORCA version mismatch for {name}')
    if not re.search(r'Correlation treatment\s+\.\.\. FIC-MRCC\b', out):
        raise ValueError(f'unexpected method for {name}')
    mol = _mol(name)
    _, _, _, spin, nf, nr = CASES[name]
    normal = 'ORCA TERMINATED NORMALLY' in out
    counts = [int(w) for w in re.findall(r'(\d+) coefficients to optimize in the FIC-MRCC', out)]
    if len(counts) != nr:
        raise ValueError(f'incomplete FIC-MRCC setup for {name}')
    result = dict(input=inp, version='7.0.0', method='FIC-MRCC', returncode=rc, normal=normal,
                  reported_coefficients=counts)
    overlap = mol.intor_symmetric('int1e_ovlp')
    for base in ('case', 'natural') if name == 'ch2-natural' else ('case',):
        mo = _orbitals(path/(base+'.molden.input'), mol)
        np.testing.assert_allclose(mo.T @ overlap @ mo, np.eye(mol.nao), atol=1.e-8, rtol=0.)
        result['mo' if base == 'case' else 'natural'] = mo.tolist()
    convergence = [int(w) for w in re.findall(r'Convergence reached in (\d+) iterations', out)]
    if not normal:
        failure = 'Error TMatrixContainers::AddMatrix - Failed to set FilePointer'
        if (name not in ('h4', 'h4open', 'h4-default', 'h4-triplet')
                or failure not in out or convergence
                or 'ORCA finished by error termination in AUTOCI' not in out):
            raise ValueError(f'unexpected ORCA failure for {name}')
        result.update(failure=failure, e_ref=[float(re.search(
            r'Final CASSCF energy\s+:\s+([-\d.]+)', out)[1])])
        return result
    if rc or len(convergence) != nr:
        raise ValueError(f'unconverged result for {name}')
    text = (path/'case.property.txt').read_text()
    prop = text.split('$AutoCI_Energies')[1].split('$End')[0]
    if int(re.search(r'&numOfCorrEl \[.*?\]\s+(\d+)', prop)[1]) != mol.nelectron-2*nf:
        raise ValueError(f'frozen-core mismatch for {name}')

    def values(key):
        rows = prop.split('&'+key+' ')[1].splitlines()[3:3+nr]
        return np.array([float(row.split()[1]) for row in rows])

    ref, corr, energy = map(values, ('refEnergy', 'corrEnergy', 'totalEnergy'))
    if (len(ref) != nr or np.max(abs(ref+corr-energy)) > 1.e-10
            or np.any(values('Mult') != spin+1)):
        raise ValueError(f'inconsistent AutoCI energies or spin for {name}')
    printed = float(re.search(r'FINAL SINGLE POINT ENERGY\s+([-\d.]+)', out)[1])
    w = [float(x) for x in re.findall(r'WRef\(C0\)\s+\.\.\.\s+([\d.]+)', out)]
    if abs(printed-min(energy)) > 1.e-9 or len(w) != nr:
        raise ValueError(f'incomplete result for {name}')
    result.update(e_ref=ref.tolist(), e_corr=corr.tolist(), e_tot=energy.tolist(),
                  iterations=convergence, wref=w)
    if 'natural' in result:
        data = text.split('$Natural_Orbitals')[-1].split('&OccUno ')[1]
        result['occupations'] = [float(x.split()[1]) for x in data.splitlines()[3:3+mol.nao]]
    return result


def replay(name, case, backend='cpu'):
    if case['input'] != deck(name) or case['method'] != 'FIC-MRCC' or case['version'] != '7.0.0':
        raise ValueError(f'inconsistent archive for {name}')
    _, ne, na, spin, nf, nr = CASES[name]
    mol = _mol(name)
    mc = mcscf.CASCI(scf.ROHF(mol), na, ne)
    if not spin:
        mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.conv_tol = 1.e-13
    mc.fcisolver.nroots = nr
    mc.canonicalization = False
    mc.kernel(np.array(case['mo']))
    if not np.all(mc.converged):
        raise ArithmeticError('unconverged CASCI')
    for i in range(nr):
        vector = mc.ci[i] if nr > 1 else mc.ci
        s2 = fci.spin_op.spin_square0(vector, na, mc.nelecas)[0]
        if abs(s2-.5*spin*(.5*spin+1)) > 1.e-8:
            raise ValueError(f'unexpected spin for {name}')
        r = fic_mrcc(mc, root=i, nfrozen=nf, conv_tol=1.e-10, backend=backend)
        if not r.converged:
            raise ArithmeticError(f'{name} root {i}, residual {r.residual}')
        row = dict(name=name, root=i, rank=r.dimension, e_tot=r.e_tot,
                   dref=r.e_ref-case['e_ref'][i], residual=r.residual)
        if case['normal']:
            row.update(dtot=r.e_tot-case['e_tot'][i], dcorr=r.e_corr-case['e_corr'][i],
                       dwref=r.reference_amplitude-case['wref'][i])
        else:
            e0, first, second, dm, _ = dense(mc, nf)
            row.update(native_failure=case['failure'], ddense=r.e_tot-(e0+first+second),
                       ddensity=np.max(abs(dm-r.linearized_rdm1(True))))
        if 'natural' in case:
            c = np.array(case['natural'])
            dm = (c*case['occupations']) @ c.T
            row.update(dnative_dm=np.max(abs(dm-r.linearized_rdm1(True))))
        yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path)
    mode.add_argument('--collect', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--case', choices=CASES, action='append')
    args = parser.parse_args()
    if args.run:
        args.run.mkdir(parents=True)
        for name in CASES:
            run_case(args.run/name, name)
    elif args.collect:
        data = {k: collect(args.collect/k, k) for k in CASES}
        DATA.write_text(json.dumps(data, indent=2)+'\n')
    else:
        data = json.loads(DATA.read_text())
        for name in args.case or data:
            for row in replay(name, data[name], 'gpu' if args.gpu else 'cpu'):
                print(json.dumps(row), flush=True)
