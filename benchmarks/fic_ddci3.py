"""FIC-DDCI3 and ORCA 7.0.0, including the unrelaxed-density failure.

    python -m benchmarks.fic_ddci3 --run NEW_SCRATCH_DIRECTORY
    python -m benchmarks.fic_ddci3 --collect SCRATCH_DIRECTORY
    python -m benchmarks.fic_ddci3 [--gpu]
    python -m benchmarks.fic_ddci3 --separation [--gpu]
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyscf import fci, gto, mcscf, scf

from electrolites.fic_mrci import fic_mrci

DATA = Path(__file__).with_name('data')/'fic_ddci3_orca7.json'
CH2 = ' C 0 0 0.1\n H 0 1.9 -0.9\n H 0 -1.8 -1.0'
NH2 = CH2.replace(' C ', ' N ')
LIH = ' Li 0 0 0\n H 0 0 3.1'
# atom, active electrons and orbitals, spin (2S), frozen orbitals, roots
CASES = {
    'ch2': (CH2, 2, 2, 0, 0, 1),
    'ch2-fc': (CH2, 2, 2, 0, 1, 1),
    'nh2-fc': (NH2, 3, 2, 1, 1, 1),
    'lih-roots': (LIH, 2, 2, 0, 0, 2),
    'ch2-triplet': (CH2, 4, 4, 2, 0, 1),
    'ch2-density': (CH2, 2, 2, 0, 0, 1),
    'ch2-natural': (CH2, 2, 2, 0, 0, 1),
    'ch2-mrci-natural': (CH2, 2, 2, 0, 0, 1),
}


def deck(name):
    atom, ne, na, spin, nf, roots = CASES[name]
    core = 'FrozenCore' if nf else 'NoFrozenCore'
    method = 'FIC-MRCI' if 'mrci' in name else 'FIC-DDCI3'
    density = ' Density Unrelaxed\n' if name.endswith(('density', 'natural')) else ''
    if name.endswith('natural'):
        density += ' NatOrbs true\n'
    return f"""! STO-3G VeryTightSCF NoRI NoCOSX {core} NoSym KeepDens Bohrs NoAutoStart
%maxcore 1400
%casscf
 nel {ne}
 norb {na}
 mult {spin+1}
 nroots {roots}
 MaxIter 100
end
%autoci
 CIType {method}
 NThresh 1e-6
 D3TPre 0
 D4TPre 0
 DavidsonOpt 0
 STol 1e-9
{density} MaxIter 100
end
* xyz 0 {spin+1}
{atom}
*
"""


def run_case(path, name):
    exe = shutil.which('orca')
    if not exe:
        raise ValueError('put ORCA 7.0.0 and orca_2mkl on PATH')
    path.mkdir()
    (path/'case.inp').write_text(deck(name))
    with (path/'case.out').open('w') as fp:
        job = subprocess.run([exe, 'case.inp'], cwd=path, stdout=fp, stderr=subprocess.STDOUT)
    (path/'returncode').write_text(str(job.returncode))
    output = (path/'case.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in output:
        if name in ('ch2-density', 'ch2-natural') and '1RDM for the chosen method' in output:
            return
        raise RuntimeError(f'ORCA did not finish normally in {path}')
    if job.returncode:
        raise RuntimeError(f'ORCA returned {job.returncode} in {path}')
    if name.endswith('natural'):
        natural, = path.glob('case.mult.1.root.0.*.nat')
        shutil.copy(natural, path/'natural.gbw')
    for base in (('case', 'natural') if name.endswith('natural') else ('case',)):
        subprocess.run([Path(exe).with_name('orca_2mkl'), base, '-molden'], cwd=path,
                       stdout=subprocess.DEVNULL, check=True)


def collect_case(path, name):
    from pyscf.tools import molden

    inp = (path/'case.inp').read_text()
    out = (path/'case.out').read_text()
    if inp != deck(name) or 'Program Version 7.0.0' not in out:
        raise ValueError(f'input or ORCA 7.0.0 version mismatch in {path}')
    atom, _, _, spin, nf, roots = CASES[name]
    ret = int((path/'returncode').read_text())
    normal = 'ORCA TERMINATED NORMALLY' in out
    code = re.search(r'Correlation treatment\s+\.\.\. (\S+)', out)[1]
    if code != ('FIC-MRCI' if 'mrci' in name else 'FIC-DDCI3'):
        raise ValueError(f'unexpected method {code}')
    result = dict(input=inp, version='7.0.0', method=code, returncode=ret, normal=normal)
    result['termination'] = next((s.strip() for s in out.splitlines() if
                                  'ORCA TERMINATED NORMALLY' in s or
                                  'ORCA finished by error termination' in s), '')
    convergence = re.findall(r'Calculation CONVERGED in (\d+) iterations', out)
    if len(convergence) != roots:
        raise ValueError(f'expected {roots} converged CI solutions in {path}')
    result['iterations'] = [int(n) for n in convergence]
    if not normal:
        failure = next((x for x in out.splitlines() if '1RDM for the chosen method' in x), '')
        if name not in ('ch2-density', 'ch2-natural') or not failure or (
                'ORCA finished by error termination in AUTOCI' not in out):
            raise RuntimeError(f'unexpected failure in {path}')
        result['failure'] = failure
        return result
    if ret != 0:
        raise RuntimeError(f'nonzero exit status in {path}')
    mol = gto.M(atom=atom, unit='Bohr', spin=spin, basis='sto-3g', verbose=0)
    properties = (path/'case.property.txt').read_text()
    prop = properties.split('$AutoCI_Energies')[1].split('$End')[0]
    n_corr = int(re.search(r'&numOfCorrEl \[.*?\]\s+(\d+)', prop)[1])
    if n_corr != mol.nelectron-2*nf:
        raise ValueError(f'wrong frozen-core treatment in {path}')

    def read_values(key):
        rows = prop.split('&'+key+' ')[1].splitlines()[3:3+roots]
        return np.array([float(row.split()[1]) for row in rows])

    ref, corr, energy = map(read_values, ('refEnergy', 'corrEnergy', 'totalEnergy'))
    if len(ref) != roots or abs(ref+corr-energy).max() > 1.e-10:
        raise ValueError(f'inconsistent AutoCI energy in {path}')
    if np.any(read_values('Mult') != spin+1):
        raise ValueError(f'wrong spin multiplicity in {path}')
    printed = float(re.search(r'FINAL SINGLE POINT ENERGY\s+([-\d.]+)', out)[1])
    if abs(printed-min(energy)) > 1.e-9:
        raise ValueError(f'final energy mismatch in {path}')
    w = [float(x) for x in re.findall(r'WRef\(C0\)\s+\.\.\.\s+([\d.]+)', out)]
    if len(w) != roots:
        raise ValueError(f'missing reference amplitude in {path}')
    result.update(e_ref=ref.tolist(), e_corr=corr.tolist(), e_tot=energy.tolist(), wref=w)
    s = mol.intor_symmetric('int1e_ovlp')
    for key in ('case', 'natural') if name.endswith('natural') else ('case',):
        src, _, c, occ, _, _ = molden.load(str(path/(key+'.molden.input')), verbose=0)
        np.testing.assert_allclose(src.atom_coords(), mol.atom_coords(), atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(c.T @ s @ c, np.eye(mol.nao), atol=1.e-8, rtol=0.)
        if key == 'natural':
            result['natural'] = c.tolist()
            # ORCA's Molden export rounds occupations to six decimals.
            rows = properties.split('$Natural_Orbitals')[-1].split('&OccUno ')[1]
            occupations = [float(line.split()[1]) for line in rows.splitlines()[3:3+mol.nao]]
            np.testing.assert_allclose(occupations, occ, atol=5.e-7, rtol=0.)
            result['occupations'] = occupations
        else:
            result['mo'] = c.tolist()
    return result


def reference(name, case):
    if case['input'] != deck(name) or not case['normal'] or case['returncode']:
        raise ValueError(f'expected a matching, normally terminated calculation for {name}')
    atom, ne, na, spin, _, roots = CASES[name]
    mol = gto.M(atom=atom, basis='sto-3g', unit='Bohr', spin=spin, verbose=0)
    mo = np.asarray(case['mo'])
    s = mol.intor_symmetric('int1e_ovlp')
    np.testing.assert_allclose(mo.T @ s @ mo, np.eye(mol.nao), atol=1.e-8, rtol=0.)
    mc = mcscf.CASCI(scf.ROHF(mol), na, ne)
    if not spin:
        mc.fix_spin_(ss=0.)
    mc.fcisolver.conv_tol = 1.e-13
    mc.fcisolver.nroots = roots
    mc.kernel(mo)
    if not np.all(mc.converged):
        raise RuntimeError(f'unconverged CASCI for {name}')
    for vector in ([mc.ci] if roots == 1 else mc.ci):
        s2 = fci.spin_op.spin_square0(vector, na, mc.nelecas)[0]
        if abs(s2-.5*spin*(.5*spin+1)) > 1.e-8:
            raise ValueError(f'wrong CASCI spin for {name}')
    return mc


def replay(name, case, backend='cpu'):
    mc = reference(name, case)
    _, _, _, _, nf, roots = CASES[name]
    results = []
    for i in range(roots):
        method = 'mrci' if 'mrci' in name else 'ddci3'
        r = fic_mrci(mc, method, root=i, nfrozen=nf, backend=backend, conv_tol=1.e-9)
        if not r.converged:
            raise RuntimeError(f'{name} root {i}, residual {r.residual}')
        row = dict(name=name, root=i, backend=backend, dimension=r.dimension,
                   classes=r.class_dimensions, energy=r.e_tot,
                   dref=r.e_ref-case['e_ref'][i], dcorr=r.e_corr-case['e_corr'][i],
                   dtot=r.e_tot-case['e_tot'][i], dwref=float(np.sqrt(r.c0)-case['wref'][i]),
                   residual=r.residual)
        if 'natural' in case:
            c = np.array(case['natural'])
            dm = (c*case['occupations']) @ c.T
            row['ddm'] = float(abs(r.make_rdm1(True)-dm).max())
        results.append(row)
    return results


def separation(backend='cpu', distances=(5., 10., 20., 60.)):
    """A single active H2 bond in the presence of an inactive He spectator."""
    h2 = 'H 0 0 -.7; H 0 0 .7'

    def hf(atom):
        mol = gto.M(atom=atom, unit='Bohr', basis='6-31g', verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
        if not mf.converged:
            raise RuntimeError(f'unconverged SCF for {atom}')
        return mf

    he = hf('He 0 0 0')
    molecule = fci.FCI(hf(h2)).kernel()[0]
    limit = molecule+he.e_tot
    fully_correlated = molecule+fci.FCI(he).kernel()[0]
    for r in distances:
        mc = mcscf.CASCI(hf(h2+f'; He {r} 0 0'), 1, 2).run()
        result = dict(distance_bohr=r, backend=backend, h2_fci_plus_he_hf=limit,
                      h2_fci_plus_he_fci=fully_correlated)
        for model in ('ddci3', 'mrci'):
            state = fic_mrci(mc, model, conv_tol=1.e-9, backend=backend)
            if not state.converged:
                raise RuntimeError(f'{model} did not converge at {r} bohr')
            result[model] = state.e_tot
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--run', type=Path)
    action.add_argument('--collect', type=Path)
    action.add_argument('--separation', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.run:
        args.run.mkdir()
        for name in CASES:
            run_case(args.run/name, name)
    elif args.collect:
        records = {name: collect_case(args.collect/name, name) for name in CASES}
        DATA.write_text(json.dumps(records, indent=1)+'\n')
    elif args.separation:
        for row in separation('gpu' if args.gpu else 'cpu'):
            print(json.dumps(row), flush=True)
    else:
        for name, row in json.loads(DATA.read_text()).items():
            if row['normal']:
                for result in replay(name, row, 'gpu' if args.gpu else 'cpu'):
                    print(json.dumps(result), flush=True)
            else:
                print(name, 'no density comparison:', row['failure'], flush=True)


if __name__ == '__main__':
    main()
