"""Reproduce spin-adapted DMRG-NEVPT2 at fixed 6-31G RHF or ROHF orbitals.

python -m benchmarks.dmrg_nevpt2 --run "$SCRATCH/dmrg-pt" --orca /path/to/orca
python -m benchmarks.dmrg_nevpt2 --collect "$SCRATCH/dmrg-pt"
python -m benchmarks.dmrg_nevpt2 h4 h5 h6
python -m benchmarks.dmrg_nevpt2 --full-ci
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

from pyscf import fci, gto, mcscf, scf
from pyscf.data.nist import BOHR

from benchmarks.dmrg_orca import geometry
from electrolites.caspt2_gpu import ORCA_NAMES
from electrolites.dmrg import DMRGCI
from electrolites.dmrg_nevpt2 import DMRGNEVPT2
from electrolites.fic_nevpt2_gpu import FICNEVPT2

DATA = Path(__file__).with_name('data')/'dmrg_nevpt2_orca7.json'
SYSTEMS = {'h4': 4, 'h5': 5, 'h6': 6}
SOLVERS = {'csf': None, 'block': '1e-9', 'tight': '1e-12'}
METHODS = ('FIC', 'SC')


def deck(name, solver=None, method=None):
    return chain_deck(SYSTEMS[name], solver, method)


def chain_deck(k, solver=None, method=None):
    mult = k % 2 + 1
    head = f"! {'ROHF' if k % 2 else 'RHF'} 6-31G NoSym VeryTightSCF NoRI NoFrozenCore Bohrs"
    geom = f'* xyz 0 {mult}\n{geometry(k, BOHR)}\n*\n'
    if solver is None:
        return f'{head} NoAutoStart\n%scf TolE 1e-13 TolG 1e-10 MaxIter 200 end\n{geom}'
    tol = SOLVERS[solver]
    ci = ' CIStep CSFCI' if tol is None else f""" CIStep DMRGCI
 DMRG
   StartM 64
   MaxM 64
   SweepTol {tol}
   nevpt2_MaxM 64
 end"""
    return f"""{head} NoIter MORead
%moinp "hf.gbw"
%maxcore 1100
%casscf
 NEl {4-k%2}
 NOrb 4
 NRoots 1
 Mult {mult}
 MaxIter 1
 ActOrbs Unchanged
{ci}
 PTMethod {method}_NEVPT2
end
{geom}"""


def _native(path, key, text, orca, seed=None):
    src, out = path/(key+'.inp'), path/(key+'.out')
    if orca is not None:
        path.mkdir(exist_ok=False, parents=True)
        if seed is not None:
            shutil.copyfile(seed, path/'hf.gbw')
        src.write_text(text)
        with out.open('w') as log:
            subprocess.run([orca, src.name], cwd=path, stdout=log, stderr=subprocess.STDOUT,
                           check=True)
    log = out.read_text()
    if (src.read_text() != text or 'ORCA TERMINATED NORMALLY' not in log
            or 'Program Version 7.0.0' not in log or 'SCF NOT CONVERGED' in log):
        raise ValueError(f'incomplete or unexpected calculation {out}')
    if seed is not None and ('Guess MOs are being read from file: hf.gbw' not in log
                             or (path/'hf.gbw').read_bytes() != seed.read_bytes()):
        raise ValueError(f'inconsistent HF input in {out}')
    return log


def _read(log, solver):
    if SOLVERS[solver] is not None:
        if 'Reading from BLOCK' not in log or not re.search(r'Nevpt2 MaxM\s*\.\.\.\s*64', log):
            raise ValueError('expected densities from BLOCK')
        value = re.search(r'Sweep Tolerance\s*\.\.\.\s*(\S+)', log)
        if value is None or float(value[1]) != float(SOLVERS[solver]):
            raise ValueError('different sweep tolerance')
    raw = re.findall(r'Class (V\w+)\s*:\s*dE = (\S+)', log)
    if len(raw) != len(ORCA_NAMES) or set(dict(raw)) != set(ORCA_NAMES.values()):
        raise ValueError('expected all eight classes once')
    parts = {key: float(dict(raw)[label]) for key, label in ORCA_NAMES.items()}
    ref = float(re.search(r'Reference\s+Energy\s*:\s*E0 = (\S+)', log)[1])
    total = float(re.search(r'Total Energy \(E0\+dE\)\s*:\s*E\s*= (\S+)', log)[1])
    delta = float(re.search(r'Total Energy Correction\s*:\s*dE = (\S+)', log)[1])
    final = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', log)[-1])
    if not (abs(total-final) < 2.e-11 and abs(ref+delta-total) < 2.e-11
            and abs(sum(parts.values())-delta) < 1.e-11):
        raise ValueError('class sum, correction or final energy disagrees')
    return dict(reference=ref, total=total, classes=parts)


def collect(root, name, orca=None):
    path = root/name
    text = deck(name)
    log = _native(path/'ref', 'hf', text, orca)
    if 'SCF CONVERGED AFTER' not in log:
        raise ValueError('missing converged HF reference')
    ehf = float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)', log)[-1])
    seed = path/'ref'/'hf.gbw'
    rows = {}
    for solver in SOLVERS:
        rows[solver] = {}
        for method in METHODS:
            text_pt = deck(name, solver, method)
            log = _native(path/solver/method, 'calc', text_pt, orca, seed)
            rows[solver][method] = dict(input=text_pt, **_read(log, solver))
    return dict(input=text, scf=ehf, rows=rows)


def reference(k, *, full_ci=False, nroots=1):
    mol = gto.M(atom=geometry(k, BOHR), unit='bohr', spin=k % 2, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    mc = mcscf.CASCI(mf, 4, 4-k%2)
    mc.canonicalization = False
    if full_ci:
        if not mol.spin:
            mc.fcisolver = fci.direct_spin0.FCISolver(mol)
        mc.fcisolver.conv_tol = 1.e-14
    else:
        mc.fcisolver = DMRGCI(mol, bond_dim=64, davidson_tol=1.e-18)
    mc.fcisolver.nroots = nroots
    mc.kernel()
    if not mc.converged:
        raise RuntimeError('CASCI did not converge')
    return mc


def run(name, backend='cpu', full_ci=False):
    mc = reference(SYSTEMS[name], full_ci=full_ci)
    pt = (FICNEVPT2 if full_ci else DMRGNEVPT2)(mc, backend=backend)
    pt.canonical_active = False
    pt.kernel()
    if not pt.converged:
        raise RuntimeError('invalid NEVPT2 result')
    return pt


def report(pt, row):
    out = dict(energy=pt.e_ref, scf_delta=float(pt.mc._scf.e_tot-row['scf']))
    if hasattr(pt, 'action_check'):
        out['fit'] = vars(pt.action_check)
    for method, suffix in zip(METHODS, ('', '_sc')):
        parts = getattr(pt, 'e_class'+suffix)
        total = getattr(pt, 'e_tot'+suffix)
        diffs = {}
        for solver, values in row['rows'].items():
            ref = values[method]
            diffs[solver] = dict(reference=pt.e_ref-ref['reference'], total=total-ref['total'],
                                 classes={k: parts[k]-v for k, v in ref['classes'].items()})
        out[method] = dict(total=total, classes=parts, delta=diffs)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--run', type=Path)
    g.add_argument('--collect', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--full-ci', action='store_true')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('cases', nargs='*')
    args = p.parse_args()
    cases = args.cases or list(SYSTEMS)
    if set(cases)-SYSTEMS.keys():
        p.error('unknown case')
    if args.run or args.collect:
        if args.run and not args.orca:
            p.error('--run needs --orca /path/to/orca')
        if args.collect and set(cases) != set(SYSTEMS):
            p.error('collect the full set to replace the archive')
        orca = args.orca.resolve() if args.run else None
        data = {name: collect(args.run or args.collect, name, orca) for name in cases}
        if args.collect:
            DATA.write_text(json.dumps(dict(version='ORCA 7.0.0', cases=data), indent=1)+'\n')
        return
    data = json.loads(DATA.read_text())['cases']
    for name in cases:
        pt = run(name, 'gpu' if args.gpu else 'cpu', args.full_ci)
        print(name, json.dumps(report(pt, data[name])), flush=True)


if __name__ == '__main__':
    main()
