"""ORCA 7 AUTOCI UHF CCSDTQ and CCSDT checks in common orbital bases."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import os
import re
import subprocess
import tempfile

import numpy as np
from pyscf import gto, scf

DATA = Path(__file__).with_name('data') / 'ccsdtq_orca7.json'
H4 = 'H 0 0 0; H 0 .2 1.6; H .4 2.7 2.1; H 1.7 3.0 3.2'
H6 = H4 + '; H 4 1.7 3.0; H 4.4 .6 1.7'
H8 = H6 + '; H 6.5 3 1; H 6.7 4.1 2.1'
WATER = 'O 0 0 0; H .03 1.42 -1.12; H .08 -1.45 -1.11'
NH2 = 'N 0 0 0; H .03 1.5 -1.22; H .08 -1.52 -1.21'
CH2 = 'C 0 0 0; H 0 1.87 .80; H 0 -1.87 .80'
# Geometry in Bohr, charge, 2 M_S, number of doubly frozen orbitals, basis
CASES = {
    'h4': (H4, 0, 0, 0, 'sto-3g'),
    'h6': (H6, 0, 0, 0, 'sto-3g'),
    'h6_plus': (H6, 1, 1, 0, 'sto-3g'),
    'nh2': (NH2, 0, 1, 1, 'sto-3g'),
    'ch2': (CH2, 0, 2, 1, 'sto-3g'),
    'water': (WATER, 0, 0, 1, 'sto-3g'),
    'nh2_all': (NH2, 0, 1, 0, 'sto-3g'),
    'h8': (H8, 0, 0, 0, 'sto-3g'),
    'h6_631g': (H6, 0, 0, 0, '6-31g'),
    'nh2_631g': (NH2, 0, 1, 1, '6-31g'),
    'water_631g': (WATER, 0, 0, 1, '6-31g'),
}
METHODS = ('CCSDTQ', 'CCSDT')


def molecule(name):
    atom, q, spin, _, basis = CASES[name]
    return gto.M(atom=atom, charge=q, spin=spin, basis=basis, unit='Bohr', verbose=0)


def tolerance(name, method):
    # See the redundant same-spin residuals in docs/M5_CCSDTQ.md.
    return 1e-8 if (name, method) == ('nh2_631g', 'CCSDTQ') else 1e-10


def orca_input(name, method='CCSDTQ', ref='UHF', *, strict=False, max_diis=5):
    mol = molecule(name)
    frozen = 'FrozenCore' if CASES[name][3] else 'NoFrozenCore'
    tol = '1e-10' if strict or tolerance(name, method) == 1e-10 else '1e-8'
    diis = '' if max_diis == 5 else f' MaxDIIS {max_diis}'
    lines = [
        f'! {ref} AUTOCI-{method} Bohrs VeryTightSCF NoSOSCF NoTRAH NoRI NoCOSX NoSym NoAutoStart {frozen}',
        '%maxcore 1800',
        '%scf Thresh 1e-14 TCut 1e-15 TolE 1e-12 TolRMSP 1e-11 TolMaxP 1e-10',
        '     TolErr 1e-10 TolG 1e-10 TolX 1e-10 ConvCheckMode 0 MaxIter 250 end',
        f'%autoci STol {tol} ETol 1e-12 MaxIter 120{diis} end',
        '%basis',
    ]
    # Use identical exponents and contraction coefficients in both codes.
    for symbol, shells in sorted(mol._basis.items()):
        lines.append(f'NewGTO {symbol}')
        for angular, *primitives in shells:
            data = np.array(primitives)
            for i in range(1, data.shape[1]):
                rows = data[data[:, i] != 0]
                lines.append(f' {"SPDFG"[angular]} {len(rows)}')
                lines.extend(f'  {j+1} {r[0]:.15g} {r[i]:.15g}' for j, r in enumerate(rows))
        lines.append('end')
    lines += ['end', f'* xyz {mol.charge} {mol.spin+1}', *CASES[name][0].split('; '), '*', '']
    return '\n'.join(lines)


def _run(root, case, method, orca, scratch, ref='UHF'):
    inp = orca_input(case, method, ref)
    path = root / f'{case}_{method}_{ref}'
    path.mkdir(exist_ok=True, parents=True)
    main, output = path / 'calc.inp', path / 'calc.out'
    if main.exists() and main.read_text() != inp:
        raise ValueError(f'input changed in {path}, choose another directory')
    main.write_text(inp)
    if output.exists() and 'ORCA TERMINATED NORMALLY' in output.read_text():
        return
    # The AUTOCI contractions produce many tiny short-lived files.
    with tempfile.TemporaryDirectory(dir=scratch, prefix='ccsdtq-') as d:
        (Path(d) / 'calc.inp').write_text(inp)
        with output.open('w') as log:
            rc = subprocess.run(
                [str(orca.resolve()), 'calc.inp'],
                cwd=d,
                env=dict(os.environ, TMPDIR=d),
                stdout=log,
                stderr=subprocess.STDOUT,
            ).returncode
    print(
        path.name,
        'exit',
        rc,
        'normal',
        'ORCA TERMINATED NORMALLY' in output.read_text(),
        flush=True,
    )


def reference(name, unrestricted=False):
    mol = molecule(name)
    cls = scf.UHF if mol.spin or unrestricted else scf.RHF
    mf = cls(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=250)
    if not mf.converged:
        raise RuntimeError(f'HF did not converge for {name}')
    return mf


def _read(text, name, method):
    """ORCA can return shell status zero after an AUTOCI error."""
    required = [
        'Program Version 7.0.0',
        'ORCA TERMINATED NORMALLY',
        'SCF CONVERGED AFTER',
        '0 (Full Canonical)',
        f'UHF {method} Energy',
        f'UHF {method} Iterations',
        'Calculation CONVERGED in',
    ]
    if not all(x in text for x in required) or 'not fully converged' in text:
        raise ValueError(f'incomplete ORCA 7.0.0 AUTOCI {method} calculation for {name}')
    mol = molecule(name)
    nf = CASES[name][3]
    for label, o in zip(('alpha', 'beta'), mol.nelec):
        for part, i, j in [('Internal', nf, o - 1), ('Virtual', o, mol.nao - 1)]:
            line = rf'{part}\s+orbitals {label}:\s+{i}\s+\.\.\.\s+{j}\b'
            if not re.search(line, text):
                raise ValueError(f'{name} changed {label} {part.lower()} space')
    iterations = int(re.search(r'Calculation CONVERGED in (\d+) iterations', text)[1])
    pattern = rf'^\s*{iterations}\s+[-\d.]+\s+([-\d.e+]+)\s+([-\d.e+]+)\s+[\d.]+\s*$'
    matches = re.findall(pattern, text, re.M | re.I)
    if not matches:
        raise ValueError(f'missing final ORCA {method} iteration for {name}')
    delta, residual = map(float, matches[-1])
    threshold = float(
        re.search(r'Convergence tolerance \(max. residuum\)\s+\.\.\.\s+([-\d.e+]+)', text, re.I)[1]
    )
    if threshold != tolerance(name, method) or not 0 <= residual <= 1.001 * threshold:
        raise ValueError(f'large final ORCA {method} amplitude residual for {name}')
    gradient = float(re.search(r'Last Orbital Gradient\s+\.\.\.\s+([-\d.e+]+)', text, re.I)[1])
    diis = int(re.search(r'Maximum depth of DIIS extrapolation\s+\.\.\.\s+(\d+)', text)[1])
    if diis != 5:
        raise ValueError(f'unexpected ORCA {method} DIIS depth for {name}')
    hf = float(re.search(r'^Total Energy\s+:\s+([-\d.]+) Eh', text, re.M)[1])
    correlation = float(re.search(r'^E\(CORR\)\s+\.\.\.\s+([-\d.]+)', text, re.M)[1])
    total = float(re.search(r'^FINAL SINGLE POINT ENERGY\s+([-\d.]+)', text, re.M)[1])
    if abs(total - hf - correlation) > 5.1e-10:
        raise ValueError(f'inconsistent final ORCA {method} energy for {name}')
    return dict(
        hf=hf,
        total=total,
        orbital_gradient=gradient,
        max_diis=diis,
        threshold=threshold,
        iterations=iterations,
        delta_energy=delta,
        max_residual=residual,
    )


def extract(root):
    cases = {}
    for name, params in CASES.items():
        xyz, charge, spin, nf, basis = params
        entry = dict(geometry_bohr=xyz, charge=charge, spin=spin, frozen=nf, basis=basis)
        for method in METHODS:
            path = root / f'{name}_{method}_UHF'
            if (path / 'calc.inp').read_text() != orca_input(name, method):
                raise ValueError(f'input changed in {path}')
            entry[method] = _read((path / 'calc.out').read_text(), name, method)
        if abs(entry['CCSDT']['hf'] - entry['CCSDTQ']['hf']) > 1e-10:
            raise ValueError(f'inconsistent HF energies for {name}')
        cases[name] = entry
    return dict(program='ORCA 7.0.0 UHF AUTOCI', unit='Eh', cases=cases)


def compare(data, cases, device='auto', unrestricted=False, increments=False):
    from electrolites.ccsdtq import CCSDTQ

    print(
        'case                  ref   cycles          E(CCSDTQ)          dHF      dCCSDTQ        dCorr     Q minus T'
        + ('      dCCSDT      d(Q-T)' if increments else '')
    )
    for name in cases:
        entry = data['cases'][name]
        mf = reference(name, unrestricted)
        calc = CCSDTQ(mf, frozen=CASES[name][3], device=device)
        calc.conv_tol, calc.conv_tol_residual = 1e-12, 1e-10
        calc.run()
        if not calc.converged:
            raise RuntimeError(f'CCSDTQ did not converge for {name}')
        q = entry['CCSDTQ']
        dhf, dtot = mf.e_tot - q['hf'], calc.e_tot - q['total']
        dcorr = dtot - dhf
        delta = q['total'] - entry['CCSDT']['total']
        extra = ''
        if increments:
            from electrolites.cc_triples import IterativeCC

            triples = IterativeCC(mf, 'ccsdt', frozen=CASES[name][3])
            triples.conv_tol, triples.conv_tol_normt = 1e-12, 1e-9
            triples.max_cycle, triples.cd_tol = 200, 1e-14
            triples.run()
            if not triples.converged:
                raise RuntimeError(f'CCSDT did not converge for {name}')
            dt = triples.e_tot - entry['CCSDT']['total']
            extra = f' {dt:+12.3e} {dtot-dt:+12.3e}'
        label = 'RHF' if calc.restricted else 'UHF'
        print(
            f'{name:20s} {label:4s} {calc.cycles:7d} {calc.e_tot:20.12f} {dhf:+12.3e} '
            f'{dtot:+12.3e} {dcorr:+12.3e} {delta:+12.3e}{extra}',
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--generate', type=Path)
    action.add_argument('--extract', type=Path)
    action.add_argument('--probe-rhf', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--scratch', type=Path, help='temporary ORCA directory on the compute node')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--uhf', action='store_true', help='also use UHF for closed shells')
    p.add_argument('--increments', action='store_true', help='recompute CCSDT on CPU as well')
    p.add_argument('--cases', nargs='+', choices=CASES)
    a = p.parse_args()
    if (a.generate or a.probe_rhf) and (not a.orca or not a.orca.is_file()):
        p.error('provide an ORCA executable via --orca')
    if a.jobs < 1:
        p.error('jobs must be positive')
    if a.probe_rhf:
        _run(a.probe_rhf, 'h6', 'CCSDTQ', a.orca, a.scratch, 'RHF')
        return
    if a.generate:
        with ThreadPoolExecutor(a.jobs) as pool:
            jobs = [
                pool.submit(_run, a.generate, k, m, a.orca, a.scratch)
                for k in a.cases or CASES
                for m in METHODS
            ]
            for job in jobs:
                job.result()
        if a.cases:
            return
    root = a.generate or a.extract
    if root:
        output = root / DATA.name
        output.write_text(json.dumps(extract(root), indent=2) + '\n')
        print(output)
    else:
        compare(
            json.loads(a.data.read_text()),
            a.cases or CASES,
            'cuda' if a.gpu else 'cpu',
            a.uhf,
            a.increments,
        )


if __name__ == '__main__':
    main()
