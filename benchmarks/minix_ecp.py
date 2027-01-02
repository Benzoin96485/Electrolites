"""Heavy HF-3c controls with native and explicitly selected def2 cores.

    python -m benchmarks.minix_ecp --run DIR --orca /path/to/orca --data FILE
    python -m benchmarks.minix_ecp --collect DIR --data FILE
    python -m benchmarks.minix_ecp [--gpu]
    python -m benchmarks.minix_ecp --diagnose
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from pyscf.data.elements import ELEMENTS

from benchmarks.composite_3c import SMALL, deck
from benchmarks.composite_3c_gradient import read
from electrolites._scalar_ecp import ecp_bra
from electrolites.composite_3c import basis_3c, composite

DATA = Path(__file__).with_name('data')/'minix_ecp_orca7.json'
# Coordinates in Angstrom. Cases span both sides of each large-core interval.
GEOMETRIES = {
    'cdh2': 'Cd 0 0 0; H 0 0 1.78; H 0 0 -1.73',
    'inh': 'In 0 0 0; H 0 0 1.87',
    'snh4': 'Sn 0 0 0; H 1 1 .95; H -1 -1 1; H -1 1 -1; H 1 -1 -1',
    'sbh3': 'Sb 0 0 0; H 1.4 0 .93; H -.7 1.2 .95; H -.7 -1.2 .95',
    'teh2': 'Te 0 0 0; H 1.2 .1 1.2; H -1.18 0 1.19',
    'hi': SMALL['hi'][0],
    'xef2': SMALL['xef2'][0],
    'hgh2': 'Hg 0 0 0; H 0 0 1.73; H 0 0 -1.69',
    'tlh': 'Tl 0 0 0; H 0 0 1.93',
    'pbh4': SMALL['pbh4'][0],
    'bih3': 'Bi 0 0 0; H 1.47 0 1.01; H -.74 1.28 1.04; H -.74 -1.28 1.04',
    'poh2': 'Po 0 0 0; H 1.1 0 1.1; H -1.2 0 1.2',
    'ath': 'At 0 0 0; H .3 .5 1.68',
    'rnhe': 'Rn 0 0 0; He .6 0 3.12',
    'pbh3': 'Pb 0 0 0; H 1.5 0 .98; H -.7 1.28 1.01; H -.7 -1.28 1.01',
    'tli': 'Tl 0 0 0; I 0 0 2.87',
}
CASES = {name: (atoms, 0, int(name == 'pbh3')) for name, atoms in GEOMETRIES.items()}


def inputs():
    for name, case in CASES.items():
        text = deck('HF-3c', *case).replace(' VeryTightSCF', ' EnGrad PrintBasis VeryTightSCF')
        yield name, 'orca7', case, text
        if name not in ('cdh2', 'hgh2', 'rnhe'):
            yield name, 'def2', case, text.replace('* xyz', '%basis ECP "def2-ECP" end\n* xyz')


def check_channels(sym, potentials, channels, tol):
    if channels.keys() != dict(potentials).keys():
        raise ValueError(f'{sym} channel mismatch')
    for am, powers in potentials:
        coeff = sorted((p, e, c) for p, row in enumerate(powers) for e, c in row if c)
        np.testing.assert_allclose(coeff, sorted(channels[am]), atol=tol, rtol=0.,
                                   err_msg=f'{sym} channel {am}')


def check_bonn(text):
    """Check the default Rb–Xe operators against the authors' MINIX file."""
    ecp = text.split('$ecp')[1]
    blocks = dict(re.findall(r'\n([a-z]+)\s+minix\s+\*\s+(.*?)\s+\*', ecp, re.S))
    refs = basis_3c(ELEMENTS[37:55], 'HF-3c')[1]
    cores = {}
    for sym, source in refs.items():
        count, potentials = gto.basis.load_ecp(source, sym)
        lines = blocks[sym.lower()].splitlines()
        cores[sym] = int(lines[0].split()[2])
        if cores[sym] != count:
            raise ValueError(f'{sym} core count mismatch')
        local = int(lines[0].split()[-1])
        channels = {}
        for line in lines[1:]:
            if '-ul' in line:
                am = 'spdf'.index(line.strip()[0])
                rows = channels[-1 if am == local else am] = []
            else:
                c, p, e = line.split()
                if float(c):
                    rows.append((int(p), float(e), float(c)))
        check_channels(sym, potentials, channels, 1.e-11)
    return cores


def check_orbitals(text, basis):
    """Compare contractions up to normalization, phase and shell order."""
    blocks = dict(re.findall(r'NewGTO\s+(\w+)\s+(.*?)\s+end;', text, re.S))

    def canonical(shells):
        rows = []
        for am, *primitives in shells:
            exps, coeffs = np.asarray(sorted(primitives)).T
            coeffs /= coeffs[np.argmax(abs(coeffs))]
            rows.append([am, len(primitives), *exps, *coeffs])
        return sorted(rows)

    for sym, ref in basis.items():
        lines = iter(blocks[sym].splitlines())
        shells = []
        for line in lines:
            letter, n = line.split()
            terms = [next(lines).split() for _ in range(int(n))]
            shells.append(['SPDFGH'.index(letter), *[[float(e), float(c)] for _, e, c in terms]])
        tol = 1.3e-8 if 58 <= gto.charge(sym) <= 71 else 3.e-10
        for expected, printed in zip(canonical(ref), canonical(shells), strict=True):
            np.testing.assert_allclose(printed, expected, atol=tol, rtol=0., err_msg=f'{sym} basis')


def check_ecps(text, symbols, mode):
    """Compare ECP channels directly without archiving any program library data."""
    basis, refs = basis_3c(symbols, 'HF-3c', minix_ecp=mode)
    check_orbitals(text, {s: basis[s] for s in refs})
    blocks = dict(re.findall(r'NewECP\s+(\w+)\s+N_core\s+(.*?)\s+End\b', text, re.S))
    if refs.keys() != blocks.keys():
        raise ValueError(f'expected ECPs for {list(refs)}, got {list(blocks)}')
    cores = {}
    for sym, ecp in refs.items():
        count, potentials = gto.basis.load_ecp(ecp, sym) if isinstance(ecp, str) else ecp
        lines = iter(blocks[sym].splitlines())
        cores[sym] = int(next(lines))
        if cores[sym] != count:
            raise ValueError(f'{sym} core count mismatch')
        local = next(lines).split()[1]
        channels = {}
        for line in lines:
            letter, n = line.split()
            am = -1 if letter == local else 'spdfgh'.index(letter)
            terms = [next(lines).split() for _ in range(int(n))]
            channels[am] = [(int(p), float(e), float(c)) for _, e, c, p in terms if float(c)]
        # ORCA prints rounded def-ECP parameters on Y-Cd and Hf-Hg.
        z = gto.charge(sym)
        tol = 5.01e-8 if 39 <= z <= 48 or 72 <= z <= 80 else 1.e-9
        check_channels(sym, potentials, channels, tol)
    return cores


def collect(root, data, orca=None):
    rows = {}
    for name, mode, case, inp in inputs():
        key = f'{mode}_{name}'
        folder = root/key
        if orca is not None:
            folder.mkdir(parents=True)
            (folder/'calc.inp').write_text(inp)
            with (folder/'calc.out').open('w') as stream:
                subprocess.run([orca.resolve(), 'calc.inp'], cwd=folder, stdout=stream,
                               stderr=subprocess.STDOUT, check=True)
        if (folder/'calc.inp').read_text() != inp:
            raise ValueError(f'input mismatch in {folder}')
        row = read(folder, 'HF-3c', case)
        row.pop('polarization')
        elements = [sym for sym, _ in gto.format_atom(case[0])]
        row['core'] = check_ecps((folder/'calc.out').read_text(), elements, mode)
        rows[key] = row
        print(key, row['core'], row['total'], flush=True)
    out = {'program': 'ORCA 7.0.0', 'units': 'Eh, Eh/bohr', 'rows': rows}
    data.write_text(json.dumps(out, indent=1, allow_nan=False)+'\n')


def solve(name, mode, gpu=False):
    atoms, charge, spin = CASES[name]
    mol = gto.M(atom=atoms, spin=spin, charge=charge, verbose=0, parse_arg=False,
                basis={'default': [[0, [1., 1.]]]})
    mf = composite(mol, 'HF-3c', gpu=gpu, minix_ecp=mode)
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.kernel()
    if not mf.converged:
        raise RuntimeError(f'SCF did not converge for {mode} {name}')
    return mf


def diagnose(data):
    """Vary the large-core operator independently of the orbital shells."""
    refs = json.loads(data.read_text())['rows']
    print('SCF energy differences from ORCA (Eh)')
    for name in ('hi', 'xef2', 'pbh4', 'poh2'):
        atoms = GEOMETRIES[name]
        syms = [sym for sym, _ in gto.format_atom(atoms)]
        basis, ecp = basis_3c(syms, 'HF-3c', minix_ecp='orca7')
        symbol = syms[0]
        target = refs['orca7_' + name]['scf']

        def error(potential):
            mol = gto.M(atom=atoms, basis=basis, ecp={symbol: potential},
                        verbose=0, parse_arg=False)
            mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
            if not mf.converged:
                raise RuntimeError(f'SCF did not converge for {name}')
            return mf.e_tot - target

        raw = gto.basis.load_ecp('stuttgartrlc', symbol)
        chosen = ecp[symbol]
        print(f'{name:5s}  RLC {error(raw):13.6e}    orca7 {error(chosen):13.6e}')
        if symbol == 'Po':
            # Cancel the extra d-channel term by putting Vg back.
            d = dict(chosen[1])[2]
            for row, terms in zip(d, dict(raw[1])[4], strict=True):
                row.extend(terms)
            print(f'       without -Vg on d {error(chosen):13.6e}')

    print('XeF2, first F along z (Eh/bohr)')
    mf = solve('xef2', 'orca7')
    mol = mf.mol
    start, stop = mol.aoslice_by_atom()[1, 2:]
    xyz = mol.atom_coords()
    h = .002
    step = np.zeros_like(xyz)
    step[1, 2] = h
    points = [mol.set_geom_(xyz+t*step, unit='Bohr', inplace=False).intor('ECPscalar')
              for t in (2, 1, -1, -2)]
    fd = np.einsum('t,tij->ij', [-1., 8., -8., 1.], points)/(12*h)
    for label, bra in [('PySCF', mol.intor('ECPscalar_ipnuc', comp=3)),
                       ('contracted', ecp_bra(mol)())]:
        sel = np.zeros_like(fd)
        sel[start:stop] = -bra[2, start:stop]
        diff = sel + sel.T - fd
        print(f'{label:10s}  max matrix {np.max(abs(diff)):13.6e}    '
              f'density contraction {np.sum(mf.make_rdm1()*diff):13.6e}')


def compare(data=DATA, gpu=False):
    rows = json.loads(data.read_text())['rows']
    print('case                    dE_scf       dD3       dgCP       dSRB      dE_3c     |dgrad|')
    for name, mode, _, _ in inputs():
        key = f'{mode}_{name}'
        row = rows[key]
        mf = solve(name, mode, gpu)
        if mf.mol.nao != row['nao']:
            raise ValueError(f'basis dimension mismatch in {key}')
        parts = mf.components_3c()
        grad = mf.nuc_grad_method().kernel()
        if hasattr(grad, 'get'):
            grad = grad.get()
        errors = [parts[k] - row[k] for k in ('scf', 'd3', 'gcp', 'srb', 'total')]
        errors.append(np.max(abs(grad - np.array(row['gradient']))))
        if not np.isfinite(errors).all():
            raise ValueError(f'non-finite difference for {key}')
        print(f'{key:20s}', *(f'{x:10.3e}' for x in errors), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    action.add_argument('--run', type=Path)
    action.add_argument('--collect', type=Path)
    action.add_argument('--check-export', type=Path)
    action.add_argument('--check-bonn', type=Path)
    action.add_argument('--diagnose', action='store_true')
    cli.add_argument('--orca', type=Path)
    cli.add_argument('--data', type=Path, default=DATA)
    cli.add_argument('--gpu', action='store_true')
    opts = cli.parse_args()
    if opts.run:
        if opts.orca is None:
            cli.error('--run requires --orca')
        collect(opts.run, opts.data, opts.orca)
    elif opts.collect:
        collect(opts.collect, opts.data)
    elif opts.diagnose:
        diagnose(opts.data)
    elif opts.check_bonn:
        print(check_bonn(opts.check_bonn.read_text()))
    elif opts.check_export:
        print(check_ecps(opts.check_export.read_text(), ELEMENTS[37:87], 'orca7'))
    else:
        compare(opts.data, opts.gpu)
