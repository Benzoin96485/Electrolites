"""ORCA 7.0.0 BLOCK and conventional CASCI controls for the DMRG adapter.

    python -m benchmarks.dmrg_orca run /scratch/dmrg --orca /path/to/orca
    python -m benchmarks.dmrg_orca collect /scratch/dmrg

Use a new directory for each run. The inputs specify both StartM and MaxM.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.lib.parameters import BOHR

from electrolites.dmrg import DMRGCI


CASES = [(4, 0, 1), (4, 0, 2), (4, 2, 1), (5, 1, 1)]


def geometry(n, scale=1.):
    return '\n'.join(f'H {(.1*(-1)**i/scale):.15f} {(.2*(i % 2)/scale):.15f} '
                     f'{(i*(1+.01*i)/scale):.15f}'
                     for i in range(n))


def input_text(n, spin, roots, dmrg, mode):
    bohr = mode != 'angstrom'
    basis = '' if mode != 'shared' else """%basis
 NewGTO H
  S 3
  1 3.42525091 0.15432897
  2 0.62391373 0.53532814
  3 0.16885540 0.44463454
 end
end
"""
    step = ' CIStep DMRGCI\n DMRG\n   StartM 64\n   MaxM 64\n end\n' if dmrg else ''
    return f"""! {'ROHF' if spin else 'RHF'} STO-3G NoSym TightSCF NoRI{' Bohrs' if bohr else ''}
{basis}%maxcore 1000
%casscf
 NEl {n}
 NOrb {n}
 NRoots {roots}
 Mult {spin+1}
 MaxIter 1
{step}end
* xyz 0 {spin+1}
{geometry(n, BOHR if bohr else 1.)}
*
"""


def external(path, case, dmrg, command, mode):
    base = path/('h%d_s%d_r%d' % case + ('_block' if dmrg else '_fci'))
    inp = input_text(*case, dmrg, mode)
    if command is not None:
        base.mkdir()
        (base/'test.inp').write_text(inp)
        with (base/'test.out').open('x') as out:
            subprocess.run([str(command), 'test.inp'], cwd=base, stdout=out,
                           stderr=subprocess.STDOUT, check=True)
    if (base/'test.inp').read_text() != inp:
        raise ValueError(f'input differs in {base}')
    text = (base/'test.out').read_text()
    if 'ORCA TERMINATED NORMALLY' not in text:
        raise RuntimeError(f'incomplete ORCA job in {base}')
    if dmrg and not re.search(r'M\s*=\s*64\b.*Sweep Energy', text):
        raise RuntimeError(f'check the actual DMRG sweep schedule in {base}')
    pattern = r'ROOT\s+\d+:' if dmrg else r'STATE\s+\d+\s+MULT\s+\d+:'
    table = text.split('CAS-SCF STATES FOR BLOCK')[-1]
    values = re.findall(pattern + r'\s+E=\s+(-?\d+\.\d+)', table)
    if len(values) != case[-1]:
        raise ValueError(f'missing ORCA state energies in {base}')
    return list(map(float, values))


def host(n, spin, roots):
    mol = gto.M(atom=geometry(n), spin=spin, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise RuntimeError('RHF/ROHF did not converge')
    ref = mcscf.CASCI(mf, n, n)
    if spin == 0:
        ref.fcisolver = fci.direct_spin0.FCISolver(mol)
    ref.fcisolver.nroots = roots
    ref.kernel()
    mc = mcscf.CASCI(mf, n, n)
    mc.fcisolver = DMRGCI(mol, spin=spin, nroots=roots, bond_dim=64, davidson_tol=1e-20)
    mc.kernel()
    if not ref.converged or not mc.converged:
        raise RuntimeError('incomplete CASCI')
    return np.atleast_1d(ref.e_tot).tolist(), np.atleast_1d(mc.e_tot).tolist()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['run', 'collect'])
    p.add_argument('directory', type=Path)
    p.add_argument('--orca', type=Path)
    p.add_argument('--mode', choices=['angstrom', 'bohr', 'shared'], default='shared')
    args = p.parse_args()
    command = None
    if args.action == 'run':
        if args.orca is None:
            p.error('specify --orca for a new calculation')
        command = args.orca.resolve(strict=True)
        args.directory.mkdir(parents=True)
    for case in CASES:
        fci_ref, dmrg = host(*case)
        print(json.dumps(dict(case=case, pyscf=fci_ref, block2=dmrg,
                              orca_fci=external(args.directory, case, False, command, args.mode),
                              orca_block=external(args.directory, case, True, command, args.mode))),
              flush=True)
