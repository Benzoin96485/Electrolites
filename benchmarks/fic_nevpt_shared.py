"""Shared external axes compared to dense determinants and fixed ORCA orbitals.

Use --run EMPTY_SCRATCH to generate the nine ORCA 7 cases with orca and
orca_2mkl on PATH. Use --collect SCRATCH to validate and store orbitals.
Run without arguments to compare all records, or --case archive to replay
the previously stored two-root CH2 calculation.
"""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.tools import molden

from benchmarks.fic_nevpt import DATA as HISTORICAL
from benchmarks.fic_nevpt_ri import coefficients
from electrolites.fic_nevpt import fic_nevpt

DATA = Path(__file__).with_name('data') / 'fic_nevpt_shared_orca7.json'

CH2 = 'C 0 0 0.1; H 0 1.9 -0.9; H 0 -1.8 -1.0'
CH2_ALT = 'C .03 0 .11; H .1 1.72 -.86; H .07 -1.95 -.92'
BEH2 = 'Be 0 0 0; H 0 0 2.48; H 2.51 .16 -.92'
H4 = 'H 0 0 0; H 1.9 0 0; H 0 2.19 0; H 2.04 2.04 .42'
WATER = 'O 0 0 .04; H 0 1.46 1.05; H 0 -1.35 1.14'
CASES = {
    'ch2': (CH2, 4, 4, 0), 'ch2-fc': (CH2, 4, 4, 1),
    'ch2-alt': (CH2_ALT, 4, 4, 0), 'ch2-small': (CH2_ALT, 2, 2, 0),
    'ch2-small-fc': (CH2_ALT, 2, 2, 1),
    'beh2': (BEH2, 2, 2, 0), 'beh2-fc': (BEH2, 2, 2, 1),
    'h4': (H4, 2, 2, 0), 'water': (WATER, 4, 3, 0),
}


def deck(name):
    atom, ne, na, nf = CASES[name]
    core = 'FrozenCore' if nf else 'NoFrozenCore'
    coords = atom.replace('; ', '\n')
    return f"""! STO-3G VeryTightSCF NoRI NoCOSX {core} NoSym Bohrs NoAutoStart
%maxcore 1100
%casscf
 nel {ne}
 norb {na}
 mult 1
 nroots 2
 GTol 1e-7
 ETol 1e-12
 MaxIter 150
end
%autoci
 CIType FIC-NEVPTX(SD)
 NEVPTOrder 6
end
* xyz 0 1
{coords}
*
"""


def run(directory):
    directory.mkdir()
    exe = shutil.which('orca')
    if not exe:
        raise ValueError('put ORCA 7.0.0 and orca_2mkl on PATH')
    for name in CASES:
        base = directory/name
        base.mkdir()
        (base/'case.inp').write_text(deck(name))
        with (base/'case.out').open('w') as handle:
            subprocess.run([exe, 'case.inp'], cwd=base, stdout=handle,
                           stderr=subprocess.STDOUT, check=True)
        subprocess.run([Path(exe).with_name('orca_2mkl'), 'case', '-molden'],
                       cwd=base, stdout=subprocess.DEVNULL, check=True)


def molecule(name):
    return gto.M(atom=CASES[name][0], unit='Bohr', basis='sto-3g', verbose=0)


def collect(directory):
    result = {}
    for name in CASES:
        base = directory/name
        text = (base/'case.out').read_text()
        if ((base/'case.inp').read_text() != deck(name)
                or 'Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text
                or 'CI-ITERATIONS NOT CONVERGED' in text
                or not re.search(r'THE CAS-SCF (?:ENERGY|GRADIENT)\s+HAS CONVERGED', text)
                or text.count('All renormalization terms are omitted') != 2):
            raise ValueError(f'incomplete ORCA 7.0.0 reference in {name}')
        weights = re.findall(r'ROOT=(\d+) WEIGHT=\s+([.0-9]+)', text)
        terms = re.findall(r'^ E\(\s*(\d+)\)R?\s*=\s*([-+.\d]+) Eh', text, re.M)
        c0 = [float(x) for x in re.findall(r'WRef\(C0\)\s+\.\.\.\s+([\d.]+)', text)]
        if (weights != [('0', '0.500000'), ('1', '0.500000')]
                or [int(k) for k, _ in terms] != list(range(7))*2 or len(c0) != 2):
            raise ValueError(f'unexpected state weights or orders in {name}')
        energies = np.array([float(e) for _, e in terms]).reshape(2, 7)
        total = float(re.search(r'FINAL SINGLE POINT ENERGY\s+([-.0-9]+)', text)[1])
        if abs(min(energies.sum(1))-total) > 4.e-9:
            raise ValueError(f'inconsistent final energy in {name}')
        # Read the actual active range. In particular a FrozenCore deck
        # for BeH2 can still retain both inactive orbitals.
        nf = int(re.search(r'Internal orbitals:\s+(\d+)\s+\.\.\.', text)[1])
        label = re.search(r'Correlation treatment\s+\.\.\. (\S+)', text)[1]
        src, _, c, *_ = molden.load(str(base/'case.molden.input'), verbose=0)
        mol = molecule(name)
        np.testing.assert_allclose(src.atom_coords(), mol.atom_coords(), atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(c.T @ mol.intor_symmetric('int1e_ovlp') @ c,
                                   np.eye(mol.nao), atol=1.e-8, rtol=0.)
        result[name] = dict(version='7.0.0', source=deck(name), label=label,
                            weights=[float(w) for _, w in weights], nfrozen=nf,
                            mo=c.tolist(), energies=energies.tolist(), c0=c0)
    DATA.write_text(json.dumps(result, indent=2)+'\n')


def reference(name):
    if name == 'archive':
        old = json.loads(HISTORICAL.read_text())['CH2 two roots STO-3G']
        rows = old['calculations']
        record = dict(weights=[.5, .5], nfrozen=0, mo=old['mo'],
                      energies=[[x['e_ref'], 0., *x['energies']] for x in rows],
                      c0=[x['c0'] for x in rows],
                      occupations=[x['occupations'] for x in rows])
        name = 'ch2'
    else:
        record = json.loads(DATA.read_text())[name]
        if record['source'] != deck(name):
            raise ValueError('deck no longer matches archived reference')
    _, ne, na, _ = CASES[name]
    mol = molecule(name)
    mc = mcscf.CASCI(scf.RHF(mol), na, ne)
    mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.spin, mc.fcisolver.conv_tol = 0, 1.e-14
    mc.state_average_(record['weights'])
    mc.canonicalization = False
    mc.kernel(np.array(record['mo']))
    np.testing.assert_allclose(mc.e_states, np.array(record['energies'])[:, 0],
                               atol=1.e-9, rtol=0.)
    return mc, record


def axes(mc, g):
    """Independent assembly in the supplied orbitals using full AO integrals."""
    dm = mc.make_rdm1()
    f = (mc.get_hcore()+np.einsum('pqrs,rs->pq', g, dm)
         -.5*np.einsum('prsq,rs->pq', g, dm))
    return mc.mo_coeff.T @ f @ mc.mo_coeff


def dense(state, g, r, average, mode='shared-diagonal', root=0):
    """Contour extraction, retaining Dyall matrices in the original MO frame."""
    nc, f = state.ncore, r.nfrozen
    active_end = nc+state.ncas
    avg = average[f:, f:]

    def select(target):
        out = target.copy()
        for part in (slice(0, nc-f), slice(active_end-f, None)):
            a, t = avg[part, part], target[part, part]
            if mode == 'average':
                out[part, part] = a
            elif mode == 'shared-diagonal':
                u = np.linalg.eigh(a)[1]
                # Sum (u_i.T @ F_t @ u_i) u_i u_i.T in the starting basis.
                out[part, part] = (u*np.diag(u.T @ t @ u)) @ u.T
            elif mode != 'state':
                raise ValueError(mode)
        return out

    if isinstance(state.ci, (list, tuple)):
        state = SimpleNamespace(mol=state.mol, ncas=state.ncas, ncore=state.ncore,
                                mo_coeff=state.mo_coeff, ci=state.ci[root], nelecas=state.nelecas,
                                e_tot=state.e_states[root], get_hcore=state.get_hcore)
        root = 0
    return coefficients(state, g, r, root=root, external=select)


def compare(name, backend='cpu'):
    mc, record = reference(name)
    g = mc.mol.intor('int2e', aosym='s1')
    fbar = axes(mc, g)
    for root in range(2):
        kwargs = dict(order=6, root=root, nfrozen=record['nfrozen'], backend=backend)
        state = fic_nevpt(mc, **kwargs)
        shared = fic_nevpt(mc, **kwargs, external_fock='shared-diagonal')
        supplied = np.asarray(record['energies'][root])[2:]
        control = dense(mc, g, shared, fbar, root=root)
        average = dense(mc, g, state, fbar, mode='average', root=root)
        ordinary = dense(mc, g, state, fbar, mode='state', root=root)
        deviations = [np.max(abs(x-supplied)) for x in
                      (state.energies[2:], average[2:], shared.energies[2:])]
        dense_error = max(np.max(abs(control[2:]-shared.energies[2:])),
                          np.max(abs(ordinary[2:]-state.energies[2:])))
        print(name, root, 'frozen', record['nfrozen'], 'spectrum', *deviations,
              'dense', dense_error, 'c0', abs(np.sqrt(shared.c0)-record['c0'][root]),
              'discarded', shared.shared_info['max_off_diagonal'], flush=True)
        if dense_error > 1.e-9:
            raise ArithmeticError('determinant and production coefficients disagree')
        if deviations[-1] > 6.e-10 or abs(np.sqrt(shared.c0)-record['c0'][root]) > 6.e-9:
            raise ArithmeticError('shared axes disagree with the native energy or reference norm')
        if 'occupations' in record:
            occ = shared.natural_orbitals()[0]
            print(name, root, 'occupations', np.max(abs(occ-record['occupations'][root])))
            np.testing.assert_allclose(occ, record['occupations'][root], atol=6.e-9, rtol=0.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path)
    mode.add_argument('--collect', type=Path)
    parser.add_argument('--case', choices=['archive', *CASES], action='append')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.run:
        run(args.run)
    elif args.collect:
        collect(args.collect)
    else:
        for case in args.case or ['archive', *CASES]:
            compare(case, 'gpu' if args.gpu else 'cpu')
