"""Run and replay paired ORCA 7 QD-Bloch and Van Vleck controls on fixed orbitals.

Use --run EMPTY_SCRATCH with orca and orca_2mkl on PATH, then --collect SCRATCH.
Run without arguments to compare the archived results.
"""
import argparse
import itertools
import json
import re
import shutil
import subprocess
from copy import copy
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.tools import molden
from scipy import linalg

from benchmarks import caspt2k_ri as ri
from benchmarks.caspt2k_orbitals import reference as determinant_reference
from benchmarks.fic_nevpt_shared import CASES as SHARED
from benchmarks.mrpt2_transitions import _axes, _fic, _sc
from electrolites.mrpt2_multistate import QDNEVPT2
from electrolites.mrpt2_ref import embed_ci

DATA = Path(__file__).with_name('data')/'qd_nevpt_bloch_orca7.json'
CASES = {**SHARED, **{name+'-fc': (*SHARED[name][:3], 1) for name in ('water', 'ch2-alt')}}
CONTROLS = {'h4': 2, 'beh2': 3, 'ch2-alt': 3, 'ch2-alt-fc': 3,
            'ch2-small': 2, 'ch2-small-fc': 2, 'water': 3, 'water-fc': 3}


def molecule(name):
    return gto.M(atom=CASES[name][0], unit='Bohr', basis='sto-3g', verbose=0)


def deck(name, kind):
    atom, ne, na, nf = CASES[name]
    core = 'FrozenCore' if nf else 'NoFrozenCore'
    coords = atom.replace('; ', '\n')
    return f"""! STO-3G VeryTightSCF NoRI NoCOSX {core} NoSym Bohrs NoAutoStart
%maxcore 1100
%casscf
 nel {ne}
 norb {na}
 mult 1
 nroots {CONTROLS[name]}
 GTol 1e-7
 ETol 1e-12
 MaxIter 150
 PrintLevel 4
 PTMethod SC_NEVPT2
 PTSettings
   PrintLevel 4
   QDType QD_{kind}
 end
end
* xyz 0 1
{coords}
*
"""


def run(path):
    exe = shutil.which('orca')
    if not exe:
        raise ValueError('put ORCA 7 and orca_2mkl on PATH')
    path.mkdir()
    for name, mode in itertools.product(CONTROLS, ('Bloch', 'VanVleck')):
        d = path/f'{name}-{mode}'
        d.mkdir()
        (d/'case.inp').write_text(deck(name, mode))
        with (d/'case.out').open('w') as log:
            subprocess.run([exe, 'case.inp'], cwd=d, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        subprocess.run([Path(exe).with_name('orca_2mkl'), 'case', '-molden'],
                       cwd=d, stdout=subprocess.DEVNULL, check=True)


def _read(path, name, mode):
    d = path/f'{name}-{mode}'
    text = (d/'case.out').read_text()
    if ((d/'case.inp').read_text() != deck(name, mode)
            or 'Program Version 7.0.0' not in text or 'ORCA TERMINATED NORMALLY' not in text
            or 'CI-ITERATIONS NOT CONVERGED' in text
            or not re.search(r'THE CAS-SCF (?:ENERGY|GRADIENT)\s+HAS CONVERGED', text)):
        raise ValueError(f'incomplete reference for {name}-{mode}')
    n = CONTROLS[name]
    prefix, result = text.split('QD-NEVPT2 Results')
    tag = 'Van Vleck' if mode == 'VanVleck' else mode
    if not result.lstrip().startswith(f'({tag})'):
        raise ValueError('wrong QD variant')
    nf = {int(k)+1 for k in re.findall(r'Last\s+frozen\s+orbital\s+\.\.\.\s+(\d+)', prefix)}
    if (nf or {0}) != {CASES[name][3]}:
        raise ValueError('unexpected number of frozen orbitals')

    def fields(section, label):
        values = re.findall(label+r'\s*=\s*([+-.0-9]+)', section)
        if len(values) != n:
            raise ValueError(f'incomplete {name} {label}')
        return list(map(float, values))

    def matrix(label):
        rows = result.split(label)[1].strip().splitlines()[1:n+1]
        a = np.array([re.findall(r'-?\d+\.\d{6}', row) for row in rows], dtype=float)
        if a.shape != (n, n):
            raise ValueError(f'incomplete {name} {label}')
        return a.tolist()

    src, _, c, *_ = molden.load(str(d/'case.molden.input'), verbose=0)
    mol = molecule(name)
    np.testing.assert_allclose(src.atom_coords(), mol.atom_coords(), atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(c.T @ mol.intor_symmetric('int1e_ovlp') @ c,
                               np.eye(mol.nao), atol=1.e-8, rtol=0.)
    record = dict(source=deck(name, mode), mo=c.tolist(),
                  e0=fields(result, 'E0'), single=fields(prefix, r'Total Energy \(E0\+dE\)\s*:\s*E'),
                  total=fields(result, r'Total Energy \(E0\+dE\)\s*:\s*E'),
                  raw=matrix('Total Hamiltonian to be processed'))
    if mode == 'VanVleck':
        record['final'] = matrix('Symmetrized Hamiltonian')
    return record


def collect(path):
    results = {'version': '7.0.0'}
    for name in CONTROLS:
        a, b = [_read(path, name, kind) for kind in ('Bloch', 'VanVleck')]
        if any(a[key] != b[key] for key in ('mo', 'e0', 'single', 'raw')):
            raise ValueError(f'the two native models must start from the same states in {name}')
        results[name] = dict(a, source=[a['source'], b['source']],
                             final=b['final'], van_vleck=b['total'])
    DATA.write_text(json.dumps(results, indent=2)+'\n')


def reference(name, data, fitted=False):
    mol = molecule(name)
    mf = scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    _, ne, na, _ = CASES[name]
    mc = mcscf.CASCI(mf, na, ne)
    mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.spin, mc.fcisolver.conv_tol = 0, 1.e-14
    mc.fcisolver.nroots = CONTROLS[name]
    mc.canonicalization = False
    mc.kernel(np.array(data['mo']))
    if not np.all(mc.converged):
        raise ArithmeticError('CASCI failed')
    return mc


def _phase(a, b):
    """One common diagonal sign change on both sides of every matrix element."""
    def error(signs):
        return np.max(abs(a-np.outer(signs, signs)*b))

    return min(itertools.product((-1., 1.), repeat=len(a)), key=error)


def _integrals(mc):
    fit = getattr(mc, 'with_df', None)
    if fit is None:
        return None
    b = ri._three(mc.mol, fit.auxmol)
    v = ri._metric(fit.auxmol)
    return ri.four_index(b, v, fit.get_naoaux())


def dense(mc, nfrozen, contraction):
    """Build every Bloch column in determinant space, without transition strings."""
    eri = _integrals(mc)
    columns = []
    for j, ci in enumerate(mc.ci):
        child = copy(mc)
        child.ci, child.e_tot = ci, mc.e_tot[j]
        options = dict(nfrozen=nfrozen)
        r, e = determinant_reference(child, options, eri)
        if contraction == 'sc':
            # Canonical external orbitals of this ket. Core rotations
            # leave each CAS bra unchanged (each core orbital is paired).
            u = _axes(r, child, {})
            child.mo_coeff = mc.mo_coeff @ linalg.block_diag(np.eye(nfrozen), u)
            r, e = determinant_reference(child, options, eri)
            total, _, psi = _sc(r, e)
        elif contraction == 'fic':
            total, _, psi = _fic(r, e, {}, False)
        else:
            raise ValueError(contraction)
        # The moment code normalizes |0> + |1>. Recover the intermediate
        # normalization before applying the Hamiltonian to |1> only.
        first = psi/np.vdot(r.c0, psi)-r.c0
        image = r.full_space().apply_2e(r.h1, r.eri, first)
        bras = [embed_ci(c, r.ncore, r.ncas, r.nelecas, r.norb)[0] for c in mc.ci]
        np.testing.assert_allclose([np.vdot(b, first) for b in bras], 0., atol=1.e-10)
        v = np.array([np.vdot(b, image) for b in bras])
        np.testing.assert_allclose(v[j]+e, total, atol=1.e-10, rtol=0.)
        columns.append(v)
    return np.diag(mc.e_tot)+np.column_stack(columns)


def archived(name):
    data = json.loads(DATA.read_text())
    row = data[name]
    if (data['version'] != '7.0.0'
            or row['source'] != [deck(name, mode) for mode in ('Bloch', 'VanVleck')]):
        raise ValueError('replay inputs have changed')
    return row


def native_errors(pt, result, record):
    raw = np.asarray(record['raw'])
    signs = _phase(result.heff, raw)
    gauge = np.outer(signs, signs)
    return np.array([
        np.max(abs(pt.mc.e_tot-record['e0'])),
        np.max(abs(pt.e_single-record['single'])),
        np.max(abs(result.heff-gauge*raw)),
        np.max(abs(pt.heff-gauge*record['final'])),
        np.max(abs(np.sort(result.e_tot)-np.sort(record['total']))),
        np.max(abs(pt.e_tot-np.sort(record['van_vleck']))),
    ])


def check(name, contraction, *, fitted=False, backend='cpu', blocks=False):
    row = archived(name)
    mc = reference(name, row, fitted)
    nfrozen = CASES[name][3]
    pt = QDNEVPT2(mc, nfrozen=nfrozen, contraction=contraction, backend=backend,
                  h_class='blocks' if blocks else 'store', h_block_size=1)
    pt.kernel()
    result = pt.bloch()
    h = dense(mc, nfrozen, contraction)
    # Generalized Schur decomposition, independent of the driver's direct eigensolve.
    e = linalg.eigvals(h, np.eye(len(h)))
    errors = np.array([
        np.max(abs(h-result.heff)),
        np.max(abs(np.sort(e)-np.sort(result.e_tot))),
        np.max(abs(np.linalg.eigvalsh(.5*(h+h.T))-pt.e_tot)),
        result.left_residual, result.right_residual, result.biorthogonality_error,
    ])
    native = native_errors(pt, result, row) if contraction == 'sc' and not fitted else None
    return pt, result, errors, native


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CONTROLS, action='append')
    parser.add_argument('--run', type=Path)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--blocks', action='store_true')
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    if args.run:
        run(args.run)
    elif args.collect:
        collect(args.collect)
    else:
        for name in args.case or CONTROLS:
            for kind in ('sc', 'fic'):
                pt, out, err, native = check(name, kind, fitted=args.fit, blocks=args.blocks,
                                              backend='gpu' if args.gpu else 'cpu')
                print(name, kind, 'condition', out.condition_number,
                      'asymmetry', np.max(abs(out.heff-out.heff.T)),
                      'spectral difference', np.max(abs(out.e_tot-pt.e_tot)),
                      'errors', err.tolist(), flush=True)
                if np.max(err) > 1.e-9:
                    raise ArithmeticError('inconsistent determinant controls')
                if native is not None:
                    print(name, 'native', native.tolist(), flush=True)
