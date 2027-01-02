"""Check the CASPT2-K coefficient spectra and class A on the supplied orbitals.

    python -m benchmarks.caspt2k_reference --inputs /scratch/k-new
    python -m benchmarks.caspt2k_reference --extract /scratch/k-new --out FILE
    python -m benchmarks.caspt2k_reference [--gpu]

For each directory run ORCA 7.0.0 on calc.inp and orca_2mkl calc -molden
before --extract. Replay needs only the small archive of occupied columns,
printed eigenvalues and energies. Empty/virtual orbitals can be completed
arbitrarily, since the active and inactive spaces fix their complement.
"""
import argparse
import contextlib
import io
import json
import re
from pathlib import Path

import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.tools import molden

from benchmarks.caspt2k import lower_bound
from electrolites._population import host
from electrolites.caspt2_gpu import ORCA_NAMES
from electrolites.caspt2k import CASPT2K, _system

DATA = Path(__file__).with_name('data')
ARCHIVE = DATA / 'caspt2k_reference.json'
ALIASES = ('ch2_sto', 'ch2_dz', 'h2co', 'ch2_22', 'ch2_22dz', 'h2o_22',
           'h2o_22dz', 'n2_1.12', 'n2_1.6', 'n2_2.2', 'n2_3.0')


def cases():
    records = json.loads((DATA / 'caspt2k_orca7.json').read_text())['cases']
    for key, (name, c) in zip(ALIASES, records.items(), strict=True):
        states = next(r['states'] for r in c['runs']
                      if r['method'] == 'caspt2k' and not r['options'])
        yield key, name, c, states


def molecule(c):
    return gto.M(atom=c['atom'], basis=c['basis'], spin=c['spin'], verbose=0)


def write_inputs(folder):
    for key, _, c, _ in cases():
        d = folder / key
        d.mkdir(parents=True, exist_ok=False)
        mult = c['spin'] + 1
        ne, n = c['cas']
        atoms = c['atom'].replace('; ', '\n')
        (d / 'calc.inp').write_text(
            f"! {c['basis']} NoFrozenCore VeryTightSCF\n%casscf\n"
            f" nel {ne} norb {n} mult {mult} nroots {c['nroots']}\n"
            " etol 1e-11 gtol 1e-7 maxiter 200\n"
            " PTMethod FIC_CASPT2K\n"
            " PTSettings NThresh 1e-6 D4TPre 0 D3TPre 0 MaxIter 60 end\n"
            f"end\n* xyz 0 {mult}\n{atoms}\n*\n")


def read_values(text, c):
    nr, n = c['nroots'], c['cas'][1]
    if not ('Program Version 7.0.0' in text and 'ORCA TERMINATED NORMALLY' in text
            and re.search(r'THE CAS-SCF (ENERGY|GRADIENT)\s+HAS CONVERGED', text)
            and len(re.findall(r'CASPT2 calculation converged', text)) == nr):
        raise ValueError('require a converged ORCA 7.0.0 CASSCF and CASPT2 for every root')
    tables = []
    for block in text.split('Fock-fitting:')[1:]:
        rows, treg = block.split('Singular values avoided with regularization', 1)
        items = re.findall(r'^\s*(\d+)\s+(-?\d+\.\d+)\s*$', rows, re.M)
        if ([int(i) for i, _ in items] != list(range(n*(n+1)//2))
                or float(re.search(r'TReg=([\d.e+-]+)', treg)[1]) != .01):
            raise ValueError('unexpected coefficient table or regularizer')
        tables.append([float(x) for _, x in items])
    fields = {k: [float(x) for x in re.findall(p + r'\s*([-+.\dEe]+)', text)]
              for k, p in [('e2', r'Total Energy Correction\s*: dE ='),
                           ('e_ref', r'Reference\s+Energy\s*: E0 ='),
                           ('min_den_a', r'smallest energy denominator ITUV =')]}
    parts = re.findall(r'^Class (\w+)\s*: dE=\s+([-+.\dEe]+)', text, re.M)
    if (len(tables) != 2*nr or len(parts) != 8*nr
            or any(len(x) != nr for x in fields.values())):
        raise ValueError('incomplete set of energies or coefficient spectra')
    for i in range(nr):
        row = {k: x[i] for k, x in fields.items()}
        row['class_d'] = {k: float(e) for k, e in parts[8*i:8*i+8]}
        yield row, tables[2*i:2*i+2]


def extract(folder):
    out = {}
    for key, label, c, refs in cases():
        d = folder / key
        text = (d / 'calc.out').read_text(errors='replace')
        spectra = []
        for (state, eigs), ref in zip(read_values(text, c), refs, strict=True):
            for a, val in state.items():
                diff = (max(abs(val[k]-ref[a][k]) for k in ref[a])
                        if a == 'class_d' else abs(val-ref[a]))
                if diff > (2.e-3 if a == 'min_den_a' else 2.e-7):
                    raise ValueError(f'{label} changed {a} by {diff:g}')
            spectra.append(eigs)
        with contextlib.redirect_stdout(io.StringIO()):
            src, _, mo, *_ = molden.load(str(d / 'calc.molden.input'), verbose=0)
        mol = molecule(c)
        if (np.max(abs(src.atom_coords()-mol.atom_coords())) > 1.e-7
                or not np.array_equal(src.atom_charges(), mol.atom_charges())
                or np.max(abs(mo.T @ mol.intor_symmetric('int1e_ovlp') @ mo
                              - np.eye(mol.nao))) > 1.e-7):
            raise ValueError(f'different basis or geometry in {label}')
        stop = (mol.nelectron-c['cas'][0])//2 + c['cas'][1]
        out[key] = dict(name=label, columns=mo[:, :stop].tolist(), spectra=spectra)
        # The first few reported negative ITUV denominators provide an
        # independent spectrum check beyond the minimum for the N2 scan.
        if key.startswith('n2_'):
            rows = re.findall(r'Denominator is negative for DEpsilon ITUV i=(\d+) '
                              r'mu=(\d+)\s*:\s*(\S+) < 0', text)
            out[key]['ituv_warnings'] = [[int(i), int(mu), float(x)] for i, mu, x in rows]
    return out


def reference(c, columns):
    mol = molecule(c)
    coeff = np.asarray(columns)
    ne, n = c['cas']
    nc = (mol.nelectron-ne)//2
    if (coeff.shape != (mol.nao, nc+n) or np.iscomplexobj(coeff)
            or not np.isfinite(coeff).all()):
        raise ValueError('expected finite real occupied and active MO columns')
    # Symmetric orthogonalization removes print noise. A complete QR in
    # the square-root metric supplies virtuals without rotating the CAS.
    s = mol.intor_symmetric('int1e_ovlp')
    factor = np.linalg.cholesky(s).T
    m = factor @ coeff
    w, u = np.linalg.eigh(m.T @ m)
    if np.max(abs(w-1)) > 2.e-7:
        raise ValueError('checkpoint columns must be orthonormal in this AO basis')
    m = m @ (u / np.sqrt(w)) @ u.T
    q = np.linalg.qr(m, mode='complete')[0]
    full = np.column_stack((m, q[:, m.shape[1]:]))
    mf = (scf.ROHF if c['spin'] else scf.RHF)(mol)
    mc = mcscf.CASCI(mf, n, ne)
    mc.canonicalization = False
    if c['spin'] == 0:
        mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.conv_tol = 1.e-13
    mc.fcisolver.nroots = c['nroots']
    mc.kernel(np.linalg.solve(factor, full))
    if not mc.converged:
        raise ArithmeticError('CASCI did not converge')
    return mc


def compare(mc, root, spectra, ref, backend):
    pt = CASPT2K(mc, root=root)
    pt.backend = backend
    pt.active_basis = 'reference'
    pt.verbose = 0
    pt.conv_tol = 1.e-9
    pt.kernel()
    if not pt.converged or abs(pt.e_ref-ref['e_ref']) > 1.e-7:
        raise ArithmeticError(f'unconverged equations or wrong root {root}')
    u = pt.fit_rotation
    d = u.T @ host(pt._data.strings['E',]) @ u
    e = np.einsum('pqrs,pt,qu,rv,sw->tuvw', host(pt._data.strings['E', 'E']),
                  u, u, u, u, optimize=True)
    eig = [np.linalg.eigvalsh(_system(d, e, sign)) for sign in (1, -1)]
    delta = {k: pt.e_class_d[k]-ref['class_d'][ORCA_NAMES[k]] for k in 'ABCDEFGH'}
    if np.shape(spectra) != np.shape(eig):
        raise ValueError('expected two complete packed-matrix spectra')
    row = dict(e0=pt.e_ref-ref['e_ref'], eig=float(np.max(abs(np.array(eig)-spectra))),
               bound=lower_bound(pt), local=pt.min_denominator['A'], orca=ref['min_den_a'],
               A=delta['A'], rest=max(abs(delta[k]) for k in 'BCDEFGH'),
               E2=pt.e_corr-ref['e2'])
    if (not np.isfinite(list(row.values())).all() or abs(row['e0']) > 1.e-8
            or row['eig'] > 1.e-6 or row['rest'] > 1.e-8):
        raise ArithmeticError(f'fixed-orbital control failed for root {root}: {row}')
    if abs(pt.class_a_lower_bound-row['bound']) > 1.e-10:
        raise ArithmeticError('string and independent 1-RDM bounds disagree')
    if row['local'] < row['bound']-1.e-6:
        raise ArithmeticError(f'root {root} violates the class A lower bound')
    return row


def replay(archive, backend='cpu'):
    for key, label, c, states in cases():
        record = archive[key]
        if label != record['name']:
            raise ValueError('unexpected order in reference data')
        mc = reference(c, record['columns'])
        for i, (ref, eig) in enumerate(zip(states, record['spectra'], strict=True)):
            result = compare(mc, i, eig, ref, backend)
            print(f'{key:10s} {i}', ' '.join(f'{k}={v:+.7g}' for k, v in result.items()),
                  flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--inputs', type=Path)
    action.add_argument('--extract', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.inputs:
        write_inputs(args.inputs)
    elif args.extract:
        record = extract(args.extract)
        if args.out:
            args.out.write_text(json.dumps(record, indent=1, allow_nan=False)+'\n')
        else:
            replay(record, 'gpu' if args.gpu else 'cpu')
    else:
        replay(json.loads(ARCHIVE.read_text()), 'gpu' if args.gpu else 'cpu')
