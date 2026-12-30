"""Check ORCA 7 Davidson residuals and sensitivity of the nonvariational shift.

The archived subset covers both cutoff choices, centers, and all four
displacements on each molecule's most sensitive Cartesian and field axes.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import scf

from .cas_xray import molecule, orbitals
from .cis_d import DATA
from .cis_d_grad_orca import ARCHIVE, inputs
from electrolites import cis_d

VECTORS = ARCHIVE.with_suffix('.npz')
AXES = {'water': ('g1', 'f1'), 'h2co': ('g9', 'f1')}


def selected():
    for name, method, key, deck in inputs():
        if method in ('full', 'full-tight') and (key == 'center' or key.split('-')[0] in AXES[name]):
            yield name, method, key, deck


def export(path, output):
    """Read only the real closed-shell TDA vector format of these 7.0.0 jobs."""
    cases = json.loads(ARCHIVE.read_text())['cases']
    data = {}
    for name, method, key, deck in selected():
        folder = path/name/method/key
        mol = molecule(deck, 'def2-svp')
        source = json.loads((folder/'calc.json').read_text())
        c = orbitals(mol, source)
        mo = source['Molecule']['MolecularOrbitals']['MOs']
        eps = np.array([x['OrbitalEnergy'] for x in mo])
        no, n = mol.nelectron//2, mol.nao
        raw = (folder/'calc.cis').read_bytes()
        header = np.frombuffer(raw, '<i4', count=9)
        dtype = np.dtype([('label', '<6i4'), ('energy', '<2f8'), ('b', '<f8', (no, n-no))])
        roots = np.frombuffer(raw, dtype=dtype, offset=36)
        b = roots['b'].reshape(6, -1)
        ref = cases[name+'/'+method]
        text = (folder/'calc.out').read_text()
        blocks = text.split('*** DAVIDSON DONE ***')[:-1]
        norms = [re.findall(r'Maximum residual norm\s*:\s+(\S+)', block) for block in blocks]
        if ((folder/'calc.inp').read_text() != deck or 'ORCA TERMINATED NORMALLY' not in text
                or 'Program Version 7.0.0' not in text
                or list(map(len, norms)) != ref['cycles'][key]
                or not np.array_equal(header, [6, 0, no-1, no, n-1, -1, -1, -1, -1])
                or not np.array_equal([x['Occupancy'] for x in mo], [2]*no+[0]*(n-no))
                or not np.all(roots['label'][:, 0] == no*(n-no))
                or not np.array_equal(roots['label'][:, 2], [1]*3+[3]*3)
                or np.max(abs(roots['energy'][:, 0]-ref['energies'][key][1:])) > 1.e-11
                or np.max(abs(np.linalg.norm(b, axis=1)-1)) > 1.e-10):
            raise ValueError(f'{folder}: unrecognized or inconsistent CIS records')
        prefix = f'{name}/{key}/'
        for label, value in (('c', c), ('eps', eps)):
            if not np.array_equal(data.setdefault(prefix+label, value), value):
                raise ValueError(f'{folder}: inconsistent RHF orbitals')
        data[prefix+method] = b
        data[prefix+method+'-printed'] = np.array([float(a[-1]) for a in norms])
    np.savez_compressed(output, **data)


def _compare(mf, b, sign, factors, gap):
    td = mf.TDA().set(singlet=sign > 0)
    a = td.gen_vind()[0](np.eye(b.shape[1]))
    w, v = np.linalg.eigh(a)
    raw = np.einsum('ri,ij,rj->r', b, a, b)
    residual = np.linalg.norm(b @ a-raw[:, None]*b, axis=1)
    if np.min(abs(np.diag(b @ v[:, :3]))) < .999:
        raise ValueError('lost the uncorrected CIS root')

    def energies(omega, vectors):
        result = []
        for e, x in zip(omega, vectors):
            z = cis_d._pair_terms(factors, gap, e, x.reshape(gap.shape), sign, np, 4, 1.e-8)[0]
            comp = np.r_[z[:3].sum(axis=0), z[3]]
            result.append([e+comp @ DATA['scaling'][s] for s in ('full', 'scs')])
        return np.array(result)

    return residual, energies(raw, b), energies(w[:3], v[:, :3].T)


def compare(archive=VECTORS, subset=()):
    """Compare exported and rediagonalized roots with identical RHF orbitals."""
    cases = json.loads(ARCHIVE.read_text())['cases']
    with np.load(archive, allow_pickle=False) as data:
        for name, method, key, deck in selected():
            label = f'{name}/{method}/{key}'
            if subset and label not in subset:
                continue
            prefix = f'{name}/{key}/'
            b = data[prefix+method]
            mol = molecule(deck, 'def2-svp')
            mf = scf.RHF(mol)
            no = mol.nelectron//2
            c = mf.mo_coeff = data[prefix+'c']
            eps = mf.mo_energy = data[prefix+'eps']
            mf.mo_occ = np.r_[[2.]*no, [0.]*(mol.nao-no)]
            if key.startswith('f'):
                field = np.fromstring(deck.split(' EField ')[1].splitlines()[0], sep=',')
                h = mf.get_hcore()+np.einsum('x,xij->ij', field, mol.intor_symmetric('int1e_r', comp=3))
                mf.get_hcore = lambda *args: h
            fock_error = np.max(abs(c.T @ mf.get_fock() @ c-np.diag(eps)))
            gap = eps[None, no:]-eps[:no, None]
            factors = cis_d._factors(mol, c, 'def2-svp-ri', np)
            results = [_compare(mf, block, sign, factors, gap) for block, sign in ((b[:3], 1), (b[3:], -1))]
            res, raw, exact = [np.concatenate(x) for x in zip(*results)]
            ref = np.array([cases[f'{name}/{m}']['energies'][key][1:]
                            for m in (method, method.replace('full', 'scs'))]).T
            printed = data[prefix+method+'-printed']
            delta = np.max(abs(res.reshape(2, 3).max(axis=1)**2-printed))
            yield dict(name=label, fock_error=float(fock_error), residual=res.tolist(),
                       printed=printed.tolist(), squared_error=float(delta),
                       raw_error=(raw-ref).tolist(), diagonalized_error=(exact-ref).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--archive', type=Path, default=VECTORS)
    args = parser.parse_args()
    if args.collect is not None:
        export(args.collect, args.archive)
    else:
        for row in compare(args.archive):
            print(json.dumps(row, allow_nan=False), flush=True)
