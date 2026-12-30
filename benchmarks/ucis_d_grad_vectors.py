"""Recompute unrestricted ORCA 7 CIS(D) shifts from saved and rediagonalized vectors."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from pyscf import scf

from .cas_xray import molecule, orbitals
from .ucis_d_grad_orca import ARCHIVE, ENERGY_ARCHIVE, SCALING, inputs
from electrolites import cis_d

AXES = {'nh2': ('g1', 'f0', 'f1'), 'ch2': ('g2', 'f2')}


def selected(energy_check):
    for name, method, key, deck in inputs(energy_check):
        if method in ('full', 'loose') and (key == 'center' or key.split('-')[0] in AXES[name]):
            yield name, method, key, deck


def _orbitals(mol, source):
    mos = source['Molecule']['MolecularOrbitals']
    n = mol.nao
    c, eps = [], []
    for s, no in enumerate(mol.nelec):
        idx = slice(s*n, (s+1)*n)
        block = {k: mos[k][idx] for k in ('OrbitalLabels', 'MOs')}
        m = block['MOs']
        if not np.array_equal([x['Occupancy'] for x in m], [1]*no+[0]*(n-no)):
            raise ValueError('unrecognized UHF occupations')
        c.append(orbitals(mol, dict(Molecule=dict(MolecularOrbitals=block))))
        eps.append([x['OrbitalEnergy'] for x in m])
    return np.array(c), np.array(eps)


def export(path, output, energy_check):
    """Read just the real, full orbital UHF CIS records of these ORCA 7.0.0 inputs."""
    data = json.loads((ENERGY_ARCHIVE if energy_check else ARCHIVE).read_text())
    records = {}
    for name, method, key, deck in selected(energy_check):
        folder = path/name/method/key
        mol = molecule(deck, 'def2-svp')
        c, eps = _orbitals(mol, json.loads((folder/'calc.json').read_text()))
        na, nb = mol.nelec
        n = mol.nao
        nvec = na*(n-na)+nb*(n-nb)
        raw = (folder/'calc.cis').read_bytes()
        header = np.frombuffer(raw, '<i4', count=9)
        dtype = np.dtype([('label', '<6i4'), ('energy', '<2f8'), ('b', '<f8', (nvec,))])
        roots = np.frombuffer(raw, dtype=dtype, offset=36)
        b = roots['b']
        case = data['cases'][name]
        energies = dict(zip(data['columns'], case['energies'][key]))
        ref = [energies[f'{method}{i}'] for i in (1, 2, 3)]
        text = (folder/'calc.out').read_text()
        norms = re.findall(r'Maximum residual norm\s*:\s+(\S+)', text)
        if ((folder/'calc.inp').read_text() != deck or 'ORCA TERMINATED NORMALLY' not in text
                or 'Program Version 7.0.0' not in text
                or len(norms) != case['diagnostics'][method]['cycles'][key]
                or not np.array_equal(header, [3, 0, na-1, na, n-1, 0, nb-1, nb, n-1])
                or not np.all(roots['label'][:, 0] == nvec)
                or not np.array_equal(roots['label'][:, 2], case['printed_mult'])
                or not np.array_equal(roots['label'][:, 4], np.arange(3))
                or np.max(abs(roots['energy'][:, 0]-ref)) > 1.e-11
                or np.max(abs(np.linalg.norm(b, axis=1)-1)) > 1.e-10):
            raise ValueError(f'{folder}: unrecognized or inconsistent UHF CIS records')
        prefix = f'{name}/{key}/'
        for label, value in (('c', c), ('eps', eps)):
            if not np.array_equal(records.setdefault(prefix+label, value), value):
                # TRAH can return minutely different canonical orbitals.
                # Always replay the orbitals from the matching run.
                records[prefix+method+'-'+label] = value
        records[prefix+method] = b
        records[prefix+method+'-printed'] = float(norms[-1])
    np.savez_compressed(output, **records)


def _compare(mf, b, gaps, factors, scales):
    a = mf.TDA().gen_vind()[0](np.eye(b.shape[1]))
    w, v = np.linalg.eigh(a)
    raw = np.einsum('ri,ij,rj->r', b, a, b)
    res = np.linalg.norm(b @ a-raw[:, None]*b, axis=1)
    if np.min(abs(np.diag(b @ v[:, :3]))) < .999:
        raise ValueError('lost the uncorrected UHF CIS root')

    def energy(omega, x):
        vectors = [z.reshape((len(x),)+g.shape) for z, g in
                   zip(np.split(x, [gaps[0].size], axis=1), gaps)]
        terms, _ = cis_d._spin_terms(factors, gaps, omega, vectors, np, 4, 1.e-8)
        components = np.column_stack((terms[:, :3].sum(axis=1), terms[:, 3]))
        return omega[:, None]+components @ scales.T

    return res, energy(raw, b), energy(w[:3], v[:, :3].T)


def compare(archive, energy_check):
    data = json.loads((ENERGY_ARCHIVE if energy_check else ARCHIVE).read_text())
    with np.load(archive, allow_pickle=False) as records:
        for name, method, key, deck in selected(energy_check):
            mol = molecule(deck, 'def2-svp')
            mf = scf.UHF(mol)
            prefix = f'{name}/{key}/'
            c = mf.mo_coeff = records.get(prefix+method+'-c', records[prefix+'c'])
            eps = mf.mo_energy = records.get(prefix+method+'-eps', records[prefix+'eps'])
            mf.mo_occ = np.array([np.arange(mol.nao) < n for n in mol.nelec], dtype=float)
            if key.startswith('f'):
                field = np.fromstring(deck.split(' EField ')[1].splitlines()[0], sep=',')
                h = mf.get_hcore()+np.einsum('x,xij->ij', field, mol.intor_symmetric('int1e_r', comp=3))
                mf.get_hcore = lambda *args: h
            fock = [np.max(abs(x.T @ f @ x-np.diag(e))) for x, f, e in zip(c, mf.get_fock(), eps)]
            gaps = [e[None, n:]-e[:n, None] for e, n in zip(eps, mol.nelec)]
            factors = [cis_d._factors(mol, x, 'def2-svp-ri', np) for x in c]
            modes = ('full', 'scs') if energy_check else tuple(SCALING)
            if method == 'loose':
                modes = ('loose',)
            scales = np.array([SCALING.get(mode, SCALING['full']) for mode in modes])
            res, raw, exact = _compare(mf, records[prefix+method], gaps, factors, scales)
            point = data['cases'][name]['energies'][key]
            energies = dict(zip(data['columns'], point))
            printed = float(records[prefix+method+'-printed'])
            # Reweight the tight exported vectors. Each independent ORCA
            # scale deck still contributes its own reference energies.
            for mode, fixed, rediagonalized in zip(modes, raw.T, exact.T):
                ref = [energies[f'{mode}{i}'] for i in (1, 2, 3)]
                yield dict(name=f'{name}/{mode}/{key}', fock_error=float(max(fock)),
                           residual=res.tolist(), printed=printed, squared_error=float(abs(res.max()**2-printed)),
                           raw_error=(fixed-ref).tolist(), diagonalized_error=(rediagonalized-ref).tolist())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collect', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--energy-check', action='store_true')
    args = parser.parse_args()
    source = ENERGY_ARCHIVE if args.energy_check else ARCHIVE
    archive = args.archive or source.with_suffix('.npz')
    if args.collect is not None:
        export(args.collect, archive, args.energy_check)
    else:
        for row in compare(archive, args.energy_check):
            print(json.dumps(row, allow_nan=False), flush=True)
