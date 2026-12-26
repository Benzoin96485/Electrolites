"""Correlated CAS magnetism against stored ORCA 7.0.0 results.

ORCA and this code use the same orbitals (benchmarks/data/qdpt_orca7.json).
Columns: largest errors of the spin-free energies (Eh), spin-orbit levels
(cm-1), D (cm-1) or g g^T, hyperfine values (MHz), moment at 4 K (mu_B)
and chi T (cm3 K/mol). ORCA is not needed.

    python benchmarks/cas_magnetic.py [gpu]
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from electrolites.cas_magnetic import CASReference
from electrolites.kramers import kramers_tensors

DATA = Path(__file__).with_name('data')
MODEL = {'sc': ('sc-nevpt2', {'pt2_single_cutoff': 1e-6}), 'qd': ('qd-nevpt2', {}),
         'fic': ('fic-nevpt2', {}), 'caspt2': ('caspt2', {}), 'caspt2k': ('caspt2-k', {}),
         'ac0': ('ac0', {})}


def reference(name, backend='cpu'):
    """CASReference on ORCA's core and active orbitals, any virtual basis."""
    s = json.loads((DATA / 'qdpt_orca7.json').read_text())[name]
    n = s['spin']
    mol = gto.M(atom=s['atom_bohr'], unit='Bohr', basis='def2-tzvp', spin=n, verbose=0)
    w, u = np.linalg.eigh(mol.intor('int1e_ovlp'))
    half, inv = (u * w**.5) @ u.T, (u * w**-.5) @ u.T
    occ = np.array(s['orbitals'])
    q = np.linalg.qr(half @ occ, mode='complete')[0]
    mo = np.hstack([occ, inv @ q[:, occ.shape[1]:]])
    return CASReference(scf.ROHF(mol), n, n, {n/2: 1, n/2 - 1: 3}, mo_coeff=mo, backend=backend)


def compare(r, ref):
    """Largest error of each quantity."""
    e = np.array([st.energy for st in r.states]) + r.shifts
    s = json.loads((DATA / 'qdpt_orca7.json').read_text())
    s = s['ch2' if 'D_cm' in ref else 'h2cn']['energies']
    out = {'energy': abs(e - s - ref['e_corr']).max(),
           'levels': abs(r.levels_cm - ref['levels_cm']).max(),
           'moment': max(abs(r.powder_moment(4., b) - m)
                         for b, m in zip((0., 3.5, 7.), ref['moment_4K'])),
           'chiT': max(abs(t*r.magnetic_response(t).isotropic_cm3_mol - x)
                       for t, x in zip((100., 300.), ref['chiT']))}
    if 'D_cm' in ref:
        out['D'] = abs(r.zfs().D_cm - ref['D_cm'])
        return out
    k = kramers_tensors(r, atoms=[0, 1])
    g = np.array(ref['g_spin']) + ref['g_orbital']
    out['ggT'] = abs(k.g.matrix @ k.g.matrix.T - g @ g.T).max()
    out['A'] = max(abs(np.sort(abs(k.hyperfine[a].values)) - np.sort(
        abs(np.array(ref['A_values'][a]) - ref['A_gauge'][a]))).max() for a in (0, 1))
    return out


def mixed_basis(r, cas):
    """Rotated eigenvectors with the operators of the CASCI roots, which is not consistent.
    The first doublet root has the opposite sign, as in the run of ORCA."""
    sign = np.array([-1 if root == 1 else 1 for root, _, _ in r.labels])
    return replace(r, states=cas.states, transition_dm=cas.transition_dm,
                   vectors=sign[:, None] * r.vectors)


def main(backend='cpu'):
    data = json.loads((DATA / 'cas_magnetic_orca7.json').read_text())
    for name, refs in data.items():
        cas = reference(name, backend)
        for key, ref in refs.items():
            model, options = MODEL[key]
            r = cas.interaction(model, **options)
            err = compare(r, ref)
            if key == 'qd' and 'A' in err:
                err['A, mixed basis'] = compare(mixed_basis(r, cas.cas), ref)['A']
            print(f'{name:5s} {model:11s}', '  '.join(f'{k} {v:.1e}' for k, v in err.items()),
                  flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
