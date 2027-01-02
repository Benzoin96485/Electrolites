"""Trace the open-shell EDA quadrature residual using exported ORCA orbitals.

This module is deliberately independent of the production EDA Fock builders.
Compare the last-point spin assignment with native weights. The correction
is a diagnostic and is never applied to computed or imported data.
"""
from pathlib import Path
import json
import subprocess

import numpy as np

from benchmarks import eda_dh_audit as previous
from benchmarks.eda_dh import BASES, orthogonal


CONFIG = {'MOCoefficients': True, 'BasisSet': True, '1elIntegrals': ['S'],
          'Densities': ['all']}
WEIGHT = {'midpoint': 0., 'simpson': 1./6, 'boole': 7./90}


def export(folder, executable):
    for name in BASES:
        (folder/(name+'.json.conf')).write_text(json.dumps(CONFIG))
        subprocess.run([str(Path(executable).resolve()), name+'.gbw'], cwd=folder,
                       check=True, stdout=subprocess.DEVNULL)


def _density(row):
    d = row['Densities']
    p, r = np.array(d['scfp']), np.array(d.get('scfr', 0.))
    return np.stack((p+r, p-r))*.5


def endpoint(folder, cp):
    """Reconstruct both SCF Fock matrices without any two-electron integrals."""
    items = []
    for base in BASES:
        cfg = json.loads((folder/(base+'.json.conf')).read_text())
        if cfg != CONFIG:
            raise ValueError('unexpected export settings')
        items.append(json.loads((folder/(base+'.json')).read_text())['Molecule'])
    a = items[0]
    final, left, right = map(_density, items)
    overlap = np.asarray(a['S-Matrix'])
    n = len(overlap)
    if cp:
        promolecule = left+right
    else:
        start = left.shape[-1]
        promolecule = np.zeros_like(final)
        promolecule[:, :start, :start] = left
        promolecule[:, start:, start:] = right
    # All controls have two contiguous fragments with positive or zero spin.
    sigma = np.stack([orthogonal(p, overlap) for p in promolecule])
    diff = final-sigma
    mo = a['MolecularOrbitals']
    if mo['EnergyUnit'] != 'Eh' or len(mo['MOs']) not in (n, 2*n):
        raise ValueError('unexpected orbital energies or spin dimension')
    c = np.asarray([v['MOCoefficients'] for v in mo['MOs']]).reshape(-1, n, n)
    eps = np.array([v['OrbitalEnergy'] for v in mo['MOs']]).reshape(-1, n)
    occ = np.array([v['Occupancy'] for v in mo['MOs']]).reshape(-1, n)
    if len(c) == 1:
        occ = np.repeat(occ*.5, 2, axis=0)
    np.testing.assert_allclose(c @ overlap @ c.transpose(0, 2, 1)-np.eye(n), 0., atol=2.e-10)
    np.testing.assert_allclose(c.transpose(0, 2, 1) @ (occ[:, :, None]*c), final,
                               atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(np.einsum('xij,ji->x', diff, overlap), 0., atol=2.e-8)
    # Rows of c are the canonical orbitals. Use the same native AO order
    # for every factor of the trace, including the nonorthogonal metric.
    sc = overlap @ c.transpose(0, 2, 1)
    fock = (sc*eps[:, None, :]) @ sc.transpose(0, 2, 1)
    spin = fock[0]-fock[-1]
    w, u = np.linalg.eigh(overlap)
    root = (u*np.sqrt(w)) @ u.T
    eig, b = np.linalg.eigh(root @ diff[1] @ root)
    b = np.linalg.solve(root, b)
    projected = eig * ((spin @ b)*b).sum(axis=0)
    half = n//2
    pairs = projected[:half]+projected[::-1][:half]
    correction = float(np.einsum('ij,ji', spin, diff[1]))
    np.testing.assert_allclose(pairs.sum(), correction, atol=2.e-9, rtol=0.)
    return dict(beta_as_alpha=correction,
                alpha_as_beta=-float(np.einsum('ij,ji', spin, diff[0])),
                pairs=pairs.tolist(), eigenvalues=eig[::-1][:half].tolist())


def bond_gap(terms):
    return sum(terms.values())-2*terms['interaction']


def compare(weights, endpoints, method):
    """Use the native midpoint as a within-program control for affine HF."""
    from electrolites.eda_nocv import HARTREE2KCAL
    out = {}
    mid = weights['midpoint']
    for rule, v in weights.items():
        spin = endpoints[rule]
        if (not np.isfinite([spin['alpha_as_beta'], spin['beta_as_alpha']]).all()
                or not np.isfinite(spin['pairs']).all()
                or abs(sum(spin['pairs'])-spin['beta_as_alpha']) > 2.e-9):
            raise ValueError('inconsistent projected spin trace')
        gap = bond_gap(v['terms'])
        shift = WEIGHT[rule]*spin['beta_as_alpha']
        item = dict(gap=gap, model=shift, residual=gap-shift,
                    other=gap-WEIGHT[rule]*spin['alpha_as_beta'],
                    change=v['terms']['orbital_ts']-mid['terms']['orbital_ts'])
        if 'beta' in v['pairs']:
            b = np.asarray(v['pairs']['beta'])
            m = np.asarray(mid['pairs']['beta'])
            item['eigenvalue_change'] = abs(b[:, 0]-m[:, 0]).max()
            np.testing.assert_allclose(b[:, 0], spin['eigenvalues'][:len(b)], atol=1.e-8, rtol=0.)
            if method == 'HF':
                # Each individual pair trace also integrates the affine HF
                # Fock matrix exactly. The printed energies have two decimals.
                change = b[:, 1]-m[:, 1]
                pred = HARTREE2KCAL*WEIGHT[rule]*np.array(spin['pairs'][:len(b)])
                item['pair_change'] = abs(change).max()
                item['pair_residual'] = abs(change-pred).max()
                item['alpha_change'] = abs(np.asarray(v['pairs']['alpha'])[:, 1]
                                           - np.asarray(mid['pairs']['alpha'])[:, 1]).max()
        out[rule] = item
    return out


def nh2_inputs(folder):
    for key in previous.OPEN:
        for cases, name in ((previous.HF, 'hf-'+key), (previous.DH, key)):
            path = folder/name
            path.mkdir(parents=True)
            for file, contents in cases[name].inputs().items():
                (path/file).write_text(contents)


def nh2(folder, tool=None):
    """Reuse the previous fixed-density NH2...H2 test including B2PLYP."""
    rows = {}
    for key in previous.OPEN:
        for cases, name in ((previous.HF, 'hf-'+key), (previous.DH, key)):
            path = folder/name
            if tool:
                export(path, tool)
            case = cases[name]
            if (path/'status').read_text().strip() != '0':
                raise ValueError(f'{name}: nonzero status')
            data = previous.audit(path, case)
            spin = endpoint(path, case.cp)
            delta = data['reported']-data['direct']
            shift = spin['beta_as_alpha']*WEIGHT[case.quadrature]
            rows[name] = dict(reported=data['reported'], direct=data['direct'],
                              gap=delta, model=shift, residual=delta-shift)
    return rows
