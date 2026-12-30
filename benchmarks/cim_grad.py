"""Rebuild CIM-MP2 energies at opposite geometries and one-body fields.

    python -m benchmarks.cim_grad --gpu --json /scratch/cim_grad.json

Finite differences always use the host energy driver, never the derivative
code. Compare signed-permutation invariant LMO domains at each displacement.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from scipy.optimize import linear_sum_assignment

from electrolites._cim_pairs import _cholesky
from electrolites.cim import CIM, _S_CUT
from electrolites.dlpno.options import make_options
from electrolites.dlpno.setup import orthocanonicalize

CHAIN = 'He 0 .2 0; He 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2'
WATER = 'O 0 0 0; H 0 .76 .6; H 0 -.81 .57; He .6 2.49 .1'


def cases():
    for integrals in ('ri', 'exact'):
        base = dict(integrals=integrals, virtual_threshold=.03)
        if integrals == 'ri':
            base['auxbasis'] = 'cc-pvdz-ri'
        yield 'chain', CHAIN, 'cc-pvdz', False, dict(base, distance=1.95, distant='average')
        yield 'water-He', WATER, '6-31g', False, dict(base, doi_threshold=.013, distant='dipole')
    yield 'df-water-He', WATER, '6-31g', True, dict(distance=1.95, virtual_threshold=.03,
                                                    distant='dipole', auxbasis='cc-pvdz-ri')


def _scf(mol, df, dm=None, dh=None):
    mf = scf.RHF(mol)
    if df:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if dh is not None:
        core = mf.get_hcore()+dh
        mf.get_hcore = lambda *args: core
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError('unconverged displaced SCF')
    return mf


def _mapping(reference, model):
    s = gto.intor_cross('int1e_ovlp', model.mf.mol, reference.mf.mol)
    overlap = abs(model.orb.C_lmo.T @ s @ reference.orb.C_lmo)
    i, j = linear_sum_assignment(-overlap)
    if np.min(overlap[i, j]) < .98:
        raise RuntimeError('displaced LMOs left the reference basin')
    return j


def _selection(reference, model):
    match = _mapping(reference, model)

    def support(atoms, dipole=False):
        cols = np.flatnonzero(np.isin(model.ao_atom, atoms))
        if len(cols) == len(model.ao_atom) and not dipole:
            return 'virtual'
        ix = np.ix_(cols, cols)
        cut = make_options()['S_CUT'] if dipole else _S_CUT
        x, _ = orthocanonicalize(model.orb.S_pao[ix], model.orb.F_pao[ix], cut)
        return tuple(cols[np.any(x != 0., axis=1)])

    occ, tail, cd = {}, {}, ()
    for x, job in zip(model.clusters, model.jobs(), strict=True):
        for i in x.central:
            occ[match[i]] = (tuple(sorted(match[x.orbitals])), tuple(x.atoms),
                             tuple(job.ao_atoms), support(x.atoms))
    if model.distant == 'dipole':
        cut = make_options()['T_CUT_DO_PRE']
        for i in np.flatnonzero((~model.near).any(axis=1)):
            atoms = np.unique(model.ao_atom[model.doi_virtual[i] > cut])
            tail[match[i]] = tuple(atoms), support(atoms, True)
    if model.integrals == 'exact':
        low, pivots = _cholesky(model.mf.mol)
        cd = tuple(sorted(pivots[:low.shape[1]]))
    return occ, tail, cd


def run(name, atom, basis, fitted, kw, gpu=False):
    mol = gto.M(atom=atom, basis=basis, verbose=0, max_memory=10000)
    mf = _scf(mol, fitted)
    parent = CIM(mf, **kw)
    r = parent.response()
    gradient, density = r.gradient(), r.make_rdm1()
    selected = _selection(parent, parent)
    changes = []
    rng = np.random.default_rng(740)
    xyz = rng.normal(size=(mol.natm, 3))
    xyz /= np.linalg.norm(xyz)
    off = rng.normal(size=density.shape)
    np.fill_diagonal(off, 0.)
    off = .045*(off+off.T)
    axis = 1
    y = mol.intor('int1e_r')[axis]
    nuc = mol.atom_charges() @ mol.atom_coords()[:, axis]

    def energy(label, h):
        m, dh = mol, None
        if label == 'geometry':
            m = mol.set_geom_(mol.atom_coords()+h*xyz, unit='bohr', inplace=False)
        else:
            dh = h*(off if label == 'ao' else y)
        displaced = _scf(m, fitted, mf.make_rdm1(), dh)
        q = CIM(displaced, **kw)
        en = q.kernel().e_tot
        current = _selection(parent, q)
        for key, a, b in zip(('cluster', 'tail', 'cd'), selected, current):
            if a != b:
                changes.append([label, h, key])
        return en-h*nuc if label == 'field' else en

    analytic = dict(geometry=float((gradient*xyz).sum()), ao=float((density*off).sum()),
                    field=-float(r.dip_moment(unit='AU')[axis]))
    residuals = {}
    steps = dict(geometry=[2e-4, 1e-4], ao=[4e-5, 2e-5], field=[2e-5, 1e-5])
    for key, values in steps.items():
        residuals[key] = [(energy(key, h)-energy(key, -h))/(2*h)-analytic[key] for h in values]
    row = dict(name=name, model=kw, basis=basis, fitted_scf=fitted, gradient=gradient.tolist(),
               parent=r.result.e_tot, parts=r.result.parts, changes=changes,
               replay_error=r.diagnostics['replay_error'], ranks=r.diagnostics['virtual_ranks'],
               clusters=len(parent.clusters), trace=float((r.density*mf.get_ovlp()).sum()),
               translation=float(abs(gradient.sum(axis=0)).max()),
               steps=steps, analytic=analytic, fd_minus_analytic=residuals)
    if gpu:
        device = CIM(mf.to_gpu(), **kw).response()
        row['device'] = dict(backend=device.diagnostics['backend'],
                             gradient=float(np.max(abs(device.gradient()-gradient))),
                             density=float(np.max(abs(device.make_rdm1()-density))),
                             replay_error=device.diagnostics['replay_error'])
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--json', type=Path)
    args = p.parse_args()
    rows = []
    for case in cases():
        row = run(*case, gpu=args.gpu)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.json:
        args.json.write_text('[\n'+',\n'.join(json.dumps(row) for row in rows)+'\n]\n')
    if any(r['changes'] for r in rows):
        raise RuntimeError('discrete selection changed, inspect the affected displacements')


if __name__ == '__main__':
    main()
