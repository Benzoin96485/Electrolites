"""Rebuild CIM energies at opposite geometries and one-body fields.

    python -m benchmarks.cim_grad --gpu --json /scratch/cim_grad.json
    python -m benchmarks.cim_grad --unrestricted --gpu --json /scratch/ucim_grad.json
    python -m benchmarks.cim_grad --canonical

Finite differences always use the host energy driver, never the derivative
code. Compare signed-permutation invariant LMO domains at each displacement.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyscf import gto, lib, mp, scf
from scipy.optimize import linear_sum_assignment

from electrolites._cim_pairs import _cholesky
from electrolites.cim import CIM, _S_CUT
from electrolites.dlpno.options import make_options
from electrolites.dlpno.setup import orthocanonicalize
from electrolites.ucim import UCIM

CHAIN = 'He 0 .2 0; He 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2'
WATER = 'O 0 0 0; H 0 .76 .6; H 0 -.81 .57; He .6 2.49 .1'
RADICAL = 'N 0 0 0; H .03 .81 .63; H 0 -.79 .65; He .2 2.6 .3'


def cases():
    for integrals in ('ri', 'exact'):
        base = dict(integrals=integrals, virtual_threshold=.03)
        if integrals == 'ri':
            base['auxbasis'] = 'cc-pvdz-ri'
        yield 'chain', CHAIN, 'cc-pvdz', False, dict(base, distance=1.95, distant='average')
        yield 'water-He', WATER, '6-31g', False, dict(base, doi_threshold=.013, distant='dipole')
    yield 'df-water-He', WATER, '6-31g', True, dict(distance=1.95, virtual_threshold=.03,
                                                    distant='dipole', auxbasis='cc-pvdz-ri')


def u_cases():
    chain = 'He 0 .2 0; H 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2'
    for integrals in ('ri', 'exact'):
        base = dict(integrals=integrals, virtual_threshold=.03)
        if integrals == 'ri':
            base['auxbasis'] = 'cc-pvdz-ri'
        yield 'He-H-He-He', chain, '6-31g', False, dict(base, distance=1.95, distant='average',
                                                        virtual_threshold=.075), 1
        yield 'NH2-He', RADICAL, '6-31g', False, dict(base, distance=1.95, distant='dipole',
                                                     dipole_min_distance=.55), 1
    yield 'DF chain', chain, '6-31g', True, dict(distance=1.95, virtual_threshold=.03,
                                                frozen=(1, 0), distant='average'), 1
    yield 'H3', 'H 0 0 0; H .1 .1 1.4; H 1.8 .1 .3', '6-31g', False, dict(
        integrals='exact', distance=1.95, distant='dipole'), 3


def _scf(mol, df, dm=None, dh=None):
    mf = scf.uhf.UHF(mol) if mol.spin else scf.RHF(mol)
    if df:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if dh is not None:
        core = mf.get_hcore()+dh
        mf.get_hcore = lambda *args: core
    mf.conv_tol, mf.conv_tol_grad = 1e-13, 1e-10
    if mol.spin:
        mf.max_cycle = 240
        if dm is not None:
            mf.diis = False
            mf.conv_tol_grad = 2e-11
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError('unconverged displaced SCF')
    return mf


def _mapping(reference, model):
    s = gto.intor_cross('int1e_ovlp', model.mf.mol, reference.mf.mol)
    if isinstance(model, UCIM):
        from scipy.linalg import block_diag
        overlap = block_diag(*(abs(a.lmo.T @ s @ b.lmo) for a, b in zip(model.orb, reference.orb)))
    else:
        overlap = abs(model.orb.C_lmo.T @ s @ reference.orb.C_lmo)
    i, j = linear_sum_assignment(-overlap)
    if np.min(overlap[i, j]) < .98:
        raise RuntimeError('displaced LMOs left the reference basin')
    return j


def _selection(reference, model):
    match = _mapping(reference, model)

    def support(atoms, dipole=False, spin=None):
        cols = np.flatnonzero(np.isin(model.ao_atom, atoms))
        if len(cols) == len(model.ao_atom) and (spin is not None or not dipole):
            return 'virtual'
        cut = make_options()['S_CUT'] if dipole else _S_CUT
        if spin is None:
            ix = np.ix_(cols, cols)
            x, _ = orthocanonicalize(model.orb.S_pao[ix], model.orb.F_pao[ix], cut)
        else:
            space = model.orb[spin]
            cols = cols[np.any(space.pao[:, cols] != 0., axis=0)]
            if not len(cols):
                return ()
            p = space.pao[:, cols]
            x, _ = orthocanonicalize(p.T @ p, (p.T*space.ev) @ p, cut)
        return tuple(cols[np.any(x != 0., axis=1)])

    occ, tail, cd = {}, {}, ()
    for x, job in zip(model.clusters, model.jobs(), strict=True):
        supports = (tuple(support(x.atoms, spin=z) for z in (0, 1)) if isinstance(model, UCIM)
                    else support(x.atoms))
        for i in x.central:
            occ[match[i]] = (tuple(sorted(match[x.orbitals])), tuple(x.atoms),
                             tuple(job.ao_atoms), supports)
    if model.distant == 'dipole':
        cut = make_options()['T_CUT_DO_PRE']
        for i in np.flatnonzero((~model.near).any(axis=1)):
            atoms = np.unique(model.ao_atom[model.doi_virtual[i] > cut])
            spin = model.spin[i] if isinstance(model, UCIM) else None
            tail[match[i]] = tuple(atoms), support(atoms, True, spin)
    if model.integrals == 'exact':
        low, pivots = _cholesky(model.mf.mol)
        cd = tuple(sorted(pivots[:low.shape[1]]))
    return occ, tail, cd


def run(name, atom, basis, fitted, kw, spin=0, gpu=False):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0, max_memory=10000)
    mf = _scf(mol, fitted)
    cls = UCIM if spin else CIM
    parent = cls(mf, **kw)
    r = parent.response()
    gradient, density = r.gradient(), r.make_rdm1()
    selected = _selection(parent, parent)
    changes = []
    triples = parent.method.endswith('(t)')
    t_values = {}
    rng = np.random.default_rng(740)
    xyz = rng.normal(size=(mol.natm, 3))
    xyz /= np.linalg.norm(xyz)
    off = rng.normal(size=density.shape)
    i = np.arange(mol.nao)
    off[..., i, i] = 0.
    off = .045*(off+off.swapaxes(-2, -1))
    axis = 1
    y = mol.intor('int1e_r')[axis]
    nuc = mol.atom_charges() @ mol.atom_coords()[:, axis]

    def energy(label, h):
        m, dh = mol, None
        if label == 'geometry':
            m = mol.set_geom_(mol.atom_coords()+h*xyz, unit='bohr', inplace=False)
        else:
            dh = h*(off if label == 'ao' else y if label == 'field' else np.stack((y, -y)))
        displaced = _scf(m, fitted, mf.make_rdm1(), dh)
        q = cls(displaced, **kw)
        if 'ccsd' in q.method:
            q.conv_tol = q.conv_tol_normt = 1e-12
        result = q.kernel()
        en = result.e_tot
        if triples:
            t_values[label, h] = result.parts['t']
        current = _selection(parent, q)
        for key, a, b in zip(('cluster', 'tail', 'cd'), selected, current):
            if a != b:
                changes.append([label, h, key])
        return en-h*nuc if label == 'field' else en

    analytic = dict(geometry=float((gradient*xyz).sum()), ao=float((density*off).sum()),
                    field=-float(r.dip_moment(unit='AU')[axis]))
    residuals = {}
    steps = dict(geometry=[2e-4, 1e-4], ao=[4e-5, 2e-5], field=[2e-5, 1e-5])
    if spin:
        analytic['spin'] = float(((density[0]-density[1])*y).sum())
        steps['spin'] = [4e-5, 2e-5]
    for key, values in steps.items():
        residuals[key] = [(energy(key, h)-energy(key, -h))/(2*h)-analytic[key] for h in values]
    row = dict(name=name, model=kw, basis=basis, fitted_scf=fitted, gradient=gradient.tolist(),
               parent=r.result.e_tot, parts=r.result.parts, changes=changes,
               replay_error=r.diagnostics['replay_error'], ranks=r.diagnostics['virtual_ranks'],
               clusters=len(parent.clusters), trace=(r.density*mf.get_ovlp()).sum(axis=(-2, -1)).tolist(),
               translation=float(abs(gradient.sum(axis=0)).max()),
               steps=steps, analytic=analytic, fd_minus_analytic=residuals)
    if 'cc_clusters' in r.diagnostics:
        row['cc_clusters'] = r.diagnostics['cc_clusters']
    if triples:
        singles_doubles = dict(kw, method=parent.method[:-3])
        sd = cls(mf, **singles_doubles).response()
        dt = density-sd.make_rdm1()
        values = dict(geometry=float(((gradient-sd.gradient())*xyz).sum()), ao=float((dt*off).sum()),
                      field=float((dt*y).sum()))
        if spin:
            values['spin'] = float(((dt[0]-dt[1])*y).sum())
        errors = {key: [(t_values[key, h]-t_values[key, -h])/(2*h)-values[key] for h in hs]
                  for key, hs in steps.items()}
        row['triples'] = dict(analytic=values, fd_minus_analytic=errors,
                              replay=r.diagnostics['triples_error'])
    if gpu:
        device = cls(mf.to_gpu(), **kw).response()
        row['device'] = dict(backend=device.diagnostics['backend'],
                             gradient=float(np.max(abs(device.gradient()-gradient))),
                             density=float(np.max(abs(device.make_rdm1()-density))),
                             replay_error=device.diagnostics['replay_error'])
        if 'cc_clusters' in device.diagnostics:
            row['device']['cc_clusters'] = device.diagnostics['cc_clusters']
        if triples:
            row['device']['triples_replay'] = device.diagnostics['triples_error']
    return row


def canonical():
    """Compare independent UMP2 energies and the PySCF response linear solve.

    The temporary instrumentation is confined to this single-process
    benchmark. No changes to PySCF are made in the library.
    """
    import pyscf
    mol = gto.M(atom=RADICAL, basis='6-31g', spin=1, verbose=0)
    mf = _scf(mol, False)
    pt = mp.UMP2(mf, frozen=1).run()
    r = UCIM(mf, integrals='exact', distance=100.).response()
    grad = r.gradient()
    rows = []
    original = lib.krylov

    def solver(aop, b, **kw):
        if cutoff == 'dense':
            matrix = np.eye(b.size)+np.column_stack([aop(x[None]).ravel() for x in np.eye(b.size)])
            x = np.linalg.solve(matrix, b.ravel()).reshape(b.shape)
        else:
            if cutoff is not None:
                kw.update(lindep=cutoff, tol=1e-12)
            x = original(aop, b, **kw)
        row['linear_residual'] = float(abs(aop(x)+x-b).max())
        return x

    for cutoff in (None, 1e-17, 1e-22, 'dense'):
        row = dict(lindep=cutoff)
        with patch.object(lib, 'krylov', solver):
            g = pt.nuc_grad_method().kernel()
        row.update(nitrogen_x=float(g[0, 0]), max_difference=float(abs(grad-g).max()))
        rows.append(row)

    def energy(h):
        xyz = mol.atom_coords()
        xyz[0, 0] += h
        m = mol.set_geom_(xyz, unit='bohr', inplace=False)
        u = _scf(m, False, dm=mf.make_rdm1())
        return mp.UMP2(u, frozen=1).run().e_tot

    steps = [4e-4, 2e-4, 1e-4]
    return dict(pyscf=pyscf.__version__, nitrogen_x=float(grad[0, 0]), response=rows,
                steps=steps, ump2_fd=[(energy(h)-energy(-h))/(2*h) for h in steps])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--unrestricted', action='store_true')
    p.add_argument('--canonical', action='store_true')
    p.add_argument('--json', type=Path)
    args = p.parse_args()
    if args.canonical:
        result = json.dumps(canonical(), indent=2)
        print(result)
        if args.json:
            args.json.write_text(result+'\n')
        return
    rows = []
    for case in u_cases() if args.unrestricted else cases():
        row = run(*case, gpu=args.gpu)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.json:
        args.json.write_text('[\n'+',\n'.join(json.dumps(row) for row in rows)+'\n]\n')
    if any(r['changes'] for r in rows):
        raise RuntimeError('discrete selection changed, inspect the affected displacements')


if __name__ == '__main__':
    main()
