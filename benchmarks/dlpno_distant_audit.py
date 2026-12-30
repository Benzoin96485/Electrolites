"""Check distant DLPNO pairs with crossed H2 and spin-resolved orbital sums.

Run from the source root with python -m benchmarks.dlpno_distant_audit.
All reported energies are in hartree. Cartesian coordinates are in angstrom.
"""
import argparse
import json
import math

import numpy as np
from pyscf import ao2mo, gto, scf
from pyscf.data import elements

from electrolites.dlpno.dipole_tail import orbital_inputs
from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO


WATER = [('O', 0, 0, .117), ('H', 0, .757, -.469), ('H', 0, -.757, -.469)]
AMMONIA = [('N', .3, .2, .116), ('H', .3, 1.139, -.271),
           ('H', 1.113, -.27, -.271), ('H', -.513, -.27, -.271)]
METHYL = [('C', .3, .2, 0), ('H', .3, 1.279, 0), ('H', 1.234, -.3395, 0),
          ('H', -.634, -.3395, 0)]
AMINO = [('N', 0, 0, .14), ('H', 0, .8, -.48), ('H', 0, -.8, -.48)]
CLUSTERS = {'closed': (WATER, AMMONIA, 0),
            'doublet': (WATER, METHYL, 1),
            'triplet': (AMINO, METHYL, 2)}


def geometry(name, distance):
    if name == 'crossed':
        q = distance/math.sqrt(2.)
        return [('H', -.36, 0., 0.), ('H', .36, 0., 0.),
                ('H', q, q-.4, 0.), ('H', q, q+.4, 0.)], 2, 0
    left, right, spin = CLUSTERS[name]
    return left+[(s, x, y, z+distance) for s, x, y, z in right], len(left), spin


def reference(name, distance, basis, uhf=False):
    atoms, _, spin = geometry(name, distance)
    mol = gto.M(atom=atoms, basis=basis, spin=spin, verbose=0)
    driver = scf.UHF if uhf else scf.ROHF if spin else scf.RHF
    mf = driver(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=160)
    if not mf.converged:
        mf = mf.newton().run(mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ,
                             conv_tol=1e-12, conv_tol_grad=1e-8)
    if not mf.converged:
        raise RuntimeError(f'{name} at {distance:g} A did not converge')
    return mf


def semicanonical(mf, nleft):
    """All valence interfragment MP2 doubles, without density fitting.

    Split each spin into its own occupied and virtual spaces. On an ROHF
    determinant the beta virtual block includes the singly occupied MOs.
    Requiring localized occupied eigenvectors keeps the left/right
    decomposition well defined for these unlike, separated fragments.
    """
    mol = mf.mol
    c = np.asarray(mf.mo_coeff)
    if c.ndim == 2:
        c = [c, c]
    dm = np.array([x[:, :n] @ x[:, :n].T for n, x in zip(mol.nelec, c)])
    fock = mf.get_hcore()+scf.UHF(mol).get_veff(mol, dm)
    first = mol.aoslice_by_atom()[nleft-1, 3]
    ncore = elements.chemcore(mol)
    channels = []
    for f, x, n in zip(fock, c, mol.nelec):
        eo, u = np.linalg.eigh(x[:, :n].T @ f @ x[:, :n])
        ev, v = np.linalg.eigh(x[:, n:].T @ f @ x[:, n:])
        occ = x[:, :n] @ u[:, ncore:]
        left = np.einsum('mi,mn,ni->i', occ[:first], mf.get_ovlp()[:first], occ)
        if np.max(np.minimum(abs(left), abs(1-left))) > .001:
            raise ValueError(f'Occupied orbitals mix fragments: {left}')
        channels.append((eo[ncore:], ev, occ, x[:, n:] @ v, left > .5))
    result = np.zeros((2, 2))
    for s, (eo, ea, ci, ca, left) in enumerate(channels):
        for t, (ep, eb, cj, cb, other) in enumerate(channels):
            # i,j on opposite fragments. Reversing the fragments cancels
            # the factor 1/2 in the spin-orbital Coulomb-exchange formula.
            oi, oj = ci[:, left], cj[:, ~other]
            if oi.size == 0 or oj.size == 0:
                continue
            k = ao2mo.general(mol, (oi, ca, oj, cb), compact=False)
            k = k.reshape(oi.shape[1], len(ea), oj.shape[1], len(eb))
            anti = k-k.transpose(0, 3, 2, 1) if s == t else k
            den = (eo[left, None, None, None]+ep[None, None, ~other, None]
                   - ea[None, :, None, None]-eb[None, None, None, :])
            result[s, t] = np.sum(k*anti/den)
    return result


def crossing_data(solver):
    orb = solver.orb
    with solver.mol.with_common_orig((0., 0., 0.)):
        r = solver.mol.intor('int1e_r', comp=3)
    centers, dip, gaps = orbital_inputs(
        solver, dict(s=orb.S, cl=orb.C_lmo, p=orb.C_pao, sp=orb.S_pao,
                     fp=orb.F_pao, fl=orb.F_lmo), r)
    sep = np.linalg.norm(centers[0]-centers[1])
    old = -16/sep**6*np.sum((dip[0].T@dip[1])**2/(gaps[0][:, None]+gaps[1]))
    return dict(doi=solver.doi_ij[0, 1], old_bound=old, bound=solver.dip_b[0, 1],
                oriented=solver.dip_e[0, 1], cutoff=solver.opt['T_CUT_PRE'])


def spectator(distance, symbol='', z=0.):
    """Separate the H2O/NH3 fragment term from those involving a third atom."""
    atoms, nleft, _ = geometry('closed', distance)
    groups = [list(range(nleft)), list(range(nleft, len(atoms)))]
    if symbol:
        groups.append([len(atoms)])
        atoms.append((symbol, 0., 0., z))
    mol = gto.M(atom=atoms, basis='def2-svp', verbose=0, spin=int(symbol == 'H'))
    mf = (scf.ROHF if mol.spin else scf.RHF)(mol).run(
        conv_tol=1e-12, conv_tol_grad=1e-8, max_cycle=160)
    if not mf.converged:
        raise RuntimeError(f'{symbol} at {z:g} A did not converge')
    cls = CPUUDLPNO if mol.spin else CPUDLPNO
    obj = cls(mf, triples=None, pno='normal', verbose=0,
              auxbasis='def2-svp-ri', fragments=groups)
    obj.stop_after = 'mp2'
    obj.kernel()
    return dict(case='spectator', distance=distance, atom=symbol, z=z, scf=mf.e_tot,
                pairs=obj.fragment_plan.pair_terms['dipole'].tolist(), dipole=obj.e['dipole'])


def evaluate(name, distance, basis, *, uhf=False, gpu=False):
    mf = reference(name, distance, basis, uhf)
    _, nleft, spin = geometry(name, distance)
    ref = semicanonical(mf, nleft)
    opts = dict(pno='normal', auxbasis='def2-svp-ri', verbose=0,
                E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-10, MAXITER=150)
    cls = CPUUDLPNO if spin else CPUDLPNO
    kw = {'reference': 'qro'} if uhf else {}
    solver = cls(mf, triples=None, **opts, **kw)
    solver.stop_after = 'mp2'
    solver.kernel()
    screen = ((solver.doi_ij > solver.opt['T_CUT_DO_IJ']) |
              (abs(solver.dip_b) > solver.opt['T_CUT_PRE']))
    mask = np.triu(~screen, 1)
    # Occupation factors are applied to energies, never to screening.
    indexes = np.arange(solver.n)
    single = indexes >= getattr(solver, 'nda', solver.n)
    number = single[:, None].astype(int)+single[None, :].astype(int)
    parts = [float(solver.dip_e[mask & (number == n)].sum()) for n in (0, 1, 2)]
    np.testing.assert_allclose(sum(parts), solver.e['dipole'], rtol=1e-12, atol=1.e-18)
    row = dict(case=name, distance=distance, basis=basis,
               determinant='UHF' if uhf else 'ROHF' if spin else 'RHF',
               local_model='QRO' if uhf else 'ROHF' if spin else 'RHF',
               s2=mf.spin_square()[0], interfragment_mp2=ref.sum(), by_spin=ref.tolist(),
               dipole=solver.e['dipole'], distant=int(mask.sum()), DD_DS_SS=parts,
               old_same_mask=2*np.dot(parts, [1., 2., 4.]))
    if name == 'crossed':
        row.update(crossing_data(solver))
    else:
        c = solver.orb.C_lmo
        end = mf.mol.aoslice_by_atom()[nleft-1, 3]
        pop = np.einsum('mi,mn,ni->i', c[:end], mf.get_ovlp()[:end], c) > .5
        np.testing.assert_array_equal(mask, np.triu(pop[:, None] != pop[None, :], 1))
    if gpu:
        from electrolites.dlpno_mp2 import DLPNO_MP2
        method = DLPNO_MP2(mf, c_lmo=solver.orb.C_lmo, uhf_stability=None, **opts)
        method.kernel()
        g = method.solver
        np.testing.assert_allclose(g.dip_b[mask], solver.dip_b[mask], rtol=1e-7, atol=1.e-14)
        np.testing.assert_allclose(g.e['dipole'], solver.e['dipole'], rtol=1e-7, atol=1.e-14)
        row.update(gpu_dipole=g.e['dipole'], gpu_lmp2_delta=g.e['lmp2']-solver.e['lmp2'])
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=['all', 'crossed', 'spectator', *CLUSTERS], default='all')
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    for name in ['crossed', *CLUSTERS]:
        if args.case not in ('all', name):
            continue
        crossed = name == 'crossed'
        for d in ((5., 6., 7., 8.) if crossed else (10., 14.)):
            for uhf in ((False, True) if name in ('doublet', 'triplet') else (False,)):
                row = evaluate(name, d, 'sto-3g' if crossed else 'def2-svp',
                               uhf=uhf, gpu=args.gpu)
                print(json.dumps(row, allow_nan=False), flush=True)
    if args.case in ('all', 'spectator'):
        for d in (10., 14.):
            for atom, z in [('', 0.), ('H', 45.), ('H', 80.), ('H', -45.), ('He', 45.)]:
                print(json.dumps(spectator(d, atom, z), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
