"""Geometry and determinant controls for analytic FIC-NEVPT gradients.

    python -m benchmarks.fic_nevpt_nuclear [--backend gpu]

Every displaced energy is computed from a new CPU integral, reference and
FIC calculation. The optional contour check rebuilds the determinant basis.
"""
import argparse
import json

import numpy as np
from pyscf import fci, gto, scf

from benchmarks.fic_nevpt_field import BEH2, H2O, NH2
from benchmarks.fic_nevpt_relax import (
    _casci, _energy, _optimize, _rhf, _vector, canonical, canonical_core, optimized,
)
from electrolites.fic_nevpt import fic_nevpt

# name, atom, ncas, ne, reference, root, nfrozen, order, renormalize, contour
CASES = [
    ('BeH2', BEH2, 2, 2, 'rhf', 0, 1, 7, True, True),
    ('BeH2', BEH2, 2, 2, 'casscf', 0, 1, 6, False, True),
    ('water', H2O, 3, 4, 'rhf', 1, 1, 3, False, False),
    ('NH2', NH2, 3, 3, 'casscf', 0, 1, 4, True, False),
    ('water', H2O, 3, 4, 'casscf', 0, 2, 4, False, False),
    ('BeH2', BEH2, 2, 2, 'rhf', 0, 0, 4, False, False),
    ('BeH2', BEH2, 2, 2, 'casscf', 0, 2, 3, True, False),
]


def displaced(mc, reference, root, displacement):
    """Resolve one geometry in bohr. Verify the many-electron root and spin."""
    coords = mc.mol.atom_coords() + displacement
    mol = mc.mol.set_geom_(coords, unit='Bohr', inplace=False)
    cross = gto.intor_cross('int1e_ovlp', mc.mol, mol)
    if reference == 'rhf':
        mf = _rhf(mol)
        pt = _casci(mf, mc.ncas, mc.nelecas, root, mf.get_hcore(), mf.mo_coeff)
    else:
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        if not mf.converged:
            raise ArithmeticError('SCF failed at displaced geometry')
        # Project the original orbitals only for the initial guess. The
        # converged orbital gradient and active-space eigenvector are solved
        # again at every geometry, including the inactive Fock split.
        s = mol.intor_symmetric('int1e_ovlp')
        u = np.linalg.solve(s, cross.T @ mc.mo_coeff)
        w, v = np.linalg.eigh(u.T @ s @ u)
        mo = u @ (v / np.sqrt(w)) @ v.T
        pt = _optimize(mf, mc.ncas, mc.nelecas, mo, ci=mc.ci)
        if mc.canonicalization:
            canonical_core(pt)
    n = mc.ncore + mc.ncas
    overlap = mc.mo_coeff[:, :n].T @ cross @ pt.mo_coeff[:, :n]
    vector = _vector(pt, root)
    ov = abs(fci.addons.overlap(_vector(mc, root), vector, n, mol.nelec, s=overlap))
    ss = fci.spin_op.spin_square0(vector, n, mol.nelec)[0]
    if ov < .99 or abs(ss - mol.spin * (mol.spin + 2) / 4) > 1e-9:
        raise ArithmeticError(f'root changed at displaced geometry ({ov=}, {ss=})')
    return pt, ov


def difference(mc, reference, r, direction, *, contour=False, root=0, step=.002):
    slopes, overlaps = [], []
    for eps in (step, step/2):
        pair = []
        for delta in (eps, -eps):
            pt, ov = displaced(mc, reference, root, delta * direction)
            field = fic_nevpt(pt, order=r.order, root=root, nfrozen=r.nfrozen,
                              thresh=r.thresh, renormalize=r.renormalize)
            if field.dimension != r.dimension:
                raise ArithmeticError('retained metric rank changed at displaced geometry')
            overlaps.append(ov)
            pair.append(_energy(pt, field, contour))
        slopes.append((pair[0] - pair[1]) / (2*eps))
    slopes.append((4*slopes[1] - slopes[0]) / 3)
    return np.asarray(slopes), min(overlaps)


def check(name, atom, ncas, ne, reference, root, frozen, order, renormalize, contour,
          *, backend='cpu', step=.002):
    mc = (canonical(atom, ncas, ne, root) if reference == 'rhf'
          else optimized(atom, ncas, ne, canonicalize=bool(frozen)))
    options = dict(order=order, renormalize=renormalize, root=root, nfrozen=frozen)
    r = fic_nevpt(mc, **options, backend=backend)
    p = r.properties().relaxed(reference, mc=mc)
    parts = p.nuclear_gradient(by_order=True, components=True)
    g = parts['total']
    direction = np.random.default_rng(431).normal(size=g.shape[1:])
    direction /= np.linalg.norm(direction)
    grad = np.einsum('kax,ax->k', g, direction)
    slopes, ov = difference(mc, reference, r, direction, contour=contour, root=root, step=step)
    report = dict(name=name, reference=reference, **options, contour=contour, step=step,
                  rank=r.dimension, min_overlap=float(ov), margin=float(p.metric_margin),
                  gap=float(p.casci_gap), orbital_gap=float(p.orbital_gap),
                  translation=float(abs(g.sum(1)).max()),
                  torque=float(abs(np.cross(mc.mol.atom_coords(), g).sum(1)).max()),
                  gradient=grad.tolist(), errors=abs(slopes-grad).max(axis=1).tolist(),
                  extrapolation_by_order=(slopes[-1]-grad).tolist())
    if reference == 'casscf':
        report['reference_error'] = float(abs(mc.nuc_grad_method().kernel()-g[0]).max())
    if backend != 'cpu':
        cpu = fic_nevpt(mc, **options).properties().relaxed(reference, mc=mc)
        other = cpu.nuclear_gradient(by_order=True, components=True)
        report['device_error'] = max(float(abs(other[k]-v).max()) for k, v in parts.items())
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    for case in CASES:
        print(json.dumps(check(*case, backend=args.backend)), flush=True)
