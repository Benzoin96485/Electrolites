"""Finite-field and determinant controls for the FIC-NEVPT reference response.

    python -m benchmarks.fic_nevpt_relax [--backend gpu]

All field points are solved again on the CPU. Optionally compare the device
density with both the central CPU density and independently rebuilt energies.
"""
import argparse
import json

import numpy as np
from pyscf import fci, gto, mcscf, scf

from benchmarks.fic_nevpt_field import (
    BEH2, H2O, NH2, Determinants, _coefficients, _point, reference,
)
from electrolites.fic_nevpt import fic_nevpt
from electrolites.mrpt2_ref import embed_ci


def external_operator(mc):
    """Nonlocal symmetric perturbation in the AO basis."""
    op = np.random.default_rng(42).normal(size=mc.get_hcore().shape)
    return (op + op.T) / 10


def _vector(mc, root):
    ci = mc.ci[root] if isinstance(mc.ci, (list, tuple)) else mc.ci
    return embed_ci(ci, mc.ncore, mc.ncas, mc.nelecas, mc.ncore + mc.ncas)[0]


def _rhf(mol, h=None, guess=None):
    mf = scf.RHF(mol)
    if h is not None:
        mf.get_hcore = lambda *args: h
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 5e-12
    mf.max_cycle = 100
    mf.diis_space = 12
    mf.kernel(dm0=guess)
    if not mf.converged:
        raise RuntimeError('unconverged field-point RHF')
    return mf


def _casci(mf, ncas, ne, root, h, mo):
    pt = mcscf.CASCI(mf, ncas, ne)
    if mf.mol.spin == 0:
        pt.fcisolver = fci.direct_spin0.FCISolver(mf.mol)
    pt.fcisolver.nroots = root + 1
    pt.fcisolver.conv_tol = 1e-14
    pt.canonicalization = False
    pt.get_hcore = lambda *args: h
    pt.kernel(mo)
    if not np.all(pt.converged):
        raise RuntimeError('unconverged field-point CASCI')
    return pt


def canonical(atom=BEH2, ncas=2, ne=2, root=0):
    """RHF subspaces are selected before any core or virtual canonicalization."""
    mf = _rhf(gto.M(atom=atom, basis='sto-3g', verbose=0))
    return _casci(mf, ncas, ne, root, mf.get_hcore(), mf.mo_coeff)


def _solve(mc, root, h, reference):
    mf, mo = mc._scf, mc.mo_coeff
    if reference == 'rhf':
        mf = _rhf(mc.mol, h, mf.make_rdm1())
        mo = mf.mo_coeff
    pt = _casci(mf, mc.ncas, mc.nelecas, root, h, mo)
    nc = mc.ncore + mc.ncas
    s = mc.mo_coeff[:, :nc].T @ mc._scf.get_ovlp() @ pt.mo_coeff[:, :nc]
    vec = _vector(pt, root)
    ov = fci.addons.overlap(_vector(mc, root), vec, nc, mc.mol.nelec, s=s)
    spin = fci.spin_op.spin_square0(vec, nc, mc.mol.nelec)[0]
    if abs(ov) < .99 or abs(spin - mc.mol.spin * (mc.mol.spin + 2) / 4) > 1e-9:
        raise ArithmeticError(f'root changed at field point (overlap {ov}, spin {spin})')
    return pt, abs(ov)


def _energy(mc, r, contour):
    if contour:
        # Build the determinant basis anew at *each* field, SVD-compress
        # its raw columns, then Fourier-analyze exact complex-coupling solves.
        ref = Determinants(mc, r, thresh=r.thresh)
        values = [_point(ref.h, ref.d, z, r.renormalize)[0] for z in ref.z]
        e = _coefficients(values, ref.radius, r.order)
        e[0] += ref.e0
        return e
    return np.r_[r.e_ref, r.energies[1:]]


def check(mc, operator, *, backend='cpu', contour=False, reference='casci',
          step=2e-4, root=0, **solver):
    r = fic_nevpt(mc, backend=backend, root=root, **solver)
    kwargs = dict(reference=reference, mc=None if reference == 'casci' else mc)
    p = r.properties().relaxed(**kwargs)
    density = p.make_rdm1(ao_repr=True, by_order=True)
    exact = p.one_body(operator, ao_repr=True, by_order=True)
    fixed = r.properties().one_body(operator, ao_repr=True, by_order=True)
    report = dict(order=r.order, reference=reference, normalized=r.renormalize,
                  root=root, frozen=r.nfrozen,
                  rank=r.dimension, thresh=r.thresh, margin=float(p.metric_margin),
                  gap=float(p.casci_gap), step=step, contour=contour,
                  response=float(np.max(abs(exact-fixed))), slope=exact.tolist())
    if backend != 'cpu':
        cpu = fic_nevpt(mc, root=root, **solver)
        other = cpu.properties().relaxed(**kwargs).make_rdm1(ao_repr=True, by_order=True)
        report['device_error'] = float(abs(other-density).max())
    overlaps, slopes = [], []
    for eps in (step, step*.5):
        pair = []
        for delta in (eps, -eps):
            pt, overlap = _solve(mc, root, mc.get_hcore() + delta * operator, reference)
            field = fic_nevpt(pt, root=root, **solver)
            if field.dimension != r.dimension:
                raise ArithmeticError('retained metric rank changed at field point')
            overlaps.append(overlap)
            pair.append(_energy(pt, field, contour))
        slopes.append((pair[0] - pair[1]) / (2*eps))
    slopes.append((4*slopes[1] - slopes[0])/3)
    report['min_overlap'] = float(min(overlaps))
    report['errors'] = abs(np.array(slopes) - exact).max(axis=1).tolist()
    return report


def run(backend):
    mc = reference()
    for norm in (False, True):
        yield 'BeH2', check(mc, external_operator(mc), backend=backend, contour=True,
                            order=7, renormalize=norm, nfrozen=1)
    mc = reference(NH2, 3, 3, spin=1)
    yield 'NH2', check(mc, external_operator(mc), backend=backend,
                       order=3, nfrozen=1)
    mc = reference(H2O, 3, 4, roots=2)
    yield 'water excited', check(mc, external_operator(mc), backend=backend,
                                 order=4, root=1, nfrozen=1)
    mc = reference(H2O, 4, 4)
    for thresh in (1e-4, 1e-6):
        yield 'water rank', check(mc, external_operator(mc), backend=backend,
                                  order=5, nfrozen=2, thresh=thresh, step=1e-4)
    mc = canonical()
    for f, norm in ((0, False), (1, True)):
        yield 'BeH2 RHF', check(mc, external_operator(mc), backend=backend, reference='rhf',
                                order=7, nfrozen=f, renormalize=norm)
    mc = canonical(H2O, 3, 4, root=1)
    yield 'water excited RHF', check(mc, external_operator(mc), backend=backend,
                                     reference='rhf', order=4, nfrozen=1, root=1)
    mc = canonical(H2O, 4, 4)
    yield 'water RHF', check(mc, external_operator(mc), backend=backend,
                             reference='rhf', order=3, nfrozen=2)
    mc = canonical('Li 0 0 0; H 0 0 1.5')
    yield 'LiH RHF', check(mc, external_operator(mc), backend=backend, reference='rhf',
                           order=4, nfrozen=1, renormalize=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    args = parser.parse_args()
    for name, row in run(args.backend):
        print(json.dumps(dict(system=name, backend=args.backend, **row)), flush=True)
