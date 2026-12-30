"""Finite-field and determinant controls for the FIC-NEVPT reference response.

    python -m benchmarks.fic_nevpt_relax [--backend gpu]

All field points are solved again on the CPU. Optionally compare the device
density with both the central CPU density and independently rebuilt energies.
"""
import argparse
import json

import numpy as np
from pyscf import fci, mcscf

from benchmarks.fic_nevpt_field import (
    H2O, NH2, Determinants, _coefficients, _point, reference,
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


def _solve(mc, root, h):
    pt = mcscf.CASCI(mc._scf, mc.ncas, mc.nelecas)
    if mc.mol.spin == 0:
        pt.fcisolver = fci.direct_spin0.FCISolver(mc.mol)
    pt.fcisolver.nroots = root + 1
    pt.fcisolver.conv_tol = 1e-14
    pt.canonicalization = False
    pt.get_hcore = lambda *args: h
    pt.kernel(mc.mo_coeff)
    if not np.all(pt.converged):
        raise RuntimeError('unconverged field-point CASCI')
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


def check(mc, operator, *, backend='cpu', contour=False,
          step=2e-4, root=0, **solver):
    r = fic_nevpt(mc, backend=backend, root=root, **solver)
    p = r.properties().relaxed()
    density = p.make_rdm1(ao_repr=True, by_order=True)
    exact = p.one_body(operator, ao_repr=True, by_order=True)
    fixed = r.properties().one_body(operator, ao_repr=True, by_order=True)
    report = dict(order=r.order, normalized=r.renormalize, root=root, frozen=r.nfrozen,
                  rank=r.dimension, thresh=r.thresh, margin=float(p.metric_margin),
                  gap=float(p.casci_gap), step=step, contour=contour,
                  response=float(np.max(abs(exact-fixed))), slope=exact.tolist())
    if backend != 'cpu':
        cpu = fic_nevpt(mc, root=root, **solver)
        other = cpu.properties().relaxed().make_rdm1(ao_repr=True, by_order=True)
        report['device_error'] = float(abs(other-density).max())
    overlaps, slopes = [], []
    for eps in (step, step*.5):
        pair = []
        for delta in (eps, -eps):
            pt, overlap = _solve(mc, root, mc.get_hcore() + delta * operator)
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    args = parser.parse_args()
    for name, row in run(args.backend):
        print(json.dumps(dict(system=name, backend=args.backend, **row)), flush=True)
