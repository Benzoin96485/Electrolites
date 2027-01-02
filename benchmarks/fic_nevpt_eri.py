"""Independent two-electron field controls for static FIC-NEVPT derivatives.

Run as `python -m benchmarks.fic_nevpt_eri [--backend gpu]`. Every perturbed
energy is computed using explicit determinants and complex-coupling solves.
No response intermediates, symbolic contractions or production PT amplitudes
are used at displaced points.
"""
import argparse
import json
from copy import copy

import numpy as np
from pyscf import ao2mo, fci

from benchmarks.fic_nevpt_field import (
    H2O,
    NH2,
    _blocks,
    _coefficients,
    _point,
    reference,
)
from benchmarks.fic_nevpt_relax import (
    _casci,
    _optimize,
    _vector,
    canonical,
    canonical_core,
    optimized,
)
from electrolites.fic_nevpt import fic_nevpt
from electrolites.mrpt2_ref import Reference


def operator(mc, shift=False):
    """An eightfold-symmetric AO operator, or the pair identity."""
    if shift:
        return np.einsum('pq,rs->pqrs', mc._scf.get_ovlp(), mc._scf.get_ovlp())
    n = mc.mol.nao
    npair = n * (n+1) // 2
    p = np.random.default_rng(429).normal(size=(npair, npair))
    return ao2mo.restore(1, (p+p.T)/20, n)


def _solve(mc, reference, eri, root):
    mf = copy(mc._scf)
    mf._eri = ao2mo.restore(8, eri, mc.mol.nao)
    mf.direct_scf = False
    mo = mc.mo_coeff
    if reference == 'rhf':
        mf.kernel(dm0=mc._scf.make_rdm1())
        if not mf.converged:
            raise ArithmeticError('unconverged RHF field point')
        mo = mf.mo_coeff
    if reference == 'casscf':
        pt = _optimize(mf, mc.ncas, mc.nelecas, mo, ci=mc.ci)
        if mc.canonicalization:
            canonical_core(pt)
    else:
        pt = _casci(mf, mc.ncas, mc.nelecas, root, mc.get_hcore(), mo)
    no = mc.ncore + mc.ncas
    s = mc.mo_coeff[:, :no].T @ mf.get_ovlp() @ pt.mo_coeff[:, :no]
    overlap = fci.addons.overlap(_vector(mc, root), _vector(pt, root),
                                 no, mc.mol.nelec, s=s)
    if abs(overlap) < .99:
        raise ArithmeticError('field point changed the selected CAS state')
    return pt, abs(overlap)


def _determinant_blocks(mc, eri, r, root, *, external=None):
    """Rebuild frozen shifts, Fock blocks and the metric directly."""
    mo, f = mc.mo_coeff, r.nfrozen
    ci = mc.ci[root] if isinstance(mc.ci, (tuple, list)) else mc.ci
    h = mc.get_hcore()
    ref = Reference(mc.mol, mo, ci, mc.ncore-f, mc.ncas, mc.nelecas, f, h1ao=h)
    h = mo.T @ h @ mo
    g = np.einsum('ip,jq,kr,ls,ijkl->pqrs', mo, mo, mo, mo, eri, optimize=True)
    v = (2 * np.einsum('pqii->pq', g[:, :, :f, :f])
         - np.einsum('piiq->pq', g[:, :f, :f]))
    ref.efrozen = 2 * np.trace((h + .5*v)[:f, :f])
    ref.h1 = (h + v)[f:, f:]
    ref.eri = g[f:, f:, f:, f:]
    ref.fock = (ref.h1 + np.einsum('pqrs,rs->pq', ref.eri, ref.dm1)
                - .5 * np.einsum('prsq,rs->pq', ref.eri, ref.dm1))
    if external is not None:
        ref.fock = external(ref.fock)
    e = np.atleast_1d(mc.e_tot)[root]
    if abs(e - ref.energy_ref()) > 1e-10:
        raise ArithmeticError('recomputed determinant and CASCI field energies disagree')
    columns = []
    for raw in ref.vectors().values():
        if len(raw):
            _, s, vt = np.linalg.svd(raw, full_matrices=False)
            columns.append(vt[s*s > r.thresh])
    basis = np.vstack(columns)
    if len(basis) != r.dimension:
        raise ArithmeticError('retained rank changed under two-body field')
    return _blocks(ref, basis)


def _determinants(mc, eri, r, root):
    e0, h, d = _determinant_blocks(mc, eri, r, root)
    radius = .4
    points = radius * np.exp(2j*np.pi*np.arange(32)/32)
    samples = [_point(h, d, z, r.renormalize)[0] for z in points]
    out = _coefficients(samples, radius, r.order)
    out[0] += e0
    return out


def check(mc, reference='casci', *, backend='cpu', shift=False,
          step=2e-4, root=0, **solver):
    r = fic_nevpt(mc, backend=backend, root=root, **solver)
    props = r.properties().relaxed(reference, mc=None if reference == 'casci' else mc)
    op = operator(mc, shift)
    exact = props.two_body(op, ao_repr=True, by_order=True)
    dm = props.eri_density(ao_repr=True, by_order=True)
    report = dict(order=r.order, reference=reference, normalized=r.renormalize,
                  root=root, frozen=r.nfrozen, rank=r.dimension, step=step,
                  shift=shift, slope=exact.tolist())
    if backend != 'cpu':
        cpu = fic_nevpt(mc, root=root, **solver).properties().relaxed(
            reference, mc=None if reference == 'casci' else mc)
        other = cpu.eri_density(ao_repr=True, by_order=True)
        report['device_error'] = float(abs(other-dm).max())
    base = mc.mol.intor('int2e', aosym='s1')
    central = _determinants(mc, base, r, root)
    report['energy_error'] = float(abs(central-np.r_[r.e_ref, r.energies[1:]]).max())
    slopes, overlaps = [], []
    for eps in (step, step/2):
        pair = []
        for delta in (eps, -eps):
            shifted = base + delta * op
            pt, overlap = _solve(mc, reference, shifted, root)
            overlaps.append(overlap)
            pair.append(_determinants(pt, shifted, r, root))
        slopes.append((pair[0]-pair[1])/(2*eps))
    slopes.append((4*slopes[1]-slopes[0])/3)
    report['min_overlap'] = float(min(overlaps))
    report['errors'] = abs(np.array(slopes)-exact).max(axis=1).tolist()
    report['extrapolation_by_order'] = (slopes[-1] - exact).tolist()
    return report


def run(backend):
    for shift in (True, False):
        yield 'BeH2', check(reference(), shift=shift, nfrozen=1, order=7, backend=backend)
    yield 'water excited', check(reference(H2O, 3, 4, roots=2), root=1, nfrozen=1,
                                 order=4, backend=backend)
    yield 'NH2', check(reference(NH2, 3, 3, spin=1), order=3, nfrozen=1,
                       backend=backend)
    mc = canonical()
    for step in (2e-4, 5e-5):
        yield 'BeH2 RHF', check(mc, 'rhf', order=7, nfrozen=1, step=step,
                                renormalize=True, backend=backend)
    yield 'LiH CASSCF', check(optimized('Li 0 0 0; H 0 0 1.5'), 'casscf',
                              order=4, nfrozen=1, backend=backend)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    args = parser.parse_args()
    for name, record in run(args.backend):
        print(json.dumps(dict(system=name, backend=args.backend, **record)), flush=True)
