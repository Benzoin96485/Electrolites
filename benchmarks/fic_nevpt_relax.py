"""Finite-field and determinant controls for the FIC-NEVPT reference response.

    python -m benchmarks.fic_nevpt_relax [--backend gpu]

All field points are solved again on the CPU. Optionally compare the device
density with both the central CPU density and independently rebuilt energies.
"""
import argparse
import json
from copy import copy
from math import comb

import numpy as np
from pyscf import fci, gto, mcscf, scf
from scipy import linalg, optimize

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


class _FullCI(fci.direct_spin1.FCISolver):
    """Small benchmark solver. Always diagonalize, including warm starts."""
    def kernel(self, h1e, eri, norb, nelec, ci0=None, *, ecore=0, **kwargs):
        dims = tuple(comb(norb, count) for count in nelec)
        addr, matrix = self.pspace(h1e, eri, norb, nelec, np=np.prod(dims))
        energy, vec = np.linalg.eigh(matrix)
        for w, v in zip(energy, vec[np.argsort(addr)].T):
            state = v.reshape(dims)
            ss = fci.spin_op.spin_square0(state, norb, nelec)[0]
            if abs(ss - self.mol.spin * (self.mol.spin+2) / 4) < 1e-9:
                self.converged = True
                return w + ecore, state
        raise ArithmeticError('no pure benchmark root of the requested spin')


def _optimize(mf, ncas, ne, mo, h=None, ci=None, *, full_ci=True):
    """PySCF CASSCF, then polish its orbital gradient independently."""
    eri = mf._eri
    mf = copy(mf)
    mf._eri = eri
    if h is not None:
        mf.get_hcore = lambda *args: h
    mc = mcscf.CASSCF(mf, ncas, ne)
    if full_ci:
        mc.fcisolver = _FullCI(mf.mol)
    elif not mf.mol.spin:
        mc.fcisolver = fci.direct_spin0.FCISolver(mf.mol)
    mc.fcisolver.conv_tol = 1e-14
    mc.canonicalization = False
    mc.conv_tol = 1e-10
    mc.conv_tol_grad = 1e-6
    mc.max_cycle_macro = 100
    mc.max_cycle_micro = 8
    mc.ah_conv_tol = 1e-14
    mc.ah_lindep = 1e-20
    mc.ah_start_tol = 1e-6
    mc.ah_max_cycle = 100
    mc.kernel(mo, ci)
    if not mc.converged:
        raise RuntimeError('unconverged CASSCF reference')

    # Field differences of the nonvariational correlation energy amplify
    # the residual orbital error. Work only with PySCF gradient evaluations
    # here, independently of the analytic response and its Hessian.
    def rotate(v):
        return mc.mo_coeff @ linalg.expm(mc.unpack_uniq_var(v))

    x0 = np.zeros_like(mc.get_grad())
    result = optimize.root(lambda v: mc.get_grad(rotate(v)), x0,
                           options=dict(eps=1e-12, maxfev=100))
    if np.linalg.norm(result.x) > .001 or np.max(abs(result.fun)) > 1e-11:
        raise ArithmeticError('independent CASSCF stationarity refinement failed')
    mc.mo_coeff = rotate(result.x)
    mc.e_tot, mc.e_cas, mc.ci = mc.casci(mc.mo_coeff, mc.ci)
    if np.max(abs(mc.get_grad())) > 1e-11:
        raise ArithmeticError('nonstationary CASSCF field point')
    return mc


def canonical_core(mc):
    """Resolve the inactive gauge with the final selected-state Fock matrix."""
    mc.mo_coeff, mc.ci, mc.mo_energy = mc.canonicalize(sort=True, cas_natorb=False)
    mc.canonicalization = True
    return mc


def optimized(atom=BEH2, ncas=2, ne=2, *, canonicalize=False):
    mf = scf.RHF(gto.M(atom=atom, basis='sto-3g', spin=ne % 2, verbose=0))
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('unconverged initial Hartree-Fock reference')
    mc = _optimize(mf, ncas, ne, mf.mo_coeff)
    return canonical_core(mc) if canonicalize else mc


def solver_control():
    """Diagnosis only. The displaced energies in run() use the full spin check."""
    for atom, ncas, ne in [('Li 0 0 0; H 0 0 1.5', 2, 2), (BEH2, 2, 2), (NH2, 3, 3)]:
        m = gto.M(atom=atom, basis='sto-3g', spin=ne % 2, verbose=0)
        mf = scf.RHF(m).run(conv_tol=1e-12)
        initial = _optimize(mf, ncas, ne, mf.mo_coeff, full_ci=False)
        for eps in (0., 1e-4, -1e-4):
            h = initial.get_hcore() + eps * external_operator(initial)
            mc = (_optimize(mf, ncas, ne, initial.mo_coeff, h, initial.ci, full_ci=False)
                  if eps else copy(initial))
            h1, _ = mc.get_h1eff()
            addr, h = fci.direct_spin1.pspace(h1, mc.get_h2eff(), ncas, mc.nelecas,
                                             np=mc.ci.size)
            c = mc.ci.ravel()[addr]
            ss = fci.spin_op.spin_square0(mc.ci, ncas, mc.nelecas)[0]
            norm = np.linalg.norm(h @ c - (c @ h @ c)*c)
            grad = abs(mc.get_grad()).max()
            mc.fcisolver = _FullCI(m)
            yield atom, dict(field=eps, spin=float(ss), ci_residual=float(norm),
                             warm_gradient=float(grad), resolved_gradient=float(abs(mc.get_grad()).max()))


def _solve(mc, root, h, reference):
    mf, mo = mc._scf, mc.mo_coeff
    if reference == 'rhf':
        mf = _rhf(mc.mol, h, mf.make_rdm1())
        mo = mf.mo_coeff
    if reference == 'casscf':
        pt = _optimize(mf, mc.ncas, mc.nelecas, mo, h, mc.ci)
        if mc.canonicalization:
            canonical_core(pt)
    else:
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
    if p.orbital_gap is not None:
        report['orbital_gap'] = float(p.orbital_gap)
    if reference == 'casscf':
        report['spin_square'] = float(fci.spin_op.spin_square0(mc.ci, mc.ncas, mc.nelecas)[0])
        report['orbital_residual'] = float(np.max(abs(mc.get_grad())))
        if 0 < r.nfrozen < mc.ncore:
            e = mc.mo_energy
            report['split_gap'] = float(abs(e[:r.nfrozen, None] - e[r.nfrozen:mc.ncore]).min())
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
    report['extrapolation_by_order'] = (slopes[-1] - exact).tolist()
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
    for atom, ncas, ne, order, norm, frozen in [
        (BEH2, 2, 2, 7, False, 0),
        ('Li 0 0 0; H 0 0 1.5', 2, 2, 4, True, 1),
        (H2O, 3, 4, 4, False, 0),
        (NH2, 3, 3, 3, False, 0),
    ]:
        mc = optimized(atom, ncas, ne)
        yield atom, check(mc, external_operator(mc), backend=backend, reference='casscf',
                          order=order, nfrozen=frozen, renormalize=norm)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--solver-control', action='store_true')
    args = parser.parse_args()
    for name, row in (solver_control() if args.solver_control else run(args.backend)):
        print(json.dumps(dict(system=name, backend='cpu' if args.solver_control else args.backend,
                              **row)), flush=True)
