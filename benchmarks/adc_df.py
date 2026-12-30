"""Independent CPU controls for the GPU molecular DF-ADC(2) kernels.

    python -m benchmarks.adc_df --cpu-only
    python -m benchmarks.adc_df --fit-shifts
    python -m benchmarks.adc_df

The small-molecule control solves the full Coulomb metric on the CPU and
reconstructs the AO ERI tensor. Slater-Condon EE and spin-orbital IP/EA
then require no library ADC amplitudes, sigma or transition equations.
Larger cases use CPU PySCF ADC with the same dense fitted AO ERIs.
"""
import argparse
import json
from copy import copy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo, df, gto, scf
from pyscf.adc import radc
from scipy.linalg import solve

from .uadc import CH2, KINDS, comparison, native, reference
from .uadc_cvs import spin_orbital
from .uadc_xas import WATER, determinants, device_results, errors

RI = 'cc-pvdz-ri'
JK = 'cc-pvdz-jkfit'
HCO = 'C 0 0 0; O 1.18 0 0; H -.68 .89 0'


def ao_fit(mol, auxbasis=RI):
    """Direct double-precision AO solve T J^-1 T^T. Tiny controls only."""
    aux = df.make_auxmol(mol, auxbasis)
    t = df.incore.aux_e2(mol, aux, aosym='s1').reshape(-1, aux.nao)
    j = aux.intor_symmetric('int2c2e')
    eri = t @ solve(j, t.T, assume_a='pos')
    return eri.reshape((mol.nao,)*4)


def fitted_reference(mf, ao_eri):
    """Same orbital energies and coefficients, replacing only post-SCF ERIs."""
    ref = mf.undo_df() if getattr(mf, 'with_df', None) is not None else copy(mf)
    ref._eri = ao2mo.restore(8, ao_eri, mf.mol.nao)
    return ref


def independent(mf, eri, kind, frozen=((), ()), nroots=3, *, core=None,
                correlate_core=False, include_double_core=False, approximate=False):
    """Neutral excitations, ionization or attachment in an explicit spin basis.

    IP in the particle-hole dual gives EA: normal ordering maps the
    one-body energies to -eps and preserves the real two-body interaction.
    Return the external Dyson rows in the original occupied-first order.
    """
    if kind == 'ea':
        if core is not None:
            raise ValueError('core selection is for EE or IP')
        mf = copy(mf)
        mf.mo_occ = 1. - np.asarray(mf.mo_occ)
        mf.mo_energy = -np.asarray(mf.mo_energy)
    holes = tuple(np.flatnonzero(n) for n in mf.mo_occ)
    if kind == 'ee':
        if core is None:
            core = holes
            correlate_core = include_double_core = True
        return determinants(mf, core, nroots, correlate_core=correlate_core,
                            include_double_core=include_double_core,
                            frozen=frozen, ao_eri=eri)
    data = spin_orbital(mf, holes if core is None else core, frozen, approximate,
                        ao_eri=eri)
    e, u = np.linalg.eigh(data.matrix)
    x = tuple(t @ u[:, :nroots] for t in data.transition)
    if kind == 'ea':
        x = tuple(np.roll(t, -len(set(h)-set(f)), axis=0)
                  for t, h, f in zip(x, holes, frozen))
    return SimpleNamespace(energy=e[:nroots], x=x, mp2=data.mp2,
                           p=sum(np.sum(t*t, axis=0) for t in x))


def transition_error(expected, actual, ee=False):
    """One overall sign per isolated root, shared between both spin channels."""
    def rows(tensor):
        if ee:
            return tensor.reshape(len(tensor), -1)
        return np.vstack(tensor).T

    x, y = rows(expected), rows(actual)
    phase = np.where(np.sum(x*y, axis=1) >= 0., 1., -1.)
    return float(abs(x-phase[:, None]*y).max())


def independent_errors(expected, solver):
    if solver.method_type == 'ee':
        return errors(expected, device_results(solver))
    return dict(mp2=abs(expected.mp2-solver.e_corr),
                energy=float(abs(expected.energy-solver.E).max()),
                strength=float(abs(expected.p-solver.P).max()),
                transition=transition_error(expected.x, solver.X))


def restricted_reference(mf, kind, frozen, nroots=3, approximate=False):
    """CPU in-core RADC, with a tighter final nonsymmetric Davidson solve."""
    ref = radc.RADC(mf, frozen=frozen)
    ref.method_type, ref.if_heri_eris = kind, True
    ref.compute_properties = True
    ref.approx_trans_moments = approximate
    ref.conv_tol, ref.tol_residual = 1.e-12, 1.e-9
    ref.max_cycle, ref.max_space = 150, 64
    *_, eris = ref.kernel(nroots=nroots)
    return refine_restricted(ref, eris, nroots)


def refine_restricted(ref, eris, nroots):
    """Refine PySCF's stored eigenpairs with a tighter linear-dependence cutoff."""
    from pyscf import lib

    es = ref._adc_es
    sigma, diag = es.gen_matvec(eris=eris)
    conv, e, u = lib.linalg_helper.davidson_nosym1(
        lambda xs: [sigma(x.copy()) for x in xs], list(es.U.T.copy()), diag,
        nroots=nroots, tol=1.e-13, tol_residual=1.e-10, lindep=1.e-26,
        max_cycle=150, max_space=64, verbose=0)
    if not np.all(conv):
        raise RuntimeError('CPU RADC refinement failed')
    es.E, es.U = e, np.asarray(u).T.copy()
    es.P, es.X = es.get_properties(nroots)
    return ref, sigma


def restricted_errors(ref, gpu, sigma):
    x, y = ref._adc_es, gpu._adc_es
    residual = max(np.linalg.norm(sigma(u.copy()) - e*u) / np.linalg.norm(u)
                   for u, e in zip(y.U.T, y.E))
    return dict(mp2=abs(ref.e_corr-gpu.e_corr), energy=float(abs(x.E-y.E).max()),
                strength=float(abs(x.P-y.P).max()), cpu_residual=float(residual),
                transition=transition_error(x.X, y.X, ee=x.method_type == 'ee'))


def small_controls():
    """Compare independent spin calculations with PySCF's own CPU DF branch."""
    from .uadc import cpu

    for label, mf, frozen in [('NH2', reference(), ([0], [0])),
                              ('CH2', reference(CH2, 2), ([0], [0, 1, 6]))]:
        eri = ao_fit(mf.mol)
        for kind in KINDS:
            expected = independent(mf, eri, kind, frozen)
            ref = cpu(mf, kind, frozen).density_fit(auxbasis=RI)
            e, _, p, x = ref.kernel(nroots=3)
            if kind == 'ee':
                t = np.stack([c @ z.swapaxes(1, 2) @ c.T for c, z in zip(ref.mo_coeff, x)])
                dx = transition_error(expected.transition.swapaxes(0, 1),
                                      t.swapaxes(0, 1), ee=True)
                strength = expected.f
            else:
                dx = transition_error(expected.x, x)
                strength = expected.p
            yield dict(system=label, sector=kind, reference='independent vs PySCF DF',
                       errors=dict(energy=float(abs(expected.energy-e).max()),
                                   mp2=abs(expected.mp2-ref.e_corr), transition=dx,
                                   strength=float(abs(strength-p).max())))


def fit_shifts():
    """CPU numerical effect of the fit at fixed orbitals, separate from GPU error."""
    water = scf.RHF(gto.M(atom=WATER, basis='cc-pvdz', verbose=0)).run(conv_tol=1.e-13)
    exact = {kind: restricted_reference(water, kind, None)[0] for kind in KINDS}
    for aux in (RI, 'cc-pvtz-ri'):
        host = fitted_reference(water, ao_fit(water.mol, aux))
        for kind in KINDS:
            fitted, _ = restricted_reference(host, kind, None)
            a, b = fitted._adc_es, exact[kind]._adc_es
            yield dict(system='H2O RHF cc-pVDZ', sector=kind, auxiliary=aux,
                       reference='fitted minus conventional',
                       mp2=fitted.e_corr-exact[kind].e_corr,
                       energy=(a.E-b.E).tolist(), strength=(a.P-b.P).tolist())


def device_controls():
    import cupy as cp
    from electrolites.adc_gpu import RADC, UADC
    from electrolites.uadc_cvs import CVSIP
    from electrolites.uadc_xas import CVSEE

    def run(solver):
        solver.density_fit(RI)
        solver.conv_tol, solver.tol_residual = 1.e-12, 1.e-9
        solver.max_cycle, solver.max_space = 150, 64
        cp.cuda.get_current_stream().synchronize()
        t = perf_counter()
        e, u, p, _ = solver.kernel(nroots=3)
        cp.cuda.get_current_stream().synchronize()
        if not bool(solver._adc_es.conv.all()):
            raise RuntimeError('GPU ADC did not converge')
        return dict(seconds=perf_counter()-t, nconfig=len(u), energy=e.tolist(),
                    strength=p.tolist(), mp2=solver.e_corr)

    nh2 = reference()
    eri = ao_fit(nh2.mol)
    for kind in KINDS:
        solver = UADC(nh2, method_type=kind, frozen=1, compute_properties=True)
        expected = independent(nh2, eri, kind, ([0], [0]))
        actual = run(solver)
        yield dict(system='NH2 STO-3G', sector=kind, reference='independent',
                   errors=independent_errors(expected, solver), **actual)
    for cls, kind in ((CVSIP, 'ip'), (CVSEE, 'ee')):
        solver = cls(nh2, ncvs=1)
        expected = independent(nh2, eri, kind, core=([0], [0]))
        actual = run(solver)
        yield dict(system='NH2 STO-3G', sector='cvs-'+kind, reference='independent',
                   errors=independent_errors(expected, solver), **actual)

    water = scf.RHF(gto.M(atom=WATER, basis='cc-pvdz', verbose=0)).run(conv_tol=1.e-13)
    ch2 = scf.UHF(gto.M(atom=CH2, basis='cc-pvdz', spin=2, verbose=0))
    ch2 = ch2.density_fit(auxbasis=JK).run(conv_tol=1.e-12)
    for label, cls, mf, frozen in (
            ('H2O RHF', RADC, water, None),
            ('NH2 UHF', UADC, reference(basis='cc-pvdz'), 1),
            ('CH2 DF-UHF', UADC, ch2, 1),
            ('HCO UHF', UADC, reference(HCO, basis='cc-pvdz'), 2)):
        host = fitted_reference(mf, ao_fit(mf.mol))
        for kind in KINDS:
            if cls is UADC:
                ref, action = native(host, kind, (frozen, frozen))
                compare = comparison
            else:
                ref, action = restricted_reference(host, kind, frozen)
                compare = restricted_errors
            solver = cls(mf, method_type=kind, frozen=frozen, compute_properties=True)
            actual = run(solver)
            yield dict(system=label+' cc-pVDZ', sector=kind, reference='dense AO fit + PySCF',
                       errors=compare(ref, solver, action), **actual)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--cpu-only', action='store_true')
    mode.add_argument('--fit-shifts', action='store_true')
    args = p.parse_args()
    if args.fit_shifts:
        for record in fit_shifts():
            print(json.dumps(record), flush=True)
        return
    for records in ([small_controls] if args.cpu_only else [small_controls, device_controls]):
        for record in records():
            print(json.dumps(record), flush=True)
            if not max(record['errors'].values()) < 2.e-7:
                raise ArithmeticError('ADC benchmark mismatch')


if __name__ == '__main__':
    main()
