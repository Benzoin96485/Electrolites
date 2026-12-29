"""Spin-resolved ADC(2) controls, including the PySCF 2.13 packed-axis case.

    python -m benchmarks.uadc --axis-only      # CPU reproduction
    python -m benchmarks.uadc                  # CPU and A100 comparison
"""
import argparse
import json
import time
from types import FunctionType, MethodType, SimpleNamespace

import numpy as np
import pyscf
from pyscf import gto, lib, scf
from pyscf.adc import radc_ao2mo, uadc, uadc_amplitudes, uadc_ea, uadc_ee, uadc_ip

NH2 = 'N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45'
CH2 = 'C 0 0 0; H 0 .92 -.54; H .05 -.96 -.61'
KINDS = ('ip', 'ea', 'ee')


def reference(atom=NH2, spin=1, basis='sto-3g'):
    mf = scf.UHF(gto.M(atom=atom, spin=spin, basis=basis, verbose=0)).run(conv_tol=1.e-12)
    if not mf.converged:
        raise RuntimeError('UHF did not converge')
    return mf


def cpu(mf, kind, frozen, approximate=False):
    ref = uadc.UADC(mf, frozen=frozen)
    ref.method_type = kind
    ref.compute_properties = True
    ref.approx_trans_moments = approximate
    ref.conv_tol, ref.tol_residual = 1.e-12, 1.e-9
    return ref


def native(mf, kind, frozen, nroots=3, approximate=False):
    """PySCF solve, refined only for a strict eigenvector comparison."""
    ref = cpu(mf, kind, frozen, approximate)
    ref.if_heri_eris = True
    *_, eris = ref.kernel(nroots=nroots)
    es = ref._adc_es
    sigma, diag = es.gen_matvec(eris=eris)
    # PySCF's default linear-dependence cutoff can stall the last few
    # digits even with a tight residual target. Keep the native equations.
    conv, energy, vectors = lib.linalg_helper.davidson1(
        lambda xs: [sigma(x.copy()) for x in xs], list(es.U.T.copy()), diag,
        nroots=nroots, tol=1.e-13, tol_residual=1.e-10, lindep=1.e-26,
        max_cycle=150, max_space=64, verbose=0)
    if not np.all(conv):
        raise RuntimeError('PySCF refinement failed')
    es.E, es.U = energy, np.asarray(vectors).T.copy()
    es.P, es.X = es.get_properties(nroots)
    if max(np.linalg.norm(sigma(u.copy()) - w*u) for u, w in zip(es.U.T, es.E)) > 1.e-9:
        raise RuntimeError('large CPU residual')
    return ref, sigma


def _unpacked(fn, obj):
    """Private copy accepting a direct four-index block, no global changes."""
    def full(block, n):
        if block.ndim != 4 or block.shape[-2:] != (n, n):
            raise ValueError('expected fully expanded final pair')
        return block

    interface = SimpleNamespace(unpack_eri_1=full)
    ns = dict(fn.__globals__, radc_ao2mo=interface, uadc_ao2mo=interface)
    local = FunctionType(fn.__code__, ns, fn.__name__, fn.__defaults__, fn.__closure__)
    return MethodType(local, obj)


def explicit(mf, kind, frozen, nroots=3):
    """Tiny-system CPU control with explicit AO ERIs and dense diagonalization.

    Bypass only the vectorized unpacking of ovvv in the CPU equations.
    In particular retain the PySCF spin packing of the ISR vectors.
    """
    ref = cpu(mf, kind, frozen)
    eris = ref.transform_integrals()
    aos = mf.mol.intor('int2e', aosym='s1')
    for p, q, name in ((0, 0, 'ovvv'), (1, 1, 'OVVV'), (0, 1, 'ovVV'), (1, 0, 'OVvv')):
        c, d = ref.mo_coeff[p], ref.mo_coeff[q]
        i, j = ref._nocc[p], ref._nocc[q]
        full = np.einsum('pqrs,pi,qj,rk,sl->ijkl', aos, c[:, :i], c[:, i:], d[:, j:],
                         d[:, j:], optimize=True)
        a, b = np.tril_indices(d.shape[1] - j)
        np.testing.assert_allclose(full[:, :, a, b], getattr(eris, name), atol=2.e-12, rtol=0)
        setattr(eris, name, full)
    ref.compute_amplitudes = _unpacked(uadc_amplitudes.compute_amplitudes, ref)
    ref.e_corr, ref.t1, ref.t2 = uadc_amplitudes.compute_amplitudes_energy(ref, eris)
    cls = {'ip': uadc_ip.UADCIP, 'ea': uadc_ea.UADCEA, 'ee': uadc_ee.UADCEE}[kind]
    es = ref._adc_es = cls(ref)
    es.matvec = _unpacked(cls.matvec, es)
    es.get_imds = _unpacked(cls.get_imds, es)
    sigma, diag = es.gen_matvec(eris=eris)
    m = np.column_stack([sigma(v) for v in np.eye(len(diag))])
    np.testing.assert_allclose(m, m.T, atol=1.e-11, rtol=0)
    np.testing.assert_allclose(np.diag(m), diag, atol=1.e-11, rtol=0)
    e, u = np.linalg.eigh(m)
    es.E, es.U = e[:nroots], u[:, :nroots]
    es.P, es.X = es.get_properties(nroots)
    return ref, m


def axis_case(mf):
    """Detect the ambiguous first and last triangular dimension directly."""
    ref = cpu(mf, 'ip', (1, 1))
    packed = ref.transform_integrals().OVvv
    n = ref.nvir_a
    a, b = np.tril_indices(n)
    full = np.empty((*packed.shape[:2], n, n))
    full[:, :, a, b] = full[:, :, b, a] = packed
    i, j = ref._nocc
    ca, cb = ref.mo_coeff
    direct = np.einsum('pqrs,pi,qj,rk,sl->ijkl', mf.mol.intor('int2e', aosym='s1'),
                       cb[:, :j], cb[:, j:], ca[:, i:], ca[:, i:], optimize=True)
    unpacked = radc_ao2mo.unpack_eri_1(packed, n)
    errors = {}
    for kind in KINDS:
        try:
            cpu(mf, kind, (1, 1)).kernel(nroots=3)
        except ValueError as exc:
            errors[kind] = str(exc)
    return dict(pyscf=pyscf.__version__, packed=packed.shape, native=unpacked.shape,
                required=full.shape, direct_error=float(abs(full-direct).max()), errors=errors)


def comparison(ref, gpu, m=None, density=True):
    """One phase per eigenvector, shared by all its spin transition blocks."""
    es = ref._adc_es
    overlap = np.diag(es.U.T @ gpu.U)
    if min(abs(overlap)) < .99:
        raise RuntimeError(f'unmatched reference roots: {overlap}')
    phases = np.sign(overlap)
    ee = es.method_type == 'ee'
    xphase = phases[:, None, None] if ee else phases
    result = dict(mp2=abs(ref.e_corr-gpu.e_corr), energy=abs(es.E-gpu.E).max(),
                  vectors=abs(es.U*phases-gpu.U).max(), strength=abs(es.P-gpu.P).max(),
                  amplitudes=max(abs(x*xphase-y).max() for x, y in zip(es.X, gpu.X)),
                  residual=gpu.residual.max())
    if m is not None:
        image = np.column_stack([m(v.copy()) for v in gpu.U.T]) if callable(m) else m @ gpu.U
        result['cpu_residual'] = np.linalg.norm(image - gpu.U*gpu.E, axis=0).max()
    if density:
        for name in ('make_ref_rdm1', 'make_rdm1'):
            expected = getattr(ref, name)(ao_repr=True)
            actual = getattr(gpu, name)(ao_repr=True)
            result[name] = max(abs(np.asarray(x)-y).max() for x, y in zip(expected, actual))
    return {k: float(v) for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--axis-only', action='store_true')
    args = parser.parse_args()
    nh2 = reference()
    print(json.dumps(axis_case(nh2)))
    if args.axis_only:
        for kind in KINDS:
            ref, mat = explicit(nh2, kind, (1, 1))
            print(kind, mat.shape, ref._adc_es.E, ref._adc_es.P)
        return
    import cupy as cp
    from electrolites.adc_gpu import UADC

    for label, mf, count, use_dense in (
            ('NH2', nh2, 0, False),
            ('NH2 direct OVvv', nh2, 1, True),
            ('CH2 triplet', reference(CH2, 2), 1, False),
            ('NH2 cc-pVDZ', reference(basis='cc-pvdz'), 1, False)):
        for kind in KINDS:
            t = time.perf_counter()
            if use_dense:
                ref, m = explicit(mf, kind, (count, count))
            else:
                ref, m = native(mf, kind, (count, count))
            t_cpu = time.perf_counter()-t
            cp.cuda.get_current_stream().synchronize()
            t = time.perf_counter()
            a = UADC(mf, method_type=kind, frozen=count, compute_properties=True)
            a.conv_tol, a.tol_residual = 1.e-11, 1.e-9
            a.kernel(nroots=3)
            cp.cuda.get_current_stream().synchronize()
            t_gpu = time.perf_counter()-t
            errors = comparison(ref, a, m)
            print(json.dumps(dict(system=label, sector=kind, nconfig=len(a.U),
                                  energy=a.E.tolist(), strength=a.P.tolist(), error=errors,
                                  cpu_seconds=t_cpu, gpu_seconds=t_gpu)), flush=True)


if __name__ == '__main__':
    main()
