"""Spin-adapted CVS-EE-ADC(2) checks against determinants and adcc.

    python -m benchmarks.radc_triplet_cvs --determinants
    python -m benchmarks.radc_triplet_cvs --adcc
    python -m benchmarks.radc_triplet_cvs --time
    python -m benchmarks.radc_triplet_grad water --ncvs 1 --roots 3 --all
"""
import argparse
import json
from time import perf_counter

import numpy as np

from electrolites import adc_ops, radc_triplet, uadc_grad
from .adc_core_valence import adcc_errors, determinant_errors
from .adc_df import RI, ao_fit
from .radc_cvs import _highest_weight
from .radc_triplet import _spin_one, external, reference, result
from .uadc_xas import determinants, errors


def exact(mf, core=(0,), *, frozen=(), fit=False, correlate_core=False,
          include_double_core=False):
    """Project explicit determinants onto eigenvalue 2 of S-minus S-plus."""
    return determinants(mf.to_uhf(), (core, core), frozen=(frozen, frozen), nroots=None,
                        spin_basis=_spin_one, ao_eri=ao_fit(mf.mol) if fit else None,
                        correlate_core=correlate_core, include_double_core=include_double_core)


def forbidden(mf, triplet_core):
    """Independent singlet–triplet selection test for either ordering."""
    def sector(orbitals, dets):
        # Orbital 0 is doubly occupied in the entire valence block.
        selected = sum(1 << orbitals.index((s, 0)) for s in (0, 1))
        cvs = {d & selected != selected for d in dets}
        assert len(cvs) == 1
        basis = _spin_one if cvs.pop() == triplet_core else _highest_weight
        return basis(orbitals, dets)

    d = determinants(mf.to_uhf(), ((0,), (0,)), nroots=3, mixed_valence_roots=3,
                     spin_basis=sector, state_pairs=[(i, 3+j) for i in range(3) for j in range(3)])
    return d.state_pairs


def _solve(mf, nroots, gpu, fit, **opts):
    return radc_triplet.solve(mf, nroots, gpu=gpu, auxbasis=RI if fit else None,
                              tol_residual=1.e-9, max_cycle=180, max_space=80, **opts)


def mixed(mf, core=(0,), *, frozen=(), gpu=False, fit=False, both=False, adcc=False, nroots=3):
    valence = _solve(mf, nroots, gpu, fit, frozen=tuple(core)+tuple(frozen))
    cvs = adc_ops.core_states(valence, core, nroots=nroots, include_double_core=both)
    x = adc_ops.core_valence(valence, cvs, 'all', multipoles=True, return_density=True)
    if adcc:
        delta = adcc_errors(mf, x, eri=ao_fit(mf.mol) if fit else None)
    else:
        delta = determinant_errors(mf, x, frozen, fit=fit)
    return cvs, x, delta


def explicit(gpu):
    mf = reference()
    for fit in (False, True):
        for frozen, core in [((), (0,)), ((1, 3), (0,)), ((0, 6), (1,))]:
            for both in (False, True):
                opts = dict(fit=fit, frozen=frozen, include_double_core=both)
                for correlate in (False, True):
                    ref = exact(mf, core, correlate_core=correlate, **opts)
                    solver = _solve(mf, len(ref.energy), gpu, core_orbitals=core,
                                    correlate_core=correlate, **opts)
                    delta = errors(ref, result(solver))
                    yield dict(control='determinants', gpu=gpu, core=core, correlate=correlate,
                               roots=len(solver.E), errors=delta, **opts)
                    if max(delta.values()) > 1.e-7:
                        raise RuntimeError('explicit spin-CVS spectrum mismatch')
                solver, x, delta = mixed(mf, core, frozen=frozen, fit=fit, gpu=gpu, both=both)
                yield dict(control='determinant-lines', gpu=gpu, core=core,
                           pairs=len(x['energy']), errors=delta, **opts)
                if max(delta.values()) > 1.e-7:
                    raise RuntimeError('explicit mixed operator mismatch')


def adcc_controls(gpu):
    for name, basis, nc, nr in [('water', 'sto-3g', 1, 3), ('formaldehyde', 'sto-3g', 2, 3),
                                ('water', 'cc-pvdz', 1, 4)]:
        mf = reference(name, basis)
        for fit in (False, True):
            solver, x, delta = mixed(mf, tuple(range(nc)), gpu=gpu, fit=fit, adcc=True, nroots=nr)
            ref = external(mf, nr, eri=ao_fit(mf.mol) if fit else None, core=nc)
            core = errors(ref, result(solver))
            yield dict(control='adcc', name=name, basis=basis, fit=fit, gpu=gpu, roots=nr,
                       pairs=len(x['energy']), core_errors=core, errors=delta,
                       gap=solver.E.tolist(), f_max=x['f_length'].max(),
                       dark_max=np.max(abs(solver.P)), dimension=solver.triplet_dimension)
            # The two fixed difference densities use different perturbative
            # ground-state subtractions. Retain the raw difference above.
            if max(delta.values()) > 1.e-6 or max(v for k, v in core.items()
                                                  if k != 'difference') > 1.e-7:
                raise RuntimeError('adcc spin-CVS comparison failed')


def timing(mf, gpu, nr):
    def measure(fn):
        def sync():
            if gpu:
                import cupy
                cupy.cuda.get_current_stream().synchronize()
        times = []
        sync()
        for _ in range(4):
            start = perf_counter()
            value = fn()
            sync()
            times.append(perf_counter()-start)
        return value, float(np.median(times[1:]))

    a = _solve(mf, nr, gpu, False, frozen=1)
    b, core = measure(lambda: adc_ops.core_states(a, (0,), nroots=nr))
    x, pairs = measure(lambda: adc_ops.core_valence(a, b, 'all', return_density=True))
    g, grad = measure(lambda: uadc_grad.kernel(b, index=0))
    row = dict(gpu=gpu, basis=mf.mol.basis, nao=mf.mol.nao, dimension=b.triplet_dimension,
               roots=nr, core_s=core, pairs_s=pairs, gradient_s=grad)
    return row, dict(gaps=b.E, f=x['f_length'], gradient=g.gradient, dm=g.dm1)


def timings(bases, gpu, nr):
    for basis in bases:
        mf = reference(basis=basis)
        row, ref = timing(mf, False, nr)
        yield row
        if gpu:
            row, values = timing(mf, True, nr)
            delta = {k: float(np.max(abs(x-ref[k]))) for k, x in values.items()}
            yield dict(row, errors=delta)
            if max(delta.values()) > 1.e-6:
                raise RuntimeError('CPU and GPU timing cases disagree')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--determinants', action='store_true')
    group.add_argument('--adcc', action='store_true')
    group.add_argument('--time', action='store_true')
    p.add_argument('--cpu-only', action='store_true')
    p.add_argument('--basis', nargs='+', default=['sto-3g', 'cc-pvdz'])
    p.add_argument('--nroots', type=int, default=4)
    args = p.parse_args()
    if args.time:
        for row in timings(args.basis, not args.cpu_only, args.nroots):
            print(json.dumps(row), flush=True)
    else:
        for gpu in ([False] if args.cpu_only else [False, True]):
            for row in (adcc_controls(gpu) if args.adcc else explicit(gpu)):
                print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
