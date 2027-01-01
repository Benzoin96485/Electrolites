"""Determinants, ambiguous root windows and projected CVS-EE triplet counts.

    python -m benchmarks.adc_ee [--gpu]
    python -m benchmarks.adc_ee --cation [--gpu]
    python -m benchmarks.adc_ee --pyscf
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf import gto, scf

from electrolites import adc_ee, radc_triplet, uadc_count

from . import adc_df, radc_cvs, radc_grad, uadc_grad
from . import radc_triplet as rt
from . import radc_triplet_cvs as rtc
from . import uadc_count as spin


def check(mf, n, frozen, *, gpu=False, fit=False, triplet=False, solver='auto'):
    """Compare whole groups including both spin blocks with a common rotation."""
    adc = adc_ee.solve(mf, n, frozen=frozen, auxbasis=adc_df.RI if fit else None,
                       gpu=gpu, triplet=triplet, solver=solver)
    k = len(adc.E)
    eri = adc_df.ao_fit(mf.mol) if fit else None
    uhf = mf.mo_occ.ndim == 2
    if uhf or triplet:
        if triplet:
            ref = rt.independent(mf, frozen, k, eri)
        else:
            ref = adc_df.independent(mf, eri, 'ee', frozen, nroots=k)
        exact = SimpleNamespace(energy=ref.energy, strength=ref.f, mp2=ref.mp2,
                                x=ref.transition.swapaxes(0, 1))
        td = np.stack([c @ t.swapaxes(1, 2) @ c.T
                       for c, t in zip(adc.mo_coeff, adc.X)], axis=1)
        actual = SimpleNamespace(energy=adc.E, strength=adc.P, mp2=adc.e_corr, x=td)
    else:
        holes = tuple(i for i in np.flatnonzero(mf.mo_occ) if i not in frozen)
        exact = radc_cvs.independent(mf, 'ee', holes, frozen, correlate_core=True,
                                     include_double_core=True, nroots=k, eri=eri)
        actual = radc_cvs.device_result(adc)
    delta = radc_cvs.errors(exact, actual)
    assert adc.rank_check['complete'] and k >= n
    np.testing.assert_allclose(list(delta.values()), 0., atol=2.e-8, rtol=0.)
    return dict(uhf=uhf, triplet=triplet, fit=fit, gpu=gpu, frozen=frozen,
                roots=k, attempts=adc.window_sizes, **delta)


def core_check(mf, core, frozen, *, corr, both, fit, gpu):
    opts = dict(frozen=frozen, correlate_core=corr, include_double_core=both)
    e = rtc.exact(mf, core, fit=fit, **opts).energy
    a = radc_triplet.solve(mf, 2, core_orbitals=core,
                           auxbasis=adc_df.RI if fit else None, gpu=gpu, **opts)
    cuts = spin.gaps(e)
    q = uadc_count.below(a, cuts, block_size=1)
    assert q['triplet'] and q['cvs']
    np.testing.assert_array_equal(q['count'], np.searchsorted(e, cuts))
    return dict(gpu=gpu, core=core, levels=len(e), cuts=len(cuts), fit=fit, **opts)


def controls(gpu):
    for jk in (False, True):
        mf = radc_grad.reference(radc_grad.water(), jk=jk)[0]
        radical = uadc_grad.reference(uadc_grad.radical(), jk=jk)[0]
        for fit in (True, False):
            for frozen in [(), (0, 3)]:
                for triplet in (False, True):
                    yield dict(jk=jk, **check(mf, 4, frozen, gpu=gpu, fit=fit, triplet=triplet))
            for frozen in [((), ()), ((0, 1), ()), ((0, 6), (0, 1))]:
                yield dict(jk=jk, **check(radical, 4, frozen, gpu=gpu, fit=fit))
    for name, k, frozen, triplet in [('lih', 6, (), False), ('ammonia', 2, (0,), True)]:
        yield check(rt.reference(name), k, frozen, gpu=gpu, triplet=triplet)
    mf = rt.reference()
    for core, frozen in [((0,), ()), ((1, 3), (0, 6))]:
        for fit in (True, False):
            for corr in (True, False):
                for both in (True, False):
                    yield core_check(mf, core, frozen, corr=corr, both=both, fit=fit, gpu=gpu)


def cation(gpu):
    mf = scf.UHF(gto.M(atom=spin.WATER, basis='cc-pvdz', charge=1, spin=1, verbose=0))
    mf.run(conv_tol=1.e-13)
    for n in (1, 3, 4, 5, 6):
        a = adc_ee.solve(mf, n, frozen=1, gpu=gpu)
        yield dict(n=n, gpu=gpu, attempts=a.window_sizes, energy=a.E.tolist(),
                   strength=a.P.tolist(), residual=a.residual.max(),
                   ranks=a.rank_check['observed'].tolist())


def native():
    """Probe PySCF's stock EE solver in each small active space, unmodified."""
    from pyscf import __version__
    from pyscf.adc import radc, uadc, uadc_ao2mo

    for label, frozen in [('RHF', (0, 3)), ('UHF', ((0, 1), ())), ('HDF5', ((0, 6), (0, 1)))]:
        if label == 'RHF':
            mf = radc_grad.reference(radc_grad.water())[0]
            parent = radc.RADC(mf, frozen=frozen)
        else:
            mf = uadc_grad.reference(uadc_grad.radical(), jk=label == 'HDF5')[0]
            parent = uadc.UADC(mf, frozen=frozen)
        parent.method_type, parent.compute_properties = 'ee', True
        parent.approx_trans_moments = False
        ours = adc_ee.solve(mf, 4, frozen=frozen)
        info = dict(version=__version__, label=label, frozen=frozen, energy=ours.E.tolist())
        # An explicit conventional transformation on a fitted HF
        # reference keeps the post-SCF Hamiltonian fixed.
        eris = (uadc_ao2mo.transform_integrals_outcore(parent) if label == 'HDF5'
                else parent.transform_integrals())
        info['ovvv'] = list(eris.ovvv.shape)
        try:
            values = parent.kernel(nroots=4, eris=eris)
        except (ValueError, IndexError, RuntimeError) as exc:
            info['error'] = str(exc)
        else:
            info['delta'] = float(abs(values[0]-ours.E).max())
        yield info


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--cation', action='store_true')
    group.add_argument('--pyscf', action='store_true')
    args = parser.parse_args()
    rows = native() if args.pyscf else (cation if args.cation else controls)(args.gpu)
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)
