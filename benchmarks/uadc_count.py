"""Schur counts against determinant spectra and the H2O+ root-window test.

python -m benchmarks.uadc_count
python -m benchmarks.uadc_count --water --gpu
"""
import argparse
from copy import copy
import json
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from pyscf.adc import uadc

from electrolites import radc_triplet, uadc_count
from electrolites._population import host
from . import adc_df, uadc_grad
from .adc_core_valence import WATER, valence
from .radc_triplet import independent as triplets, reference as rhf
from .uadc_cvs import spin_orbital

CORE = ((0,), (0,))
ASYMMETRIC = ((1,), (0, 1))
FROZEN = ((0, 6), (0, 1))


def charged(mf, kind, frozen, core, eri):
    """Two independent explicit spin-orbital spectra, using particle-hole duality for EA."""
    if kind == 'ea':
        mf = copy(mf)
        mf.mo_occ = 1. - np.asarray(mf.mo_occ)
        mf.mo_energy = -np.asarray(mf.mo_energy)
    if core is None:
        core = tuple(np.flatnonzero(n) for n in mf.mo_occ)
    data = spin_orbital(mf, core, frozen, ao_eri=eri, approximate=True)
    labels = []
    for holes, particles in data.configurations:
        a = sum(data.orbitals[i][0] == 0 for i in holes)
        a -= sum(data.orbitals[i][0] == 0 for i in particles)
        assert a in (0, 1)
        labels.append(1-a)
    mask = np.array(labels, dtype=bool)
    np.testing.assert_allclose(data.matrix[np.ix_(mask, ~mask)], 0., atol=1.e-14)
    return [np.linalg.eigvalsh(data.matrix[np.ix_(idx, idx)]) for idx in (~mask, mask)]


def dense(mf, kind, *, core=None, frozen=((), ()), fit=False,
          correlate_core=True, include_double_core=True):
    eri = adc_df.ao_fit(mf.mol) if fit else None
    if kind == 'triplet':
        return [triplets(mf, frozen[0], eri=eri).energy]
    if kind == 'ee':
        return [adc_df.independent(mf, eri, kind, frozen, nroots=None, core=core,
                                   correlate_core=correlate_core,
                                   include_double_core=include_double_core).energy]
    return charged(mf, kind, frozen, core, eri)


def solve(mf, kind, *, gpu=False, core=None, frozen=((), ()), fit=False,
          correlate_core=True, include_double_core=True):
    """Small-space solver. Request just one root and no transition properties."""
    if kind == 'triplet':
        return radc_triplet.solve(mf, frozen=frozen[0], gpu=gpu, compute_properties=False,
                                  auxbasis=adc_df.RI if fit else None)
    if gpu:
        from electrolites import uadc_gpu, uadc_cvs, uadc_xas
        if core is None:
            a = uadc_gpu.UADC(mf, frozen=frozen, method_type=kind)
        elif kind == 'ip':
            a = uadc_cvs.CVSIP(mf, frozen=frozen, core_orbitals=core)
        else:
            a = uadc_xas.CVSEE(mf, frozen=frozen, core_orbitals=core,
                               correlate_core=correlate_core, include_double_core=include_double_core)
    else:
        a = uadc.UADC(mf, frozen=frozen)
        a.method_type = kind
        if core is not None:
            if kind != 'ip' or core != CORE:
                raise ValueError('native PySCF CVS control needs a common occupied prefix')
            a.ncvs = 1
    if fit:
        a.density_fit(auxbasis=adc_df.RI)
    a.compute_properties, a.approx_trans_moments = False, True
    a.kernel(nroots=1)
    return a


def gaps(w, sample=None):
    """Include both outer intervals and interior gaps through the doubles continuum."""
    inner = .5*(w[1:]+w[:-1])[np.diff(w) > 1.e-7]
    if sample is not None and len(inner) > sample:
        inner = inner[np.linspace(0, len(inner)-1, sample, dtype=int)]
    return np.r_[w[0]-.02, inner, w[-1]+.02]


def check(mf, kind, *, gpu=False, sample=None, block_size=1, **options):
    spectra = dense(mf, kind, **options)
    w = np.sort(np.concatenate(spectra))
    cuts = gaps(w, sample)
    a = solve(mf, kind, gpu=gpu, **options)
    a.E = a.U = a._adc_es.E = a._adc_es.U = None
    start = perf_counter()
    report = uadc_count.below(a, cuts, block_size=block_size)
    cost = perf_counter()-start
    np.testing.assert_array_equal(report['count'], np.searchsorted(w, cuts))
    if len(spectra) == 2:
        for label, v in zip(('alpha', 'beta'), spectra):
            np.testing.assert_array_equal(report[label], np.searchsorted(v, cuts))
    return dict(kind=kind, gpu=gpu, options=options, roots=len(w), thresholds=len(cuts),
                min_pole=float(min(report['pole_gap'])), min_schur=float(min(report['schur_gap'])),
                elapsed=cost, workspace_mb=report['workspace_mb'])


def controls(gpu, sample):
    mf = uadc_grad.reference(uadc_grad.radical())[0]
    for fit in (False, True):
        for kind in ('ee', 'ip', 'ea'):
            for frozen in (((), ()), FROZEN):
                yield check(mf, kind, gpu=gpu, sample=sample, frozen=frozen, fit=fit)
        yield check(mf, 'ip', gpu=gpu, sample=sample, core=CORE, fit=fit)
        if gpu:
            yield check(mf, 'ip', gpu=True, sample=sample, core=ASYMMETRIC, fit=fit)
            for both in (False, True):
                for corr in (False, True):
                    yield check(mf, 'ee', gpu=True, sample=sample, core=ASYMMETRIC, fit=fit,
                                correlate_core=corr, include_double_core=both)
        for name in ('water', 'lih', 'ammonia', 'methylene'):
            yield check(rhf(name), 'triplet', gpu=gpu, sample=sample, fit=fit)


def water(gpu=False):
    """Do not supply ARPACK eigenvalues or matched state indices to the counter."""
    mf = scf.UHF(gto.M(atom=WATER, basis='cc-pvdz', spin=1, charge=1, verbose=0))
    mf.run(conv_tol=1.e-13)
    for n in (4, 5, 6):
        a = valence(mf, (0,), gpu=gpu, nroots=n)
        es = a._adc_es
        start = perf_counter()
        report = uadc_count.audit(a)
        cost = perf_counter()-start
        check = uadc_count.below(a, [.54, .55, .56, .57])
        yield dict(gpu=gpu, nroots=n, dimension=len(es.U), energies=host(es.E).tolist(),
                   observed=report['observed'].tolist(), expected=report['expected'].tolist(),
                   complete=report['complete'], count=check['count'].tolist(),
                   threshold=check['threshold'].tolist(), elapsed=cost)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--water', action='store_true')
    p.add_argument('--sample', type=int, help='sample this many interior cuts for small cases')
    args = p.parse_args()
    for row in (water(args.gpu) if args.water else controls(args.gpu, args.sample)):
        print(json.dumps(row, allow_nan=False), flush=True)
