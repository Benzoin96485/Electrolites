"""Compare cumulative CVS counts with spin-projected determinants.

    python -m benchmarks.adc_core_count [--gpu]
"""
import argparse
import json

import numpy as np
from pyscf.adc import radc

from electrolites import adc_ops, radc_count, uadc_count
from . import adc_df, radc_cvs, uadc_count as spin, uadc_grad
from electrolites.adc_vibration import _solve


def solver(mf, kind, core, frozen, fit, both, corr, gpu):
    if gpu:
        from electrolites.radc_cvs import CVSIP, CVSEE
        cls = CVSIP if kind == 'ip' else CVSEE
        a = cls(mf, core_orbitals=core, frozen=frozen or None, correlate_core=corr,
                include_double_core=both)
    elif kind == 'ee':
        if corr:
            raise ValueError('CPU neutral core projection uses a valence ground state')
        uhf = mf.mo_occ.ndim == 2
        active = tuple(sorted(core + frozen))
        a = _solve(mf, uhf, (active, active) if uhf else active, 2, 'cpu',
                   adc_df.RI if fit else None, 1.e-8)
        which = (core, core) if uhf else core
        return adc_ops.core_states(a, which, nroots=2, include_double_core=both)
    else:
        a = radc.RADC(mf, frozen=frozen or None)
        if not both or not corr or tuple(np.flatnonzero(a.get_frozen_mask())[:len(core)]) != core:
            raise ValueError('native RHF IP-CVS requires a correlated active prefix')
        a.method_type, a.ncvs = 'ip', len(core)
    if fit:
        a.density_fit(auxbasis=adc_df.RI)
    a.compute_properties, a.approx_trans_moments = False, True
    a.kernel(nroots=1)
    return a


def check(mf, kind, core=(0,), frozen=(), *, fit=False, both=True, corr=False, gpu=False):
    kw = dict(include_double_core=both, correlate_core=corr)
    if mf.mo_occ.ndim == 1:
        eri = adc_df.ao_fit(mf.mol) if fit else None
        w = radc_cvs.independent(mf, kind, core, frozen, nroots=None, eri=eri, **kw).energy
        counter = radc_count
    else:
        w, = spin.dense(mf, kind, core=(core, core), frozen=(frozen, frozen), fit=fit, **kw)
        counter = uadc_count
    cuts = spin.gaps(w)
    a = solver(mf, kind, core, frozen, fit, both, corr, gpu)
    a._adc_es.E = a._adc_es.U = None
    info = counter.below(a, cuts, block_size=1)
    np.testing.assert_array_equal(info['count'], np.searchsorted(w, cuts))
    return dict(kind=kind, spin=mf.mol.spin, levels=len(w), cuts=len(cuts), fit=fit, gpu=gpu,
                core=core, frozen=frozen, min_pole=info['pole_gap'].min(), **kw)


def controls(gpu):
    mf = radc_cvs.reference()
    radical = uadc_grad.reference(uadc_grad.radical())[0]
    for fit in (True, False):
        for kind in ('ip', 'ee'):
            for core, frozen in [((0,), ()), ((1, 2), (0, 6))]:
                flags = [(True, True)] if kind == 'ip' else [(False, True), (False, False)]
                if gpu:
                    flags = [(corr, both) for corr in (True, False) for both in (True, False)]
                for corr, both in flags:
                    yield check(mf, kind, core, frozen, fit=fit, both=both, corr=corr, gpu=gpu)
            if gpu:
                yield check(mf, kind, (1, 3), (0, 6), fit=fit, both=False, gpu=True)
        if not gpu:
            for both in (True, False):
                yield check(radical, 'ee', fit=fit, both=both)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', action='store_true')
    for result in controls(parser.parse_args().gpu):
        print(json.dumps(result))
