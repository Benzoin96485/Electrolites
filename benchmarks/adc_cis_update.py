"""Check CIS-guided block Davidson against independent TDA and ADC(2).

python -m benchmarks.adc_cis_update --tiny [--gpu]
python -m benchmarks.adc_cis_update --adcc [--gpu]
python -m benchmarks.adc_cis_update --cation [--gpu]
"""
import argparse
import itertools
import json

import numpy as np
from numpy.testing import assert_allclose

from electrolites import adc_ee
from electrolites import adc_cis_homing
from electrolites._population import host

from . import adc_cis_homing as homing
from . import adc_cis_update_orca as native
from . import adc_df, adc_lanczos
from .adc_ri_control import external, omega


def _error(x):
    return float(np.max(abs(x)))


def tiny(mode, fit, *, gpu=False, corr=False, both=False):
    """Independent AO TDA, every determinant and exact target projections."""
    controls = adc_ee.Davidson(ndav=4, ninit_s=2, use_cis_update=fit, check_each_root=not fit)
    return homing.tiny(mode, fit, gpu=gpu, solver=controls, corr=corr, both=both)


def compare(name, *, gpu=False, adcc=False):
    """Compare different initial sizes, updates, stopping tests and restarts."""
    mf = adc_lanczos.reference(name)
    eri = adc_df.ao_fit(mf.mol)
    cis, vectors = homing.tda(mf, eri, (), False, None)
    reference = (vectors*cis) @ vectors.T
    baseline = adc_ee.solve(mf, 3, auxbasis=adc_df.RI)

    def groups(p):
        return np.array([p[0], p[1]+p[2]]) if name == 'lih' else np.asarray(p)

    if adcc:
        e, p, blocks = external(mf, eri, nroots=5)
        assert e[3]-e[2] > 2.e-6
        assert_allclose(e[:3], baseline.E, rtol=0., atol=1.e-8)
        assert_allclose(groups(p[:3]), groups(baseline.P), rtol=0., atol=1.e-8)
    row = native.archive()[name+'/preset']
    for update, each in itertools.product((True, False), repeat=2):
        options = adc_ee.Davidson(ninit_s=3 if not each else 0, ndav=4 if not each else 40,
                                  use_cis_update=update, check_each_root=each)
        result = adc_ee.solve(mf, 3, gpu=gpu, auxbasis=adc_df.RI, solver=options)
        assert len(result.E) == 3 and result.rank_check['complete']
        assert_allclose(result.E, baseline.E, atol=1.e-9, rtol=0.)
        assert_allclose(groups(result.P), groups(baseline.P), atol=1.e-8, rtol=0.)
        if name == 'lih':
            assert abs(result.E[2]-result.E[1]) < 1.e-10
        test = host(adc_cis_homing._cis_matrix(result, False))
        assert_allclose(reference, test, rtol=0., atol=1.e-9)
        info = dict(result.davidson_history[-1])
        history = info.pop('history')
        out = dict(system=name, **info, first=history[0][1:], energy=_error(baseline.E-result.E),
                   strength=_error(groups(baseline.P)-groups(result.P)), tda=_error(test-reference),
                   native_energy=_error(omega(row)-result.E),
                   native_strength=_error(groups(row['left_right'])-groups(result.P)))
        if adcc:
            out.update(adcc_energy=_error(e[:3]-result.E), adcc_blocks=blocks,
                       adcc_strength=_error(groups(p[:3])-groups(result.P)))
        yield out


def cation(*, gpu=False):
    """Known coordinate-guess omission in the open-shell water cation."""
    mf, es, row = adc_lanczos._cation_reference()
    controls = adc_ee.Davidson(ndav=5, ninit_s=1)
    result = adc_ee.solve(mf, 4, frozen=1, gpu=gpu, solver=controls)
    assert_allclose(result.E, es.E[:4], atol=1.e-9, rtol=0.)
    assert_allclose(result.P, es.P[:4], atol=1.e-8, rtol=0.)
    row.update(energy=result.E.tolist(), info=result.davidson_history,
               ranks=result.rank_check['observed'].tolist(), attempts=result.window_sizes)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--adcc', action='store_true')
    mode.add_argument('--tiny', action='store_true')
    mode.add_argument('--cation', action='store_true')
    args = parser.parse_args()

    def emit(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    if args.tiny:
        for name in ('singlet', 'triplet', 'singlet_core', 'triplet_core', 'radical'):
            for fit in (False, True):
                emit(tiny(name, fit, gpu=args.gpu))
    elif args.cation:
        emit(cation(gpu=args.gpu))
    else:
        if args.adcc:
            import adcc
            adcc.set_n_threads(1)
        for name in adc_lanczos.SYSTEMS:
            for row in compare(name, gpu=args.gpu, adcc=args.adcc):
                emit(row)


if __name__ == '__main__':
    main()
