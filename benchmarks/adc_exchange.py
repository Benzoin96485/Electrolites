"""Full conventional peroxide EE-ADC(2) on the GPU against packed exact integrals."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import adc_peroxide


def run(cache=None, nroots=9):
    import cupy as cp
    from electrolites.adc_gpu import RADC
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        cache = cache/'center.npz'
    if not 1 <= nroots <= 9:
        raise ValueError('compare one through nine peroxide singlets')
    mf = adc_peroxide.reference(adc_peroxide.molecule(adc_peroxide.CENTER), cache)
    adc = RADC(mf, compute_properties=True)
    adc.conv_tol, adc.tol_residual = 1.e-11, 3.e-8
    adc.max_cycle, adc.max_space = 140, 110
    cp.cuda.get_current_stream().synchronize()
    start = perf_counter()
    adc.kernel(nroots=nroots)
    cp.cuda.get_current_stream().synchronize()
    elapsed = perf_counter()-start
    es = adc._adc_es
    if es.t2[1] is None or not es.conv.all() or not es.guard_converged.all():
        raise RuntimeError('need the full moments and converged singlets')
    target = json.loads(adc_peroxide.DATA.read_text())['conventional']
    reference = np.array(target['spectrum'][:nroots])
    data = adc_peroxide.properties(es, es.X)
    parity = adc_peroxide.States.from_solver(es).parity()
    deviations = abs(reference-data).max(axis=0)
    if not (np.all(deviations < [5.e-7, .001, .001, .001, .001])
            and parity == target['parity'][:nroots]):
        raise ValueError(f'inconsistent spectrum {deviations} {parity}')
    return dict(seconds=elapsed, nao=mf.mol.nao, nroots=nroots, spectrum=data.tolist(),
                parity=parity, max_error=deviations.tolist(), dense_bytes=8*adc._nvir**4,
                residual_max=float(es.residual.max()))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cache', type=Path)
    cli.add_argument('--nroots', type=int, default=9)
    print(json.dumps(run(**vars(cli.parse_args()))))
