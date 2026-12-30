"""Trace the active context's stack and free memory during a half transformation."""
import argparse
import json

import cupy as cp
import numpy as np

from electrolites import fastmp2
from .adc_ops import peroxide


def report(basis):
    from pyscf import scf
    from gpu4pyscf.scf import int4c2e

    mol = peroxide(basis=basis)
    mf = scf.RHF(mol).run(conv_tol=1.e-12, max_cycle=100)
    if not mf.converged:
        raise RuntimeError('peroxide RHF did not converge')
    c = cp.asarray(mf.mo_coeff)
    o, v = cp.split(c, [mol.nelec[0]], axis=1)
    runtime = cp.cuda.runtime
    limit = runtime.cudaLimitStackSize
    initial = runtime.deviceGetLimit(limit)
    original = int4c2e.loop_int4c2e_general

    def stats():
        cp.cuda.get_current_stream().synchronize()
        return dict(stack_bytes=runtime.deviceGetLimit(limit), free_bytes=runtime.memGetInfo()[0],
                    cached_bytes=cp.get_default_memory_pool().free_bytes())

    for label, p, q, r in [('ovvv', v, v, v), ('ovon', v, o, c), ('oonn', o, c, c)]:
        trace = dict(block=label, initial=stats(), nao=mol.nao)

        def instrumented(*args, **kwargs):
            yield from original(*args, **kwargs)
            trace['last_kernel'] = stats()

        try:
            int4c2e.loop_int4c2e_general = instrumented
            t = fastmp2.get_int4c2e_ovpq(mol, o, p, q, r)
            trace['returned'] = stats()
            trace['norm'] = float(cp.linalg.norm(cp.asarray(t)))
            assert np.isfinite(trace['norm']) and runtime.deviceGetLimit(limit) == initial
            del t
        finally:
            int4c2e.loop_int4c2e_general = original
        print(json.dumps(trace), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', default='cc-pvtz')
    report(**vars(parser.parse_args()))
