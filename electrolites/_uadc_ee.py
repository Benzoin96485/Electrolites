"""Host PySCF R/U-ADC(2) EE and EA matvec with last-axis packed ovvv."""
from types import FunctionType, SimpleNamespace

import numpy as np
from pyscf import lib


def _bound(fn, eris):
    """Handle the ambiguous packed-ovvv case of PySCF 2.13 locally.

    When nocc == nvir*(nvir+1)/2, unpack_eri_1 takes its first-axis
    branch even though these blocks pack the last axis. Bind a last-axis
    unpacker locally to the EE/EA action or amplitude equation.
    """
    packed = [getattr(eris, key, None) for key in ('ovvv', 'OVVV', 'ovVV', 'OVvv')]
    if not any(x is not None and len(x.shape) == 3 and x.shape[0] == x.shape[2]
               for x in packed):
        return fn

    def unpack(x, n):
        if x.shape[-1] != n*(n+1)//2:
            raise ValueError('unexpected ADC virtual pair layout')
        return lib.unpack_tril(np.asarray(x).reshape(-1, x.shape[2])).reshape(*x.shape[:2], n, n)

    namespace = fn.__globals__.copy()
    for name in ('radc_ao2mo', 'uadc_ao2mo'):
        if name in namespace:
            namespace[name] = SimpleNamespace(**{**vars(namespace[name]), 'unpack_eri_1': unpack})
    return FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)


def matvec(es, imds, eris):
    return _bound(es.matvec.__func__, eris)(es, imds, eris)


def amplitudes(adc, eris):
    from pyscf.adc.uadc_amplitudes import compute_amplitudes
    return _bound(compute_amplitudes, eris)(adc, eris)
