"""Host PySCF R/U-ADC(2) neutral matvec with last-axis packed ovvv."""
from types import FunctionType, SimpleNamespace

import numpy as np
from pyscf import lib


def matvec(es, imds, eris):
    """Handle the ambiguous packed-ovvv case of PySCF 2.13 locally.

    When nocc == nvir*(nvir+1)/2, unpack_eri_1 takes its first-axis
    branch even though these EE blocks pack the last axis. Bind a
    last-axis unpacker solely to this private EE matvec in that case.
    """
    packed = [getattr(eris, key, None) for key in ('ovvv', 'OVVV', 'ovVV', 'OVvv')]
    if not any(x is not None and len(x.shape) == 3 and x.shape[0] == x.shape[2]
               for x in packed):
        return es.matvec(imds, eris)

    def unpack(x, n):
        if x.shape[-1] != n*(n+1)//2:
            raise ValueError('unexpected EE virtual pair layout')
        return lib.unpack_tril(np.asarray(x).reshape(-1, x.shape[2])).reshape(*x.shape[:2], n, n)

    fn = es.matvec.__func__
    namespace = fn.__globals__.copy()
    for name in ('radc_ao2mo', 'uadc_ao2mo'):
        if name in namespace:
            namespace[name] = SimpleNamespace(**{**vars(namespace[name]), 'unpack_eri_1': unpack})
    action = FunctionType(fn.__code__, namespace, fn.__name__, fn.__defaults__, fn.__closure__)
    return action(es, imds, eris)
