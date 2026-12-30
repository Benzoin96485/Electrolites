"""Set a molecular Libxc density threshold consistently through TD response."""
from contextlib import contextmanager
import ctypes
from uuid import uuid4

import numpy as np
from pyscf.dft import libxc


def _device(ni, code, name, threshold, active):
    """Build private CUDA functions. GPU4PySCF caches its usual objects globally."""
    from gpu4pyscf.dft import libxc as gpu_xc

    if ni.libxc is not gpu_xc or gpu_xc._libxc is None:
        raise NotImplementedError('a CUDA Libxc NumInt is required')
    library = gpu_xc._libxc
    # A local ctypes prototype avoids modifying the common library handle.
    setter = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_double)(
        ('xc_func_set_dens_threshold', library))
    _, components = libxc.parse_xc(code)
    groups = []
    for spin in ('unpolarized', 'polarized'):
        terms = [(gpu_xc.XCfun(i, spin), factor) for i, factor in components]
        for fun, _ in terms:
            if not fun.on_gpu:
                raise NotImplementedError('all components must have device implementations')
            setter(fun.xc_func, threshold)
        groups.append(terms)

    def initialize(xc_code, spin=0):
        if name not in active:
            raise RuntimeError('outside the XC threshold context')
        if xc_code != code or spin not in (0, 1):
            raise ValueError('inconsistent XC code or spin')
        return groups[int(spin)]

    ni._init_xcfuns = initialize
    # Both RKS and UKS evaluate the fourth derivatives with CPU Libxc.
    ni._electrolites_host_xc = name


@contextmanager
def density_threshold(value):
    """Yield a function preparing fresh RKS or UKS references at one threshold.

    Use the returned copy, including all SCF, TD, displaced and derivative
    solves, inside the context. Select CPU or GPU *before* preparation.
    Keep the functional, backend and NumInt fixed on these copies.
    The value is a positive electron density in bohr^-3.

    Example::

        with density_threshold(1.e-11) as prepare:
            mf = prepare(dft.UKS(mol, xc='tpss').to_gpu())
            mf.small_rho_cutoff = 0
            mf.run(conv_tol=1.e-12)
            td = mf.TDA().set(nstates=4).run()
            tensors = utd_response.raman_derivative(td)
    """
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (float, int, np.floating))
            or not np.isfinite(value) or value <= 0):
        raise ValueError('use a finite positive density threshold')
    threshold = float(value)
    names = {}
    active = set()
    opened = True

    def prepare(reference):
        if not opened:
            raise RuntimeError('outside the XC threshold context')
        kinds = {t.__name__ for t in type(reference).__mro__}
        if (not kinds.intersection(('RKS', 'UKS')) or kinds.intersection(('ROKS', 'GKS', 'UDKS', 'DKS'))
                or hasattr(reference, 'cell') or not hasattr(reference, '_numint')):
            raise TypeError('use a molecular RKS or UKS reference')
        if reference.mo_coeff is not None or reference.converged:
            raise ValueError('set the threshold before SCF')
        code = reference.xc
        ni = reference._numint
        if getattr(ni, '_electrolites_threshold_code', None) or code in active:
            raise ValueError('already configured a density threshold')
        if (ni.omega or libxc.rsh_coeff(code)[0] or libxc.is_nlc(code) or reference.do_nlc()
                or libxc.xc_type(code) not in ('LDA', 'GGA', 'MGGA')):
            raise NotImplementedError('use local, semilocal or global hybrid functionals')
        if code not in names:
            name = 'elxc'+uuid4().hex
            omega = (0.,)*len(libxc.parse_xc(code)[1])
            libxc.register_custom_functional_(name, code, omega=omega, density_threshold=threshold)
            names[code] = name
            active.add(name)
        name = names[code]
        mf = reference.copy()
        for attr in ('grids', 'nlcgrids', 'cphf_grids', '_numint'):
            obj = getattr(mf, attr, None)
            if obj is not None:
                setattr(mf, attr, obj.copy())
        mf._numint._electrolites_threshold_code = code
        if ni.libxc is libxc:
            mf.xc = name
        else:
            _device(mf._numint, code, name, threshold, active)
        return mf

    try:
        yield prepare
    finally:
        opened = False
        for name in active:
            libxc.unregister_custom_functional_(name)
        active.clear()
