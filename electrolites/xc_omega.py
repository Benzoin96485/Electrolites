"""The range-separation parameter of a composed functional in GPU4PySCF's
device XC evaluation (fix D16, `docs/M2_DH_MGGA_RSH_GRAD.md`).

A functional written as an xc string with its own range separation, such as
``'0.47*ITYH + 0.53*HF + 0.47*LR_HF(0.3), 0.73*LYP'`` (the DFT part of
wB2PLYP), carries omega twice: in the exact-exchange operator and in the
short-range DFT exchange functional (libxc's ``_omega`` external parameter of
``GGA_X_ITYH``, ``GGA_X_ITYH_PBE``, ``GGA_X_HJS_*``, ...). PySCF sets both.
GPU4PySCF 1.8.1 builds its device libxc functionals without external
parameters (``gpu4pyscf.dft.numint._init_xcfuns``), so the DFT exchange
keeps libxc's default omega (0.2 for ITYH) while K uses the requested one.
The SCF converges to a wrong energy without a warning: 0.24 Eh off for
water with the wB2PLYP string above. Built-in RSH functionals (CAM-B3LYP,
wB97X, LC-BLYP, ...) are not affected: their omega is libxc's default.

``apply()`` wraps ``_init_xcfuns`` so that a device functional with an
``_omega`` parameter gets the omega of the xc string, as PySCF's
``LIBXC_xc_func_set_params`` does on the host. A functional carrying an
explicit component range keeps that value (HSE-3c has two different
ranges for its HJS terms). Functionals evaluated on the
host (no device kernel) already go through PySCF and are left alone.
``apply()`` is idempotent; ``electrolites.fixes`` and
``electrolites.dhdft`` call it.
"""
import ctypes

_applied = []


def _omega_of(xc_code):
    from pyscf.dft import libxc as libxc_cpu
    return float(libxc_cpu.parse_xc(xc_code.upper())[0][2])


def _omega_index(lx, p):
    info = lx.xc_func_get_info(p)
    n = lx.xc_func_info_get_n_ext_params(info)
    for i in range(n):
        if lx.xc_func_info_get_ext_params_name(info, i) == b'_omega':
            return i
    return None


def _set_omega(xcfun, omega):
    """Set libxc's ``_omega`` on one device functional if it has one."""
    from gpu4pyscf.dft import libxc
    # An explicit multi-range parameterization (HSE-3c) uses a full
    # HJS component and a short-range component in the same XC code.
    omega = getattr(xcfun, '_electrolites_fixed_omega', omega)
    lx = libxc._libxc
    p = xcfun.xc_func
    if _omega_index(lx, p) is None:
        return False
    lx.xc_func_set_ext_params_name(p, b'_omega', ctypes.c_double(omega))
    if not hasattr(lx, 'xc_func_get_ext_params_value'):
        xcfun._electrolites_omega = omega
    return True


def _declare_info(lx):
    lx.xc_func_get_info.argtypes = (ctypes.c_void_p,)
    lx.xc_func_get_info.restype = ctypes.c_void_p
    lx.xc_func_info_get_n_ext_params.argtypes = (ctypes.c_void_p,)
    lx.xc_func_info_get_n_ext_params.restype = ctypes.c_int
    lx.xc_func_info_get_ext_params_name.argtypes = (ctypes.c_void_p,
                                                    ctypes.c_int)
    lx.xc_func_info_get_ext_params_name.restype = ctypes.c_char_p


def check_device(ni, xc, spin):
    """Refuse an inconsistent range parameter before a device response.

    A post-SCF calculation cannot repair the orbitals by changing a libxc
    parameter. Inspect the actual device functions for the requested spin.
    Host-only libxc backends delegate parameter handling to PySCF.
    """
    from gpu4pyscf.dft import libxc
    lx = libxc._libxc
    omega = _omega_of(xc)
    if lx is None or not omega:
        return
    _declare_info(lx)
    get = getattr(lx, 'xc_func_get_ext_params_value', None)
    if get is not None:
        get.argtypes = (ctypes.c_void_p, ctypes.c_int)
        get.restype = ctypes.c_double
    for fun, _ in ni._init_xcfuns(xc, spin):
        if not fun.on_gpu:
            continue
        i = _omega_index(lx, fun.xc_func)
        if i is None:
            continue
        # An older libxc may lack the getter. Require evidence on this
        # particular object, since it may predate the process-wide patch.
        value = (getattr(fun, '_electrolites_omega', None)
                 if get is None else get(fun.xc_func, i))
        expected = getattr(fun, '_electrolites_fixed_omega', omega)
        if value is None or not abs(value-expected) < 1e-12:
            raise ValueError(f'device XC omega={value}, expected {expected}. Rebuild the SCF '
                             'with dh_td.reference(mol, model, gpu=True) before solving')


def apply():
    """Patch ``gpu4pyscf.dft.numint._init_xcfuns`` (once)."""
    if _applied:
        return
    from gpu4pyscf.dft import numint, libxc
    lx = libxc._libxc
    if lx is None:
        return
    _declare_info(lx)
    lx.xc_func_set_ext_params_name.argtypes = (ctypes.c_void_p,
                                               ctypes.c_char_p,
                                               ctypes.c_double)
    lx.xc_func_set_ext_params_name.restype = None
    orig = numint._init_xcfuns

    def _init_xcfuns(xc_code, spin):
        xcfuns = orig(xc_code, spin)
        omega = _omega_of(xc_code)
        if omega != 0:
            for xcfun, _ in xcfuns:
                if xcfun.on_gpu:
                    _set_omega(xcfun, omega)
        return xcfuns

    _init_xcfuns.__wrapped__ = orig
    _init_xcfuns._electrolites = True
    numint._init_xcfuns = _init_xcfuns
    _applied.append(orig)
