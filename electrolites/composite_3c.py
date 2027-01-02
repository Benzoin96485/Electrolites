"""HF-3c, PBEh-3c, HSE-3c and B3LYP-3c energies and derivatives.

A "3c" method is a mean-field calculation in a fixed small basis set plus
atom-pairwise corrections that depend on the geometry only:

    E = E_SCF/basis + E_D3(BJ) + E_gCP (+ E_SRB, HF-3c only)

    from electrolites.composite_3c import composite
    mf = composite(mol, 'PBEh-3c').run()             # PySCF
    mf = composite(mol, 'HF-3c', gpu=True).run()     # GPU4PySCF
    mf.components_3c()                               # SCF, D3, gCP, SRB
    mf.nuc_grad_method().kernel()
    mf.Hessian().kernel()
    mf.Hessian().set(grid_response=True).kernel()  # moving KS quadrature

``composite`` replaces the basis set of ``mol``. The default MINIX polarization
may be overridden with ``polarization``, and ``basis`` can supply complete shells.
The result is an ordinary
RHF/UHF/RKS/UKS object, so scanners, geometry optimizers and thermochemistry
work as usual. D3, gCP and SRB are evaluated on the CPU with the s-dftd3
library of ``pyscf-dispersion``. The equations, the source of every
parameter and the supported elements are in ``docs/M6_COMPOSITE_3C.md``
and ``docs/M6_HSE_3C.md``.
"""
import ctypes
import json
from contextlib import contextmanager
from copy import deepcopy
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path
from threading import Lock

import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.data import elements
from pyscf.dft import libxc

from . import _gcp_overlap as _sto

# s6, s8, s9, a1, a2 of D3(BJ), and the (method, basis) names of gCP in
# s-dftd3. For HF-3c the name 'hf3c' includes SRB and ('hf', 'minix') does not.
_METHODS = {
    'hf3c': dict(name='HF-3c', xc=None, basis='minix',
                 d3=(1., .8777, 0., .4171, 2.9149), gcp=('hf', 'minix')),
    'pbeh3c': dict(name='PBEh-3c', xc='PBEH3C', basis='def2-msvp',
                   d3=(1., 0., 1., .4860, 4.5), gcp=('pbeh3c', None)),
    # The library's hse3c level differs from Table S1. Only borrow
    # atom factors and damping from pbeh3c, see _counterpoise.
    'hse3c': dict(name='HSE-3c', xc='HSE3C', basis='def2-msvp',
                  d3=(1., 0., 1., .44110, 4.51820), gcp=('pbeh3c', None)),
    'b3lyp3c': dict(name='B3LYP-3c', xc='B3LYP5', basis='def2-msvp',
                    d3=(1., 1.9889, 1., .3981, 4.4211), gcp=('dft', 'sv(p)')),
}

# Brandenburg, Caldeweyher and Grimme, DOI 10.1039/C6CP01697A, Table S1.
# HJS Eq. (42) uses six numerator powers (2:7) and nine denominator
# powers (1:9). The leading 1 in the denominator is implicit in Libxc.
_HJS = (.0000008986, .0822661747, -.1405847975, .1488803147, -.1058446440,
        .0497445704, 8.2051102554, -13.1479358747, 11.7388225392,
        -4.6420352940, 1.5681751604, -.6467545549, .4096383705,
        -.0591716296, .0274713086)
_PBE_C = (.03, (1 - np.log(2)) / np.pi**2, 1.)  # beta, gamma, B

# name: (functional with the default parameters, external parameters by libxc id)
_XC = {
    'PBEH3C': ('0.42*HF + 0.58*GGA_X_PBE, GGA_C_PBE',
               {101: (1.0245, 10. / 81), 130: _PBE_C}),
    # 525 and 526 use the identical HJS kernel. Separate IDs keep the
    # full and short-range copies distinct when PySCF combines terms.
    'HSE3C': ('0.42*SR_HF(0.11) + 525 - 0.42*526, 130',
              {525: (*_HJS, 0.), 526: (*_HJS, .11), 130: _PBE_C}),
}

# Uncontracted polarization exponents from the Bonn group's MINIX file.
# https://www.chemie.uni-bonn.de/grimme/de/software/hf-3c/minix.txt
_MINIX_P = {3: .10, 4: .25, 11: .05, 12: .20}


def _spec(method):
    key = str(method).lower().replace('-', '').replace('_', '')
    if key not in _METHODS:
        names = ', '.join(s['name'] for s in _METHODS.values())
        raise ValueError(f'unknown composite method {method!r}; use {names}')
    return _METHODS[key]


# ---------------------------------------------------------------- functionals

def _hse_range(xc, objects, spin):
    # The short-range HF term has an explicit range. Parsing the
    # registered name loses this distinction in PySCF 2.13 and tries
    # to infer a single CAM range from two different HJS components.
    xc.rsh_coeff = (.11, 0., .42)


_functional_lock = Lock()


def _register_functionals(name):
    """Register only the requested functional on PySCF's Libxc interface."""
    if name not in _XC:
        return
    code, params = _XC[name]
    with _functional_lock:
        if name in libxc.XC_ALIAS:
            if name == 'HSE3C' and libxc.XC_ALIAS[name] != code:
                raise RuntimeError('conflicting PySCF HSE3C functional')
            return
        if not hasattr(libxc, 'register_custom_functional_'):
            raise NotImplementedError('custom 3c functionals require PySCF with '
                                      'Libxc external parameters (tested with 2.13)')
        kwargs = {'callback': _hse_range} if name == 'HSE3C' else {}
        libxc.register_custom_functional_(name, code, ext_params=params, **kwargs)
        # parse_xc finds the hybrid coefficients through the alias.
        libxc.XC_ALIAS[name] = code


def _register_device_functionals():
    """Set the same external parameters on GPU4PySCF's device functionals."""
    from gpu4pyscf.dft import libxc as gxc, numint
    orig = numint._init_xcfuns
    wrapped = orig
    while wrapped is not None:
        if getattr(wrapped, '_composite_3c', False):
            return
        wrapped = getattr(wrapped, '__wrapped__', None)
    if gxc._libxc is None:
        raise NotImplementedError('custom 3c functionals require GPU Libxc')
    setter = gxc._libxc.xc_func_set_ext_params
    setter.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_double))
    setter.restype = None

    def _init_xcfuns(xc_code, spin):
        xcfuns = orig(xc_code, spin)
        name = str(xc_code).upper()
        custom = _XC.get(name)
        if custom:
            if name == 'HSE3C':
                from .xc_omega import _declare_info
                _declare_info(gxc._libxc)
            for xcfun, _ in xcfuns:
                values = custom[1].get(int(xcfun.func_id))
                if name == 'HSE3C':
                    if not xcfun.on_gpu or values is None:
                        raise NotImplementedError('HSE-3c requires device HJS and PBE correlation')
                    info = gxc._libxc.xc_func_get_info(xcfun.xc_func)
                    if gxc._libxc.xc_func_info_get_n_ext_params(info) != len(values):
                        raise RuntimeError('unexpected HSE-3c Libxc parameter count on device')
                    if xcfun.func_id in (525, 526):
                        xcfun._electrolites_fixed_omega = values[-1]
                        if not hasattr(gxc._libxc, 'xc_func_get_ext_params_value'):
                            xcfun._electrolites_omega = values[-1]
                if values is not None and xcfun.on_gpu:
                    setter(xcfun.xc_func,
                           (ctypes.c_double * len(values))(*values))
        return xcfuns

    _init_xcfuns.__wrapped__ = orig
    _init_xcfuns._composite_3c = True
    numint._init_xcfuns = _init_xcfuns


# ----------------------------------------------------------------- basis sets

@lru_cache(1)
def _tables():
    path = Path(__file__).parent / 'data' / 'basis_3c.json'
    return json.loads(path.read_text())


def _shells(name, z):
    return [[am, *([e, c] for e, c in prims)]
            for am, prims in _tables()['sets'][name][str(z)]]


def _minix(z, exponent):
    if z <= 18:
        shells = _shells('Scaled MINI', z)
        if z in _MINIX_P:
            p = _MINIX_P[z] if exponent is None else exponent
            shells.append([1, [float(p), 1.]])
        elif z > 12:
            shells += [s for s in _shells('def2-SV(P)', z) if s[0] == 2]
        return shells
    if z <= 30:
        return _shells('Ahlrichs VDZ', z)
    return _shells('Ahlrichs pVDZ' if z <= 36 else 'def2-SVP', z)


def _msvp(z):
    if z > 36 or 21 <= z <= 30:
        return _shells('def2-SVP', z)
    shells = _shells('def2-SV(P)', z)
    if z == 1:      # exponents scaled by 1.2**2
        shells = [[am, *([e * 1.44, c] for e, c in prims)]
                  for am, *prims in shells]
    elif z == 2:
        shells = [s for s in shells if s[0] == 0]
    elif 5 <= z <= 10:
        d = [[2, [.8, 1.]]] if 6 <= z <= 9 else [s for s in shells if s[0] == 2]
        shells = _shells('Ahlrichs DZ', z) + d
    return shells


def _ecp(z):
    """def2-ECP. PySCF has no def2-ECP for Ce-Lu."""
    return deepcopy(_tables()['ecp'].get(str(z), 'def2-svp'))


def _minix_ecp(z, mode):
    """HF-3c large cores assembled from PySCF's Stuttgart RLC library.

    The ORCA 7 def-ECP convention makes the f potential local, extending
    it to all higher angular momenta. PySCF expects nonlocal corrections
    relative to that local channel. The extra Po d term and Xe precision
    are checked in benchmarks/minix_ecp.py.
    """
    large = (49 <= z <= 54 and mode == 'orca7') or (81 <= z <= 85 and mode != 'def2')
    if not large:
        return _ecp(z)
    symbol = elements.ELEMENTS[z]
    core, terms = gto.basis.load_ecp('stuttgartrlc', symbol)
    channels = dict(terms)
    required = {-1, 0, 1, 2, 3, 4} if z == 84 else {-1, 0, 1, 2, 3}
    if (core != (46 if z <= 54 else 78) or not required.issubset(channels)
            or any(channels[-1])):
        raise ValueError(f'unrecognized Stuttgart RLC potential for {symbol}')

    def potential(am):
        return [[[e, round(c, 7) if z == 54 else c] for e, c in row]
                for row in channels[am]]

    local = potential(3)
    out = [[-1, local]]
    for am in range(3):
        delta = potential(am)
        subtract = [local]
        if z == 84 and am == 2:
            # Only Po has the additional -V_g term in its d projector.
            subtract.append(potential(4))
        for part in subtract:
            for row, ref in zip(delta, part, strict=True):
                row.extend([e, -c] for e, c in ref)
        out.append([am, delta])
    return [core, out]


def basis_3c(symbols, method, polarization=None, basis=None, *, minix_ecp=None):
    """Basis set and ECP dictionaries of ``method`` for element symbols.

    ``polarization`` overrides the default exponent of the added MINIX p
    function (Li, Be, Na, Mg). ``basis`` maps symbols
    to complete shells in PySCF format, which replace the stored ones.

    For HF-3c the default retains 28 core electrons on In–Xe and extends
    Tl–At with 78-electron cores. Use ``minix_ecp='orca7'`` for 46 on
    In–Xe or ``'def2'`` for 28 on In–Xe and 60 on Tl–At. Rn always uses
    a 60-electron core. The orbital basis is unchanged.
    """
    spec = _spec(method)
    if minix_ecp is not None and (spec['basis'] != 'minix' or not isinstance(minix_ecp, str)
                                  or minix_ecp not in ('orca7', 'def2')):
        raise ValueError("minix_ecp accepts 'orca7' or 'def2' for HF-3c only")
    given = {}
    for symbol, exponent in (polarization or {}).items():
        z = gto.charge(symbol)
        if spec['basis'] != 'minix' or z not in _MINIX_P:
            raise ValueError('polarization applies to Li, Be, Na and Mg in '
                             'HF-3c only')
        if not (np.isfinite(exponent) and exponent > 0):
            raise ValueError('polarization exponents must be positive')
        given[z] = exponent
    user = {gto.charge(symbol): shells for symbol, shells in (basis or {}).items()}
    minix = spec['basis'] == 'minix'
    out, ecp = {}, {}
    for symbol in sorted(set(symbols)):
        z = gto.charge(symbol)
        if not 1 <= z <= 86:
            raise ValueError(f'{spec["name"]} is available for H-Rn, not for '
                             f'{symbol!r} (ghost atoms are not supported)')
        if z in user:
            out[symbol] = user[z]
        else:
            out[symbol] = _minix(z, given.get(z)) if minix else _msvp(z)
        if z > 36:
            ecp[symbol] = _minix_ecp(z, minix_ecp) if minix else _ecp(z)
    return out, ecp


# ---------------------------------------------------------------- corrections

def _d3(mol, params, grad):
    """D3(BJ) with explicit s6, s8, s9, a1, a2."""
    from pyscf.dispersion import dftd3
    lib_ = dftd3.libdftd3
    model = dftd3.DFTD3Dispersion(mol, xc='pbe', version='d3bj')
    new = lib_.dftd3_new_rational_damping
    new.restype = dftd3._d3_p
    err = lib_.dftd3_new_error()
    try:
        param = new(err, *(ctypes.c_double(x) for x in (*params, 14.)))
        dftd3.error_check(err)
    finally:
        lib_.dftd3_delete_error(ctypes.byref(err))
    lib_.dftd3_delete_param(ctypes.byref(model._param))
    model._param = param
    try:
        return model.get_dispersion(grad=grad)
    finally:
        if lib_.dftd3_get_version() < 10301:
            # The 1.5.0 Python wrapper passes an extra error object to
            # both destructors. Release the handles using the C signatures.
            lib_.dftd3_delete_model(ctypes.byref(model._disp))
            lib_.dftd3_delete_structure(ctypes.byref(model._mol))
            model._disp = model._mol = None


def _check_gcp_version(charges, method):
    """s-dftd3 before 1.6 has wrong def2-mSVP basis sizes for Li and Be."""
    from pyscf.dispersion.dftd3 import libdftd3
    if method == 'pbeh3c' and {3, 4} & set(charges):
        version = libdftd3.dftd3_get_version()
        if version < 10600:
            raise RuntimeError('gCP of Li and Be in def2-mSVP needs '
                               'pyscf-dispersion 1.7 or later')


def _srb(mol, charges, grad):
    """SRB of HF-3c, defined for pairs of atoms up to argon.

    s-dftd3 offers the sum of gCP and SRB and includes heavier atoms. The
    difference to gCP is taken for the light atoms only.
    """
    light = [i for i, z in enumerate(charges) if z <= 18]
    energy, gradient = 0., np.zeros((mol.natm, 3))
    if len(light) > 1:
        x = mol.atom_coords()
        part = gto.Mole(atom=[[int(charges[i]), x[i]] for i in light],
                        unit='Bohr', verbose=0, spin=None)
        part.basis = {elements.ELEMENTS[charges[i]]: [[0, [1., 1.]]]
                      for i in light}
        part.build(False, False)
        both = _gcp(part, 'hf3c', None, grad)
        gcp = _gcp(part, 'hf', 'minix', grad)
        energy = float(both['energy'] - gcp['energy'])
        if grad:
            gradient[light] = both['gradient'] - gcp['gradient']
    return energy, gradient if grad else None


# The gCP destructor in the s-dftd3 snapshot shipped with pyscf-dispersion
# 1.5.0 treats a parameter as an error object. On these old builds retain
# one immutable parameter set per level and ordered composition. Structures
# and coordinates stay private to each evaluation, including in threads.
_legacy_parameters = {}
_parameter_lock = Lock()


@contextmanager
def _gcp_model(charges, coords, method, basis):
    """One molecular C structure and one *named* gCP parameter set.

    GCP.__init__ restricts the method names to a different set of composites.
    Initialize the handles directly, avoiding an extra default parameter set.
    """
    from pyscf.dispersion import dftd3, gcp
    lib_ = dftd3.libdftd3
    model = gcp.GCP.__new__(gcp.GCP)
    model._mol = model._gcp = None
    model.natm = len(charges)
    z = np.ascontiguousarray(charges, dtype=np.int32)
    x = np.ascontiguousarray(coords, dtype=np.double)
    old = lib_.dftd3_get_version() < 10301
    key = (tuple(charges), method, basis)
    null = lib.c_null_ptr()
    err = lib_.dftd3_new_error()
    try:
        model._mol = lib_.dftd3_new_structure(
            err, ctypes.c_int(model.natm), z.ctypes.data_as(ctypes.c_void_p),
            x.ctypes.data_as(ctypes.c_void_p), null, null)
        dftd3.error_check(err)
        with _parameter_lock:
            if old and key in _legacy_parameters:
                model._gcp = _legacy_parameters[key]
            else:
                model._gcp = lib_.dftd3_load_gcp_param(
                    err, model._mol, method.encode(), basis.encode() if basis else null)
                dftd3.error_check(err)
                if old:
                    _legacy_parameters[key] = model._gcp
        yield model
    finally:
        if model._gcp and not old:
            lib_.dftd3_delete_gcp(ctypes.byref(model._gcp))
        model._gcp = None
        if model._mol:
            lib_.dftd3_delete_structure(ctypes.byref(model._mol))
        model._mol = None
        lib_.dftd3_delete_error(ctypes.byref(err))


def _gcp(mol, method, basis, grad):
    charges = [gto.charge(mol.atom_symbol(i)) for i in range(mol.natm)]
    with _gcp_model(charges, mol.atom_coords(), method, basis) as model:
        return model.get_counterpoise(grad=grad)


def _gcp_pairs(zi, zj, radii, method, basis, grad):
    """Isolate library pair terms on the z axis, retaining the actual damping."""
    from pyscf.dispersion import dftd3
    lib_ = dftd3.libdftd3
    xyz = np.zeros((2, 3))
    xyz[1, 2] = 3.
    energy = np.empty(len(radii))
    slope = np.empty_like(energy) if grad else None
    with _gcp_model((zi, zj), xyz, method, basis) as model:
        err = lib_.dftd3_new_error()
        try:
            for k, r in enumerate(radii):
                xyz[1, 2] = r
                lib_.dftd3_update_structure(err, model._mol, xyz.ctypes.data_as(ctypes.c_void_p),
                                             lib.c_null_ptr())
                dftd3.error_check(err)
                out = model.get_counterpoise(grad=grad)
                energy[k] = float(out['energy'])
                if grad:
                    slope[k] = out['gradient'][1, 2]
        finally:
            lib_.dftd3_delete_error(ctypes.byref(err))
    return energy, slope


@lru_cache(maxsize=36)
def _linked_exponent(z):
    if z <= 20:
        return _sto._REFERENCE[z]
    values, _ = _gcp_pairs(z, 2, (3., 5.), 'hf', 'minix', False)
    return _sto.library_exponent(z, values[1]/values[0])


@lru_cache(maxsize=1)
def _uses_equal_slope():
    e, de = _gcp_pairs(14, 6, (3.,), 'hf', 'minix', True)
    return _sto.legacy_slope(de[0]/e[0])


def _counterpoise(mol, charges, spec, grad):
    """Use isolated s-dftd3 pairs where the published parameters differ."""
    model = spec['gcp']
    hse = spec['name'] == 'HSE-3c'
    if hse:
        # Every HSE pair changes. Accumulate the new terms directly.
        out = dict(energy=0., gradient=np.zeros((len(charges), 3)) if grad else None)
    else:
        out = _gcp(mol, *model, grad)
    if len(charges) < 2:
        return out
    members = np.asarray(charges)
    groups = {z: np.flatnonzero(members == z) for z in sorted(set(charges))}
    elem = {z: _sto.equivalent(z) for z in groups}
    raw = {z: _linked_exponent(el) for z, el in elem.items()}
    changed = {z for z in groups if raw[z] != _sto._REFERENCE[elem[z]]}
    legacy = grad and _uses_equal_slope()
    if not hse and not changed and not legacy:
        return out

    xyz = mol.atom_coords()
    eta = _sto._ETA['PBEh-3c' if hse else spec['name']]
    for zi, zj in combinations_with_replacement(groups, 2):
        gap = eta * abs(raw[zi]-raw[zj])
        equal = legacy and 0 < gap < .1
        if not hse and not equal and zi not in changed and zj not in changed:
            continue
        # One copy of each unordered pair. Bound the quadrature work arrays
        # even for large sets of equivalent neighbours.
        for i in groups[zi]:
            js = groups[zj]
            if zi == zj:
                js = js[js < i]
            for start in range(0, len(js), 512):
                j = js[start:start+512]
                vec = xyz[j] - xyz[i]
                dist = np.linalg.norm(vec, axis=1)
                e, de = _gcp_pairs(zi, zj, dist, *model, grad)
                keep = e != 0  # includes the library's finite distance cutoff
                if not np.any(keep):
                    continue
                q, dq = _sto.scale(spec['name'], elem[zi], elem[zj],
                                   raw[zi], raw[zj], dist[keep], equal)
                if not hse:
                    q -= 1
                out['energy'] += np.dot(q, e[keep])
                if grad:
                    delta = q*de[keep] + dq*e[keep]
                    update = vec[keep] * (delta/dist[keep])[:, None]
                    out['gradient'][j[keep]] += update
                    out['gradient'][i] -= update.sum(axis=0)
    return out


def corrections(mol, method, grad=False):
    """D3, gCP and SRB energies of ``mol`` in Hartree.

    With ``grad=True`` each entry is ``(energy, gradient)``. The basis set of
    ``mol`` is not used.
    """
    spec = _spec(method)
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('composite methods are molecular only')
    charges = [gto.charge(mol.atom_symbol(i)) for i in range(mol.natm)]
    if min(charges) < 1 or max(charges) > 86:
        raise ValueError(f'{spec["name"]} is available for H-Rn without ghost '
                         'atoms')
    _check_gcp_version(charges, spec['gcp'][0])
    parts = {'d3': _d3(mol, spec['d3'], grad),
             'gcp': _counterpoise(mol, charges, spec, grad)}
    parts = {k: (float(v['energy']), v.get('gradient'))
             for k, v in parts.items()}
    srb = (0., np.zeros((mol.natm, 3)) if grad else None)
    if spec['name'] == 'HF-3c':
        srb = _srb(mol, charges, grad)
    parts['srb'] = srb
    return parts if grad else {k: v[0] for k, v in parts.items()}


def correction_gradient(mol, method):
    """Gradient of the summed corrections, shape (natm, 3)."""
    return sum(g for _, g in corrections(mol, method, grad=True).values())


def correction_hessian(mol, method, step=2e-3):
    """Hessian of the corrections, shape (natm, natm, 3, 3).

    Fourth-order central differences of the analytic gradient with ``step``
    in Bohr.
    """
    if not (np.isscalar(step) and np.isfinite(step) and step > 0):
        raise ValueError('the displacement step must be positive and finite')
    x0 = mol.atom_coords()
    n = mol.natm
    work = mol.copy()
    work.verbose = 0
    hess = np.zeros((n, 3, n, 3))
    for i in range(n):
        for k in range(3):
            for m, w in ((1, 8.), (-1, -8.), (2, -1.), (-2, 1.)):
                x = x0.copy()
                x[i, k] += m * step
                work.set_geom_(x, unit='Bohr')
                hess[i, k] += w / (12 * step) * correction_gradient(work, method)
    hess = .5 * (hess + hess.transpose(2, 3, 0, 1))
    return hess.transpose(0, 2, 1, 3)


# ----------------------------------------------------------- mean-field object

class _Composite:
    """Adds the 3c corrections to a PySCF or GPU4PySCF mean-field object."""

    __name_mixin__ = 'Composite3c'
    _keys = {'method_3c'}

    def __init__(self, mf, method):
        self.__dict__.update(mf.__dict__)
        self.method_3c = _spec(method)['name']

    def undo_3c(self):
        """The mean-field object without the corrections."""
        obj = lib.view(self, lib.drop_class(self.__class__, _Composite))
        del obj.method_3c
        obj.scf_summary = {}
        return obj

    def _check_hse(self):
        # An external omega would change the HF operator alone, breaking
        # the match to the two fixed HJS kernels.
        if self.method_3c == 'HSE-3c' and (self.xc != 'HSE3C' or self.omega not in (None, .11)):
            raise ValueError('HSE-3c requires its original XC and omega=0.11')

    def do_disp(self, disp=None):
        self._check_hse()
        return True

    def get_dispersion(self, disp=None, with_3body=None, verbose=None):
        parts = corrections(self.mol, self.method_3c)
        self.scf_summary.update({f'{k}_3c': v for k, v in parts.items()})
        return sum(parts.values())

    def components_3c(self):
        """Energy contributions of the last SCF: scf, d3, gcp, srb, total."""
        self._check_hse()
        parts = corrections(self.mol, self.method_3c)
        total = float(self.e_tot)
        return {'scf': total - sum(parts.values()), **parts, 'total': total}

    def reset(self, mol=None):
        super().reset(mol)
        self.scf_summary = {}
        return self

    # The corrections stay outermost, so that the derivative classes of the
    # inner object cannot drop them.
    def density_fit(self, *args, **kwargs):
        return _wrap(self.undo_3c().density_fit(*args, **kwargs),
                     self.method_3c)

    def to_gpu(self):
        if self.method_3c in ('PBEh-3c', 'HSE-3c'):
            _register_device_functionals()
        return _wrap(self.undo_3c().to_gpu(), self.method_3c)

    def to_cpu(self):
        return _wrap(self.undo_3c().to_cpu(), self.method_3c)

    def raman_response(self, **kwargs):
        """Static polarizability, first hyperpolarizability and Cartesian Raman tensor."""
        from .composite_3c_raman import raman_response
        return raman_response(self, **kwargs)

    def raman(self, hessian=None, **kwargs):
        """Harmonic Raman activities including the 3c corrections in the modes."""
        from .composite_3c_raman import raman
        return raman(self, hessian, **kwargs)

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError(
            'not available for a composite method; the corrections would be '
            'lost. Use undo_3c() for the plain mean field')

    to_uhf = to_uks = to_rhf = to_rks = to_ghf = to_gks = _unsupported
    to_hf = to_ks = convert_from_ = x2c = x2c1e = sfx2c1e = _unsupported

    def _derivative(self, name, mixin):
        self._check_hse()
        # Built from the plain object: in GPU4PySCF nuc_grad_method calls
        # self.Gradients, which would lead back here.
        driver = getattr(self.undo_3c(), name)()
        driver.base = self
        mixins = [mixin]
        if (name == 'Hessian' and self.method_3c == 'HSE-3c'
                and getattr(self, 'with_df', None) is not None and not getattr(self, 'only_dfj', False)):
            from pyscf.df.hessian import rks, uks
            if isinstance(driver, (rks.Hessian, uks.Hessian)):
                mixins.append(_FittedShortRange)
        if len(self.mol._ecpbas):
            from pyscf.hessian.rhf import HessianBase
            from . import _scalar_ecp as ecp

            if mixin is _CompositeGrad:
                extra = (ecp.ScalarECPGrad if hasattr(driver, 'hcore_generator')
                         else ecp.DeviceScalarECPGrad)
            else:
                extra = ecp.ScalarECPHess if isinstance(driver, HessianBase) else ecp.DeviceScalarECPHess
            mixins.append(extra)
        return lib.set_class(driver, (*mixins, driver.__class__))

    def nuc_grad_method(self):
        driver = self._derivative('nuc_grad_method', _CompositeGrad)
        if self.method_3c == 'HSE-3c':
            driver.grid_response = True
        return driver

    Gradients = nuc_grad_method

    def Hessian(self):
        mixin = _CompositeHess if self.method_3c == 'HF-3c' else _CompositeKSHess
        return self._derivative('Hessian', mixin)


class _CompositeGrad:
    __name_mixin__ = 'Composite3c'

    def get_veff(self, *args, **kwargs):
        if (len(self.mol._ecpbas) and getattr(self, 'grid_response', False)
                and hasattr(self, 'grids') and hasattr(self, 'hcore_generator')):
            from ._ecp_grid import response_grid
            # Resolve the grid at evaluation time, including after a scan.
            driver = lib.view(self, type(self))
            driver.grids = response_grid(self.grids if self.grids is not None else self.base.grids)
            return super(_CompositeGrad, driver).get_veff(*args, **kwargs)
        return super().get_veff(*args, **kwargs)

    def get_dispersion(self, *args, **kwargs):
        return correction_gradient(self.mol, self.base.method_3c)


class _CompositeHess:
    __name_mixin__ = 'Composite3c'

    def get_dispersion(self, *args, **kwargs):
        return correction_hessian(self.mol, self.base.method_3c)


class _FittedShortRange:
    """Use the short-range fit used by PySCF for HSE-3c energies and gradients."""
    __name_mixin__ = 'FittedShortRange'

    def _short_range(self):
        # The DF Hessian uses hyb*K(0) + (alpha-hyb)*K(omega). Fitting
        # full and long range separately does not reproduce the short-
        # range fit. Select K(-omega) alone in these two routines.
        driver = lib.view(self, type(self))
        driver.base = self.base.copy()
        ni = self.base._numint
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(self.base.xc, spin=self.mol.spin)
        if omega <= 0 or alpha != 0:
            raise ValueError('expected the HSE-3c short-range exchange operator')
        local = driver.base._numint = lib.view(ni, type(ni))
        local.rsh_and_hybrid_coeff = lambda xc, spin=0: (-omega, hyb, 0.)
        return super(_FittedShortRange, driver)

    def partial_hess_elec(self, *args, **kwargs):
        return self._short_range().partial_hess_elec(*args, **kwargs)

    def make_h1(self, *args, **kwargs):
        return self._short_range().make_h1(*args, **kwargs)


class _CompositeKSHess(_CompositeHess):
    """Keep the backend default, with checked moving-grid response on request."""
    _keys = {'response_tol', 'response_residual', 'dipole_derivative'}
    grid_response = False
    response_tol = 1.e-9
    response_residual = dipole_derivative = None

    def kernel(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        self.response_residual = self.dipole_derivative = self.de = None
        if not isinstance(self.grid_response, (bool, np.bool_)):
            raise ValueError('grid_response must be boolean')
        if not self.grid_response:
            return super().kernel(mo_energy, mo_coeff, mo_occ, atmlst)
        from .composite_3c_hessian import Hessian
        if self.mol is not self.base.mol:
            raise ValueError('construct a new 3c Hessian after changing the molecule')
        if getattr(self, 'grids', None) is not None and self.grids is not self.base.grids:
            raise ValueError('moving 3c Hessians require the SCF grid')
        if getattr(self, 'auxbasis_response', 2) != 2:
            raise ValueError('moving 3c Hessians require full auxiliary basis response')
        driver = Hessian(self.base)
        for key in ('max_memory', 'max_cycle', 'level_shift', 'response_tol', 'atmlst'):
            setattr(driver, key, getattr(self, key))
        self.de = driver.kernel(mo_energy, mo_coeff, mo_occ, atmlst)
        self.response_residual = driver.response_residual
        self.dipole_derivative = driver.dipole_derivative
        return self.de

    hess = kernel


def _wrap(mf, method):
    return lib.set_class(_Composite(mf, method), (_Composite, mf.__class__))


def composite(mol, method, unrestricted=None, gpu=False, density_fit=False,
              auxbasis=None, polarization=None, basis=None, *, minix_ecp=None):
    """Mean-field object of a composite method with its basis set.

    Args:
        mol: built molecule. Its basis and ECP are replaced in a copy.
        method: 'HF-3c', 'PBEh-3c', 'HSE-3c' or 'B3LYP-3c'.
        unrestricted: use UHF/UKS. Default: only if ``mol.spin`` is not zero.
        gpu: return a GPU4PySCF object.
        density_fit: fit J and K. Not part of the definition of the methods.
        auxbasis: auxiliary basis for ``density_fit``.
        polarization: MINIX exponents, see ``basis_3c``.
        basis: shells of single elements, see ``basis_3c``.
        minix_ecp: HF-3c core convention, see ``basis_3c``. Choose ``'orca7'``
            for direct comparisons with ORCA 7.0.0 on In through Xe.
    """
    spec = _spec(method)
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('composite methods are molecular only')
    if auxbasis is not None and not density_fit:
        raise ValueError('auxbasis needs density_fit=True')
    if unrestricted is None:
        unrestricted = mol.spin != 0
    elif not unrestricted and mol.spin != 0:
        raise ValueError('open shells need the unrestricted method')
    basis, ecp = basis_3c([mol.atom_symbol(i) for i in range(mol.natm)],
                          method, polarization, basis, minix_ecp=minix_ecp)
    mol = mol.copy()
    mol.build(False, False, basis=basis, ecp=ecp, cart=False)
    if spec['xc'] is None:
        mf = (scf.UHF if unrestricted else scf.RHF)(mol)
    else:
        _register_functionals(spec['xc'])
        mf = (dft.UKS if unrestricted else dft.RKS)(mol, xc=spec['xc'])
    if density_fit:
        mf = mf.density_fit(auxbasis=auxbasis)
    mf = _wrap(mf, method)
    return mf.to_gpu() if gpu else mf
