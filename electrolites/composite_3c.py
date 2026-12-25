"""HF-3c, PBEh-3c and B3LYP-3c energies and derivatives.

A "3c" method is a mean-field calculation in a fixed small basis set plus
atom-pairwise corrections that depend on the geometry only:

    E = E_SCF/basis + E_D3(BJ) + E_gCP (+ E_SRB, HF-3c only)

    from electrolites.composite_3c import composite
    mf = composite(mol, 'PBEh-3c').run()             # PySCF
    mf = composite(mol, 'HF-3c', gpu=True).run()     # GPU4PySCF
    mf.components_3c()                               # SCF, D3, gCP, SRB
    mf.nuc_grad_method().kernel()
    mf.Hessian().kernel()

``composite`` replaces the basis set of ``mol``. Some element tables have no
source that this package can redistribute (def2-mSVP: B-Ne; MINIX
polarization: Li, Be, Na-Ar). They are passed with ``basis`` or
``polarization``. The result is an ordinary
RHF/UHF/RKS/UKS object, so scanners, geometry optimizers and thermochemistry
work as usual. D3, gCP and SRB are evaluated on the CPU with the s-dftd3
library of ``pyscf-dispersion``. The equations, the source of every
parameter and the supported elements are in ``docs/M6_COMPOSITE_3C.md``.
"""
import ctypes
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from pyscf import dft, gto, lib, scf
from pyscf.data import elements
from pyscf.dft import libxc

# s6, s8, s9, a1, a2 of D3(BJ), and the (method, basis) names of gCP in
# s-dftd3. For HF-3c the name 'hf3c' includes SRB and ('hf', 'minix') does not.
_METHODS = {
    'hf3c': dict(name='HF-3c', xc=None, basis='minix',
                 d3=(1., .8777, 0., .4171, 2.9149), gcp=('hf', 'minix')),
    'pbeh3c': dict(name='PBEh-3c', xc='PBEH3C', basis='def2-msvp',
                   d3=(1., 0., 1., .4860, 4.5), gcp=('pbeh3c', None)),
    'b3lyp3c': dict(name='B3LYP-3c', xc='B3LYP5', basis='def2-msvp',
                    d3=(1., 1.9889, 1., .3981, 4.4211), gcp=('dft', 'sv(p)')),
}

# name: (functional with the default parameters, external parameters by libxc id)
_XC = {
    'PBEH3C': ('0.42*HF + 0.58*GGA_X_PBE, GGA_C_PBE',
               {101: (1.0245, 10. / 81),                         # kappa, mu
                130: (.03, (1 - np.log(2)) / np.pi**2, 1.)}),    # beta, gamma, B
}

# HF-3c combines def2-SVP with the older def-ECPs. They equal the def2-ECPs
# except for In-Xe and Tl-Rn, where the def-ECPs have larger cores.
_NO_DEF_ECP = {*range(49, 55), *range(81, 87)}

# MINIX adds one p (Li, Be, Na, Mg) or d (Al-Ar) function to scaled MINI.
# The exponents have no source that this package can redistribute.
_MINIX_POLARIZED = {**dict.fromkeys((3, 4, 11, 12), 1),
                    **dict.fromkeys(range(13, 19), 2)}


def _spec(method):
    key = str(method).lower().replace('-', '').replace('_', '')
    if key not in _METHODS:
        names = ', '.join(s['name'] for s in _METHODS.values())
        raise ValueError(f'unknown composite method {method!r}; use {names}')
    return _METHODS[key]


# ---------------------------------------------------------------- functionals

def _register_functionals():
    """Make PBEH3C known to PySCF's libxc interface."""
    for name, (code, params) in _XC.items():
        if name in libxc.XC_ALIAS:
            continue
        libxc.register_custom_functional_(name, code, ext_params=params)
        # parse_xc finds the hybrid coefficients through the alias.
        libxc.XC_ALIAS[name] = code


def _register_device_functionals():
    """Set the same external parameters on GPU4PySCF's device functionals."""
    from gpu4pyscf.dft import libxc as gxc, numint
    if getattr(numint._init_xcfuns, '_composite_3c', False):
        return
    orig = numint._init_xcfuns
    setter = gxc._libxc.xc_func_set_ext_params
    setter.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_double))
    setter.restype = None

    def _init_xcfuns(xc_code, spin):
        xcfuns = orig(xc_code, spin)
        custom = _XC.get(str(xc_code).upper())
        if custom:
            for xcfun, _ in xcfuns:
                values = custom[1].get(int(xcfun.func_id))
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
        if z in _MINIX_POLARIZED:
            if exponent is None:
                raise ValueError(
                    f'the MINIX polarization exponent of {elements.ELEMENTS[z]}'
                    ' is not distributed with this package; pass it as '
                    'polarization={symbol: exponent}. It is defined in '
                    'doi:10.1002/jcc.23317')
            shells.append([_MINIX_POLARIZED[z], [float(exponent), 1.]])
        return shells
    if z <= 30:
        return _shells('Ahlrichs VDZ', z)
    return _shells('Ahlrichs pVDZ' if z <= 36 else 'def2-SVP', z)


def _msvp(z):
    if 5 <= z <= 10:
        raise ValueError(
            f'the def2-mSVP basis set of {elements.ELEMENTS[z]} is not '
            'distributed with this package; pass it as basis={symbol: shells}. '
            'It is the DZ set of doi:10.1063/1.463096 with the d function of '
            'doi:10.1063/1.4927476')
    if z > 36:
        return _shells('def2-SVP', z)
    shells = _shells('def2-SV(P)', z)
    if z == 1:      # exponents scaled by 1.2**2
        shells = [[am, *([e * 1.44, c] for e, c in prims)]
                  for am, *prims in shells]
    elif z == 2:
        shells = [s for s in shells if s[0] == 0]
    return shells


def _ecp(z):
    """def2-ECP. PySCF has no def2-ECP for Ce-Lu."""
    return _tables()['ecp'].get(str(z), 'def2-svp')


def basis_3c(symbols, method, polarization=None, basis=None):
    """Basis set and ECP dictionaries of ``method`` for element symbols.

    ``polarization`` maps symbols to the exponent of the added MINIX p
    function (Li, Be, Na, Mg) or d function (Al-Ar). ``basis`` maps symbols
    to complete shells in PySCF format, which replace the stored ones.
    """
    spec = _spec(method)
    given = {}
    for symbol, exponent in (polarization or {}).items():
        z = gto.charge(symbol)
        if spec['basis'] != 'minix' or z not in _MINIX_POLARIZED:
            raise ValueError('polarization applies to Li, Be, Na, Mg and '
                             'Al-Ar in HF-3c only')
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
        if minix and z in _NO_DEF_ECP:
            raise ValueError(f'the def-ECP of {symbol} that HF-3c uses is '
                             'not distributed with this package')
        if z in user:
            out[symbol] = user[z]
        else:
            out[symbol] = _minix(z, given.get(z)) if minix else _msvp(z)
        if z > 36:
            ecp[symbol] = _ecp(z)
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
    param = new(err, *(ctypes.c_double(x) for x in (*params, 14.)))
    dftd3.error_check(err)
    lib_.dftd3_delete_error(ctypes.byref(err))
    lib_.dftd3_delete_param(ctypes.byref(model._param))
    model._param = param
    return model.get_dispersion(grad=grad)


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


def _gcp(mol, method, basis, grad):
    """Geometrical counterpoise correction of s-dftd3 by parameter name."""
    from pyscf.dispersion import dftd3, gcp
    lib_ = dftd3.libdftd3
    # The constructor of GCP admits three method names only. s-dftd3 returns
    # zero for unknown names, so the names are fixed in _METHODS.
    model = gcp.GCP(mol)
    _free_gcp(model)
    err = lib_.dftd3_new_error()
    model._gcp = lib_.dftd3_load_gcp_param(
        err, model._mol, method.encode(),
        basis.encode() if basis else lib.c_null_ptr())
    dftd3.error_check(err)
    lib_.dftd3_delete_error(ctypes.byref(err))
    result = model.get_counterpoise(grad=grad)
    _free_gcp(model)
    return result


def _free_gcp(model):
    """Release a gCP parameter object. s-dftd3 before 1.3.1 cannot do this."""
    from pyscf.dispersion.dftd3 import libdftd3
    if libdftd3.dftd3_get_version() >= 10301:
        libdftd3.dftd3_delete_gcp(ctypes.byref(model._gcp))
    model._gcp = None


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
             'gcp': _gcp(mol, *spec['gcp'], grad)}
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

    def do_disp(self, disp=None):
        return True

    def get_dispersion(self, disp=None, with_3body=None, verbose=None):
        parts = corrections(self.mol, self.method_3c)
        self.scf_summary.update({f'{k}_3c': v for k, v in parts.items()})
        return sum(parts.values())

    def components_3c(self):
        """Energy contributions of the last SCF: scf, d3, gcp, srb, total."""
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
        _register_device_functionals()
        return _wrap(self.undo_3c().to_gpu(), self.method_3c)

    def to_cpu(self):
        return _wrap(self.undo_3c().to_cpu(), self.method_3c)

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError(
            'not available for a composite method; the corrections would be '
            'lost. Use undo_3c() for the plain mean field')

    to_uhf = to_uks = to_rhf = to_rks = to_ghf = to_gks = _unsupported
    to_hf = to_ks = convert_from_ = x2c = x2c1e = sfx2c1e = _unsupported

    def _derivative(self, name, mixin):
        # Built from the plain object: in GPU4PySCF nuc_grad_method calls
        # self.Gradients, which would lead back here.
        driver = getattr(self.undo_3c(), name)()
        driver.base = self
        return lib.set_class(driver, (mixin, driver.__class__))

    def nuc_grad_method(self):
        return self._derivative('nuc_grad_method', _CompositeGrad)

    Gradients = nuc_grad_method

    def Hessian(self):
        return self._derivative('Hessian', _CompositeHess)


class _CompositeGrad:
    __name_mixin__ = 'Composite3c'

    def get_dispersion(self, *args, **kwargs):
        return correction_gradient(self.mol, self.base.method_3c)


class _CompositeHess:
    __name_mixin__ = 'Composite3c'

    def get_dispersion(self, *args, **kwargs):
        return correction_hessian(self.mol, self.base.method_3c)


def _wrap(mf, method):
    return lib.set_class(_Composite(mf, method), (_Composite, mf.__class__))


def composite(mol, method, unrestricted=None, gpu=False, density_fit=False,
              auxbasis=None, polarization=None, basis=None):
    """Mean-field object of a composite method with its basis set.

    Args:
        mol: built molecule. Its basis and ECP are replaced in a copy.
        method: 'HF-3c', 'PBEh-3c' or 'B3LYP-3c'.
        unrestricted: use UHF/UKS. Default: only if ``mol.spin`` is not zero.
        gpu: return a GPU4PySCF object.
        density_fit: fit J and K. Not part of the definition of the methods.
        auxbasis: auxiliary basis for ``density_fit``.
        polarization: MINIX exponents, see ``basis_3c``.
        basis: shells of single elements, see ``basis_3c``.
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
                          method, polarization, basis)
    mol = mol.copy()
    mol.build(False, False, basis=basis, ecp=ecp, cart=False)
    if spec['xc'] is None:
        mf = (scf.UHF if unrestricted else scf.RHF)(mol)
    else:
        _register_functionals()
        mf = (dft.UKS if unrestricted else dft.RKS)(mol, xc=spec['xc'])
    if density_fit:
        mf = mf.density_fit(auxbasis=auxbasis)
    mf = _wrap(mf, method)
    return mf.to_gpu() if gpu else mf
