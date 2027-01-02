"""Molecules under hydrostatic pressure: cavity work pV and GOSTSHYP.

``attach(mf, gostshyp=50, pv=0)`` returns an SCF object whose energy, Fock
matrix and nuclear gradient include the pressure terms (pressures in GPa).
The surface can be switched spheres, SvdW-DROP, CFC-DROP or a self-consistent
isodensity contour. The 2021 paper's omission of negative amplitudes
is selected with ``suppress_negative=True``. The default follows ORCA 7.
Three-center overlaps come from libcint; with a GPU4PySCF object they are
kept and contracted on the device. Equations: ``docs/M3_PRESSURE.md``.
"""
import numpy as np
from pyscf import df, gto, lib, scf
from pyscf.data import nist
from pyscf.dft import gen_grid
from pyscf.lib import logger
from pyscf.solvent import pcm

from . import drop
from ._population import array_module, host

#: one GPa in hartree/bohr^3
GPA = 1e9*(nist.BOHR_SI**3)/nist.HARTREE2J
#: |f| (bohr^-4) between which a vanishing normal trace is switched off
TRACE_WINDOW = (1e-12, 1e-10)
#: surface elements (bohr^2) switched off smoothly: exponents from 1e4 to 1e3 bohr^-2
AREA_WINDOW = (np.pi*np.log(2.)*1e-4, np.pi*np.log(2.)*1e-3)


def _step(x, lo, hi):
    """Quintic (C2) step from 0 at lo to 1 at hi, with two derivatives."""
    h = hi-lo
    t = np.clip((x-lo)/h, 0., 1.)
    return (t**3*(10.-15.*t+6.*t*t), 30.*t*t*(1.-t)**2/h,
            60.*t*(1.-t)*(1.-2.*t)/h**2)


def _reciprocal(f, suppress, *, third=False, fourth=False):
    """R(f) = S(|f|)/f and its derivatives, optionally zero for f < 0."""
    f = np.asarray(f, dtype=float)
    s, s1, s2, *extra = drop.smoothstep(abs(f), *TRACE_WINDOW, second=True, third=third, fourth=fourth)
    active = (f if suppress else abs(f)) > TRACE_WINDOW[0]
    # Differentiate f R(f) = S(|f|). Even f**2 can underflow in far tails.
    safe = np.where(active, f, 1.)
    r = s/safe
    r1 = (np.sign(f)*s1-r)/safe
    r2 = (s2-2.*r1)/safe
    derivatives = [r, r1, r2]
    if third or fourth:
        derivatives.append((np.sign(f)*extra[0]-3.*r2)/safe)
        if fourth:
            derivatives.append((extra[1]-4.*derivatives[3])/safe)
    return np.where(active, np.array(derivatives), 0.)


def _pressure(p, name):
    p = float(p)
    if not np.isfinite(p) or p < 0.:
        raise ValueError(f'{name} must be a finite, non-negative pressure in GPa')
    return p


def gaussian_shells(coords, w):
    """Unit-integral Gaussians of exponents w as s shells, and their gradients as p shells."""
    norm = (w/np.pi)**1.5
    out = []
    for ang, c in ((0, norm*np.sqrt(4.*np.pi)), (1, -2.*w*norm*np.sqrt(4.*np.pi/3.))):
        aux = gto.fakemol_for_charges(coords, w)
        aux._bas[:, gto.ANG_OF] = ang
        aux._env[aux._bas[:, gto.PTR_COEFF]] = c
        out.append(aux)
    return out


def _table_key(table):
    if table is None or isinstance(table, drop.RadiiSet):
        return table
    return tuple(table.items()) if isinstance(table, dict) else host(table).tobytes()


class Pressure(lib.StreamObject):
    """Pressure terms on one cavity.

    gostshyp, pv : pressures in GPa.
    vdw_scale, r_probe (Angstrom), radii_table (bohr, by nuclear charge).
        A moist_radii.RadiiSet supplies fixed radii and selects MOIST
        screening on iSwiG.
    cut_f, cut_a : MOIST iSwiG thresholds on the switch or area (bohr²).
        A positive area threshold takes priority. Omit both for PySCF
        when using the default or an array of radii.
    lebedev_order, surface_discretization_method ('ISWIG' or 'SWIG'): as in
    PySCF's PCM. The method 'DROP' selects the smooth surface of ``drop.py``
    with optional blend and scheme. 'CFC-DROP' accepts cfc=(a1, a2, c)
    or a mapping and uses ORCA7 with pruning level 2 by default.
    'ISODENSITY' follows the density
    matrix, with the density ``isovalue`` (0.001 atomic units) on the surface.
    suppress_negative : omit negative amplitudes in the energy, Fock matrix,
        response and gradient as in Scheurer et al. (2021). The default
        keeps them as in ORCA 7.0.
    """
    _keys = {'mol', 'gostshyp', 'pv', 'vdw_scale', 'r_probe', 'radii_table', 'lebedev_order',
             'surface_discretization_method', 'suppress_negative', 'surface', 'max_memory',
             'info', 'e_gostshyp', 'e_pv', 'blend', 'cfc', 'scheme', 'isovalue', 'wleb_prune',
             'drop_tolerance', 'cut_f', 'cut_a'}

    def __init__(self, mol, gostshyp=0., pv=0., *, vdw_scale=1.2, r_probe=0., radii_table=None,
                 lebedev_order=29, surface_discretization_method='ISWIG',
                 suppress_negative=False, blend=None, scheme=None, isovalue=None,
                 wleb_prune=None, drop_tolerance=None, cut_f=None, cut_a=None, cfc=None):
        if hasattr(mol, 'lattice_vectors'):
            raise NotImplementedError('molecular systems only')
        if any(mol.atom_symbol(i).upper().startswith(('GHOST', 'X-'))
               for i in range(mol.natm)):
            raise NotImplementedError('ghost atoms have no cavity radius')
        surface_discretization_method, self.cfc, scheme, wleb_prune = drop._cfc_options(
            surface_discretization_method, cfc, blend, scheme, wleb_prune)
        if surface_discretization_method not in ('SWIG', 'ISWIG', 'DROP', 'CFC-DROP', 'ISODENSITY'):
            raise ValueError("the surface must be 'ISWIG', 'SWIG', 'DROP', 'CFC-DROP' or 'ISODENSITY'")
        self.follows_density = surface_discretization_method.upper() == 'ISODENSITY'
        if not self.follows_density and isovalue is not None:
            raise ValueError('isovalue belongs to the ISODENSITY surface')
        if gen_grid.LEBEDEV_ORDER.get(lebedev_order) not in pcm.XI:
            raise ValueError('no switching-Gaussian exponent for this Lebedev order')
        self.mol = mol
        self.stdout, self.verbose = mol.stdout, mol.verbose
        self.max_memory = mol.max_memory
        self.gostshyp = _pressure(gostshyp, 'gostshyp')
        self.pv = _pressure(pv, 'pv')
        self.vdw_scale, self.r_probe, self.radii_table = vdw_scale, r_probe, radii_table
        self.lebedev_order = lebedev_order
        self.surface_discretization_method = surface_discretization_method
        if not isinstance(suppress_negative, (bool, np.bool_)):
            raise ValueError('suppress_negative must be a boolean')
        self.suppress_negative = bool(suppress_negative)
        drop._pruning(wleb_prune, drop_tolerance, scheme, surface_discretization_method)
        self.wleb_prune, self.drop_tolerance = wleb_prune, drop_tolerance
        drop._named_radii(mol, radii_table, surface_discretization_method, vdw_scale, r_probe)
        self.cut_f, self.cut_a = drop._iswig_cutoffs(
            cut_f, cut_a, method=surface_discretization_method, table=radii_table)
        self.blend, self.scheme, self.isovalue = blend, scheme, isovalue
        self.reset()

    def reset(self, mol=None):
        """Forget the surface and the integrals, for example at a new geometry."""
        if mol is not None:
            self.mol = mol
        self.surface = None
        self._active = self._stored = self._built_for = None
        self.info = {}
        self.e_gostshyp = self.e_pv = 0.
        return self

    def build(self, surface=None, dm=None):
        """Build the cavity, or use a given surface of ``drop.for_molecule``."""
        self.reset()
        if surface is None:
            surface = drop.for_molecule(
                self.mol, gen_grid.LEBEDEV_ORDER[self.lebedev_order],
                method=self.surface_discretization_method, table=self.radii_table,
                scale=self.vdw_scale, probe=self.r_probe, blend=self.blend,
                wleb_prune=self.wleb_prune, drop_tolerance=self.drop_tolerance,
                cut_f=self.cut_f, cut_a=self.cut_a, cfc=self.cfc,
                scheme=self.scheme, dm=dm, rho0=self.isovalue, xp=array_module(dm))
        self.surface = surface
        area = surface['area']
        self._active = np.flatnonzero(area > AREA_WINDOW[0])
        area = area[self._active]
        on, on1, _ = _step(area, *AREA_WINDOW)
        # Weight p s(a) a and its area derivative.
        p = self.gostshyp*GPA
        self._weight = p*area*on
        self._weight1 = p*(on+area*on1)
        self._omega = np.pi*np.log(2.)/area
        self._built_for = None if self.follows_density else self._parameters()
        return self

    def _parameters(self):
        """Static geometry, radial table and model used to build the pressure integrals."""
        table = _table_key(self.radii_table)
        blend = None if self.blend is None else tuple(self.blend)
        return (self.mol.atom_coords().tobytes(), self.gostshyp, self.pv, self.suppress_negative,
                self.surface_discretization_method.upper(), self.lebedev_order, self.vdw_scale,
                self.r_probe, table, blend, self.cfc, self.scheme, self.isovalue,
                self.wleb_prune, self.drop_tolerance, self.cut_f, self.cut_a)

    # ---- cavity work ----------------------------------------------------
    def volume(self):
        """Cavity volume (bohr^3) from the divergence theorem."""
        if self.surface is None:
            self.build()
        return self.surface.volume()

    def volume_hessian(self):
        """Analytic volume Hessian, (atom, atom, xyz, xyz) in bohr."""
        from ._pressure_hessian import volume_hessian
        return volume_hessian(self)

    def fixed_derivatives(self, dm):
        """Fixed AO density pressure Hessian and nuclear Fock derivative.

        Returns host arrays (atom, atom, xyz, xyz) and (atom, xyz, AO, AO).
        Use mf.Hessian().kernel() for the total, orbitally relaxed Hessian.
        """
        if self.follows_density:
            from .isodensity_hessian import fixed_derivatives
            data = fixed_derivatives(dm, load=self, max_memory=self.max_memory)
            return data['hessian'], data['fock1']
        if self.gostshyp:
            from ._pressure_gostshyp import fixed
            return fixed(self, dm)
        return self.pv*GPA*self.volume_hessian(), np.zeros((self.mol.natm, 3, self.mol.nao,
                                                          self.mol.nao))

    # ---- three-center overlaps ------------------------------------------
    def _aux(self, block):
        """s shells G_i and p shells grad G_i on a block of active points."""
        shells = gaussian_shells(self.surface['grid_coords'][self._active[block]], self._omega[block])
        for aux in shells:
            aux.cart = self.mol.cart
        return shells

    def _overlaps(self, block, name='int3c1e', aosym='s2ij'):
        """<mu|G|nu> and <mu|n.grad G|nu>, or the same with the operator of name."""
        s, p = self._aux(block)
        normal = self.surface['norm_vec'][self._active[block]]
        g = df.incore.aux_e2(self.mol, s, intor=name, aosym=aosym)
        f = df.incore.aux_e2(self.mol, p, intor=name, aosym=aosym)
        f = np.einsum('...gx,gx->...g', f.reshape(f.shape[:-1]+(-1, 3)), normal)
        return g, f

    def _blocks(self, words):
        """Slices of the active points, each with ``words`` numbers per point."""
        step = max(8, int(min(1e9, self.max_memory*2e5)/(8*words)))
        n = len(self._active)
        return [slice(i, min(i+step, n)) for i in range(0, n, step)]

    def _integrals(self, xp):
        """Yield (block, g, f) in packed AO pairs, stored if memory permits."""
        if self._stored is not None and self._stored[0] is xp:
            yield from self._stored[1]
            return
        npair = self.mol.nao*(self.mol.nao+1)//2
        need = 16.*npair*len(self._active)
        if xp is np:
            room = .5e6*max(0., self.max_memory-lib.current_memory()[0])
        else:
            room = .4*(xp.cuda.runtime.memGetInfo()[0]
                       +xp.get_default_memory_pool().free_bytes())
        keep = [] if need < room else None
        for block in self._blocks(5*npair):
            g, f = (xp.asarray(x) for x in self._overlaps(block))
            if keep is not None:
                keep.append((block, g, f))
            yield block, g, f
        if keep is not None:
            self._stored = (xp, keep)

    def _moments(self, dms):
        """g and f of symmetrized densities (n, nao, nao), as host arrays."""
        xp = array_module(dms)
        i, j = np.tril_indices(self.mol.nao)
        tri = dms[:, i, j]+dms[:, j, i]
        tri[:, xp.asarray(i == j)] *= .5
        out = np.zeros((2, len(dms), len(self._active)))
        for block, g, f in self._integrals(xp):
            out[0, :, block] = host(tri @ g)
            out[1, :, block] = host(tri @ f)
        return out

    def _matrix(self, xp, wg, wf):
        """Sum_i wg_i <G_i> + wf_i <n.grad G_i> for weights (n, points)."""
        nao = self.mol.nao
        tri = xp.zeros((len(wg), nao*(nao+1)//2))
        for block, g, f in self._integrals(xp):
            tri += xp.asarray(wg[:, block]) @ g.T
            tri += xp.asarray(wf[:, block]) @ f.T
        out = xp.empty((len(wg), nao, nao))
        i, j = np.tril_indices(nao)
        out[:, i, j] = tri
        out[:, j, i] = tri
        return out

    # ---- energy, potential, response ------------------------------------
    def _total(self, dm):
        """Total density in original AO order on its own backend."""
        if isinstance(dm, (tuple, list)) or dm.ndim == 3:
            if len(dm) != 2:
                raise ValueError('expected exactly two spin blocks')
            dm = dm[0]+dm[1]
        xp = array_module(dm)
        dm = xp.asarray(dm)
        if dm.dtype.kind == 'c':
            raise NotImplementedError('real densities only')
        if dm.shape != (self.mol.nao,)*2:
            raise ValueError('expected an AO density matrix or alpha and beta blocks')
        return xp, dm

    def kernel(self, dm):
        """Return E_pV + E_GOSTSHYP and its complete density derivative."""
        xp, dm = self._total(dm)
        self._follow(dm)
        self.e_pv = self.pv*GPA*self.volume()
        if not self.gostshyp:
            return self.e_pv, self._moving(dm) if self.follows_density else xp.zeros_like(dm)
        g, f = self._moments(dm[None])[:, 0]
        r, r1, _ = _reciprocal(f, self.suppress_negative)
        amplitude = self._weight*r
        energies = amplitude*g
        self.e_gostshyp = float(energies.sum())
        negative = int((f < 0.).sum())
        self.info = {'points': self._active, 'g': g, 'f': f, 'amplitude': amplitude,
                     'energy': energies, 'negative': negative,
                     'suppressed': negative if self.suppress_negative else 0,
                     'regularized': int((abs(f) < TRACE_WINDOW[1]).sum()),
                     'switched_off': len(self.surface['area'])-len(self._active)}
        v = self._matrix(xp, amplitude[None], (self._weight*g*r1)[None])[0]
        if self.follows_density:
            v = v+self._moving(dm)
        return self.e_pv+self.e_gostshyp, v

    def _follow(self, dm):
        """Build the surface if there is none, or if it depends on the density."""
        if self.follows_density:
            self.build(dm=dm)
        elif self.surface is None:
            self.build()

    def _moving(self, dm):
        """Potential from the motion of an isodensity surface with the density."""
        out = 0.
        if self.pv:
            out = self.pv*GPA*self.surface.response(**self.surface.volume_terms())
        if self.gostshyp:
            out = out+self.surface.response(**self._surface_derivatives(host(dm))[1])
        return out

    def response(self, dm, dm1):
        """Potential response for one total first-order density or a batch."""
        if self.follows_density:
            raise NotImplementedError('for an isodensity surface use isodensity_hessian.fixed_derivatives')
        xp, dm = self._total(dm)
        dm1 = xp.asarray(dm1)
        if dm1.dtype.kind == 'c':
            raise NotImplementedError('real densities only')
        if dm1.ndim not in (2, 3) or dm1.shape[-2:] != dm.shape:
            raise ValueError('expected one total density perturbation or a batch')
        shape = dm1.shape
        if self.surface is None:
            self.build()
        if not self.gostshyp:
            return xp.zeros(shape)
        g, f = self._moments(dm[None])[:, 0]
        dg, d_f = self._moments(dm1.reshape((-1,)+dm.shape))
        _, r1, r2 = self._weight*_reciprocal(f, self.suppress_negative)
        return self._matrix(xp, r1*d_f, r1*dg+g*r2*d_f).reshape(shape)

    def grad(self, dm):
        """Explicit nuclear derivative (hartree/bohr) at a fixed AO density."""
        dm = self._total(dm)[1]
        self._follow(dm)
        return self._gradient_at_surface(dm)

    def _gradient_at_surface(self, dm):
        """Use the contour already built at this exact density."""
        dm = host(dm)
        out = self.pv*GPA*self.surface.volume_gradient()
        if self.gostshyp:
            atoms, surface = self._surface_derivatives(dm)
            out = out+atoms+self.surface.pullback(**surface)
        return out

    def _surface_derivatives(self, dm):
        """Nuclear derivatives of GOSTSHYP at a fixed surface, and those for the surface."""
        dm = .5*(dm+dm.T)
        g, f = self._moments(dm[None])[:, 0]
        r, r1, _ = _reciprocal(f, self.suppress_negative)
        eg, ef = self._weight*r, self._weight*g*r1
        return self._moment_derivatives(dm[None], eg[None], ef[None], self._weight1*g*r)

    def _moment_derivatives(self, dm, eg, ef, area_source):
        """Pull back a scalar depending on g, f of several symmetric AO densities."""
        nao = self.mol.nao
        ao = np.zeros((3, nao))
        point, normal = np.zeros((2, len(area_source), 3))
        width = np.zeros_like(area_source)
        for block in self._blocks(12*nao*nao):
            # The density weights both bra and ket derivatives equally.
            ig, i_f = self._overlaps(block, 'int3c1e_ip1', 's1')
            # Sum over the bra of <grad mu|G|nu> gives the integral with grad G.
            dg, df = eg[:, block], ef[:, block]
            normal[block] = -2.*np.einsum('xijg,kij,kg->gx', ig, dm, df, optimize=True)
            t = 2.*(np.einsum('xijg,kij,kg->xig', ig, dm, dg, optimize=True)
                    +np.einsum('xijg,kij,kg->xig', i_f, dm, df, optimize=True))
            ao -= t.sum(axis=2)
            point[block] = t.sum(axis=1).T
            # dG/domega = -lap(G)/(4 omega^2); the integral holds -lap(G).
            ig, i_f = self._overlaps(block, 'int3c1e_p2', 's1')
            width[block] = (np.einsum('ijg,kij,kg->g', ig, dm, dg, optimize=True)
                            +np.einsum('ijg,kij,kg->g', i_f, dm, df, optimize=True))
        omega = self._omega
        area = self.surface['area'][self._active]
        slope = area_source-width/(4.*omega*area)
        full = [np.zeros((len(self.surface['area']),)+x.shape[1:]) for x in (point, normal, slope)]
        for a, x in zip(full, (point, normal, slope)):
            a[self._active] = x
        atoms = np.array([ao[:, i:j].sum(axis=1) for i, j in self.mol.aoslice_by_atom()[:, 2:]])
        return atoms, dict(coords=full[0], normals=full[1], area=full[2])


def _first(name):
    def method(self, *args, **kwargs):
        raise ValueError(f'call .{name}() before attaching this model')
    return method


def _missing(name, where='under pressure'):
    def method(self, *args, **kwargs):
        raise NotImplementedError(f'{name} is not available {where}')
    return method


class SCFWithPressure:
    """SCF mixin. The pressure terms enter outside of any solvent terms."""
    _keys = {'with_pressure'}

    def __init__(self, mf, model):
        self.__dict__.update(mf.__dict__)
        self.with_pressure = model
        self._pressure_reference = None

    def as_scanner(self):
        # PySCF shallow-copies the SCF. A moved pressure surface must
        # stay paired with the moved solvent, leaving both originals intact.
        from .moist import _separate_geometry
        return _separate_geometry(self, super().as_scanner())

    def _pressure_settings(self):
        solvent = getattr(self, 'with_solvent', None)
        radii = _table_key(getattr(solvent, 'radii_table', None))
        return (self.with_pressure._parameters(), str(getattr(self, 'xc', '')),
                getattr(self, 'omega', None), getattr(solvent, 'method', None),
                getattr(solvent, 'eps', None), getattr(solvent, 'lebedev_order', None),
                getattr(solvent, 'vdw_scale', None), getattr(solvent, 'r_probe', None),
                radii, getattr(solvent, 'surface_discretization_method', None),
                getattr(solvent, 'cfc', None))

    def undo_pressure(self):
        obj = lib.view(self, lib.drop_class(self.__class__, SCFWithPressure, 'Pressure'))
        del obj.with_pressure, obj._pressure_reference
        return obj

    def reset(self, mol=None):
        self._pressure_reference = None
        self.with_pressure.reset(mol)
        return super().reset(mol)

    def _pressure_terms(self, dm):
        if dm is None:
            dm = self.make_rdm1()
        elif hasattr(dm, 'make_rdm1'):
            dm = dm.make_rdm1()
        return self.with_pressure.kernel(dm)

    def get_veff(self, mol=None, dm=None, *args, **kwargs):
        dm = kwargs.pop('dm_or_wfn', dm)
        vhf = super().get_veff(mol, dm, *args, **kwargs)
        # As for solvents, keep vhf free of the extra term for direct SCF.
        e, v = self._pressure_terms(dm)
        if vhf.shape[-2:] != v.shape:
            raise NotImplementedError('packed low-memory Fock matrices are not supported')
        return _tag(vhf, e_pressure=e, v_pressure=v)

    def get_fock(self, h1e=None, s1e=None, vhf=None, dm=None, *args, **kwargs):
        dm = kwargs.pop('dm_or_wfn', dm)
        if dm is None:
            dm = self.make_rdm1()
        if vhf is None:
            vhf = self.get_veff(self.mol, dm)
        v = getattr(vhf, 'v_pressure', None)
        if v is None:
            v = self._pressure_terms(dm)[1]
        # Tags of inner layers (solvent) must survive the addition.
        return super().get_fock(h1e, s1e, _tag(vhf+v, **getattr(vhf, '__dict__', {})),
                                dm, *args, **kwargs)

    def energy_elec(self, dm=None, h1e=None, vhf=None, **kwargs):
        dm = kwargs.pop('dm_or_wfn', dm)
        if dm is None:
            dm = self.make_rdm1()
        if vhf is None:
            vhf = self.get_veff(self.mol, dm)
        e = getattr(vhf, 'e_pressure', None)
        if e is None:
            e = self._pressure_terms(dm)[0]
        e_elec, e_coul = super().energy_elec(dm, h1e, vhf)
        model = self.with_pressure
        self.scf_summary['e_pv'] = model.e_pv
        self.scf_summary['e_gostshyp'] = e-model.e_pv
        logger.info(self, 'pV Energy = %.15g  GOSTSHYP Energy = %.15g', model.e_pv, e-model.e_pv)
        return e_elec+e, e_coul

    def _finalize(self):
        out = super()._finalize()
        if not self.with_pressure.follows_density:
            self._pressure_reference = self._pressure_settings()
        n = self.with_pressure.info.get('negative', 0)
        if n:
            logger.warn(self, 'GOSTSHYP: %d negative pressure amplitudes (%s). Density leaks out '
                        'of the cavity or crevices cut into it; check the radii.', n,
                        'suppressed' if self.with_pressure.suppress_negative else 'kept')
        return out

    def gen_response(self, mo_coeff=None, mo_occ=None, singlet=None, *args, **kwargs):
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        if mo_occ is None:
            mo_occ = self.mo_occ
        if self.with_pressure.follows_density:
            raise NotImplementedError('use the dedicated isodensity Hessian or electric response driver')
        uhf = getattr(mo_occ, 'ndim', 2) == 2 or isinstance(self, scf.rohf.ROHF)
        if uhf:
            vind = self.undo_pressure().gen_response(mo_coeff, mo_occ, *args, **kwargs)
        else:
            vind = self.undo_pressure().gen_response(mo_coeff, mo_occ, singlet, *args, **kwargs)
        dm0 = self.make_rdm1(mo_coeff, mo_occ)

        def with_pressure(dm1):
            v = vind(dm1)
            if not uhf and singlet is False:
                return v
            total = dm1[0]+dm1[1] if uhf else dm1
            nao = total.shape[-1]
            v1 = self.with_pressure.response(dm0, total.reshape(-1, nao, nao))
            return v+v1.reshape(total.shape)
        return with_pressure

    def nuc_grad_method(self):
        base = self.undo_pressure()
        make = getattr(base, 'Gradients', None) or base.nuc_grad_method
        g = make()
        g.base = self
        return lib.set_class(GradientsWithPressure(g), (GradientsWithPressure, g.__class__),
                             'Pressure'+g.__class__.__name__)

    Gradients = nuc_grad_method

    def _moved(self, mf):
        m = self.with_pressure
        out = attach(mf, m.gostshyp, m.pv, vdw_scale=m.vdw_scale, r_probe=m.r_probe,
                     radii_table=m.radii_table, lebedev_order=m.lebedev_order,
                     surface_discretization_method=m.surface_discretization_method,
                     suppress_negative=m.suppress_negative, blend=m.blend, cfc=m.cfc, scheme=m.scheme,
                     isovalue=m.isovalue, wleb_prune=m.wleb_prune,
                     drop_tolerance=m.drop_tolerance, cut_f=m.cut_f, cut_a=m.cut_a)
        out._pressure_reference = self._pressure_reference
        return out

    def to_gpu(self):
        return self._moved(self.undo_pressure().to_gpu())

    def to_cpu(self):
        return self._moved(self.undo_pressure().to_cpu())

    density_fit = _first('density_fit')
    PCM = _first('PCM')
    SMD = _first('SMD')
    x2c = x2c1e = sfx2c1e = _first('sfx2c1e')

    def Hessian(self):
        """Total analytic nuclear Hessian including pressure."""
        if self.with_pressure.follows_density:
            from .isodensity_hessian import Hessian
            return Hessian(self)
        from .moist import _Continuum
        if isinstance(getattr(self, 'with_solvent', None), _Continuum):
            # Use the joint solvent and pressure response on this same SCF.
            return super().Hessian()
        from ._pressure_hessian import PressureHessian
        return PressureHessian(self)

    TDA = TDHF = TDDFT = CasidaTDDFT = _missing('linear-response TDDFT')
    MP2 = CISD = CCSD = CASCI = CASSCF = _missing('a correlated method')


class GradientsWithPressure:
    """Add the explicit pressure terms to the gradient of the inner method."""
    _keys = {'de_pressure'}

    def __init__(self, g):
        self.__dict__.update(g.__dict__)
        self.de_pressure = None

    def kernel(self, *args, atmlst=None, **kwargs):
        if atmlst is None:
            atmlst = self.atmlst
        de = super().kernel(*args, atmlst=atmlst, **kwargs)
        self.de_pressure = self.base.with_pressure.grad(self.base.make_rdm1())
        if atmlst is not None:
            self.de_pressure = self.de_pressure[atmlst]
        self.de = de+self.de_pressure
        logger.debug(self, 'pressure gradient\n%s', self.de_pressure)
        return self.de

    def _finalize(self):
        pass


def _tag(a, **tags):
    if array_module(a) is np:
        return lib.tag_array(a, **tags)
    from gpu4pyscf.lib.cupy_helper import tag_array
    return tag_array(a, **tags)


def attach(mf, gostshyp=0., pv=0., **settings):
    """Add GOSTSHYP and/or pV at the given pressures (GPa) to an SCF object.

    mf : molecular RHF, UHF, ROHF, RKS, UKS or ROKS of PySCF or GPU4PySCF,
    optionally with density fitting and PCM, both applied before this call.
    With a PCM the cavity settings are copied from it, so that all terms share
    one cavity. Other settings are those of ``Pressure``.
    """
    if isinstance(mf, SCFWithPressure):
        raise ValueError('a pressure model is already attached')
    kinds = (scf.hf.SCF,)
    if any(c.__module__.startswith('gpu4pyscf.') for c in type(mf).__mro__):
        from gpu4pyscf.scf import hf
        kinds += (hf.SCF,)
    if not isinstance(mf, kinds):
        raise ValueError('an SCF object is required')
    if any(c.__name__ == 'HF1e' for c in type(mf).__mro__):
        raise ValueError('this one-electron shortcut has no SCF cycle; use scf.uhf.UHF(mol)')
    if hasattr(mf, 'cell'):
        raise NotImplementedError('molecular systems only')
    if any('GHF' in c.__name__ or 'GKS' in c.__name__ or 'DHF' in c.__name__
           for c in type(mf).__mro__):
        raise NotImplementedError('restricted and unrestricted references only')
    solvent = getattr(mf, 'with_solvent', None)
    if solvent is not None:
        if solvent.__class__.__name__ not in ('PCM', 'Continuum'):
            raise NotImplementedError('only PCM can be combined with a pressure model')
        if gostshyp and getattr(solvent, 'esp', None) == 'ri':
            raise NotImplementedError('GOSTSHYP is unavailable with ESP ri')
        if getattr(solvent, 'radii', None) is not None:
            raise NotImplementedError('no pressure model on geometry-dependent radii')
        if getattr(solvent, 'cfc', None) is not None and 'cfc' in settings:
            method = settings.get('surface_discretization_method', 'CFC-DROP')
            name, cfc, _, _ = drop._cfc_options(method, settings['cfc'], None, None, None)
            settings.update(surface_discretization_method=name, cfc=cfc)
        for key in ('vdw_scale', 'r_probe', 'radii_table', 'lebedev_order',
                    'surface_discretization_method', 'blend', 'cfc', 'scheme', 'isovalue',
                    'wleb_prune', 'drop_tolerance', 'cut_f', 'cut_a'):
            shared = getattr(solvent, key, None)
            if key in settings and settings[key] is not shared:
                if not np.array_equal(settings[key], shared):
                    raise ValueError(f'set {key} on the PCM; all terms share its cavity')
            settings[key] = shared
    if settings.get('radii_table') is not None:
        table = settings['radii_table']
        settings['radii_table'] = table if isinstance(table, (dict, drop.RadiiSet)) else host(table)
    model = Pressure(mf.mol, gostshyp, pv, **settings)
    return lib.set_class(SCFWithPressure(mf, model), (SCFWithPressure, mf.__class__),
                         'Pressure'+mf.__class__.__name__)
