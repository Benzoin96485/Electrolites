"""Second nuclear derivatives of the static pressure models.

The surface calculations are on the host, also for a GPU reference.
All nuclear indices within a point block are flattened (atom, xyz).
"""
from typing import NamedTuple

import numpy as np
from pyscf import lib
from pyscf.dft import gen_grid
from pyscf.solvent import pcm
from scipy.special import erf, erfc

from . import drop
from ._population import array_module, host
from ._pressure_response import checked_solver, gpu_response
from .pressure import GPA, _step


class SurfaceBlock(NamedTuple):
    """First and second derivatives of surface positions, normals and areas."""
    points: np.ndarray
    c1: np.ndarray
    a1: np.ndarray
    a2: np.ndarray
    n1: np.ndarray | None = None
    c2: np.ndarray | None = None
    n2: np.ndarray | None = None


def _near_cutoff(x, threshold):
    if np.any(np.isclose(x, threshold, rtol=1.e-6, atol=0.)):
        raise ValueError('surface point selection is at a hard cutoff')


def _check_spheres(s):
    """Check the native or PySCF selection rule, including removed points."""
    unit = gen_grid.MakeAngularGrid(s['ng'])
    weights = unit[:, 3]*4*np.pi
    if (weights <= 0.).any():
        raise NotImplementedError('pressure Hessians require positive Lebedev weights')
    centers = s['atom_coords']
    swig = s['method'] == 'SWIG'
    rad = s['R_in_J'] if swig else s['R_J']
    if swig:
        radius = s['R_sw_J']*np.sqrt(s['ng']/14.)
    else:
        radius = rad
    policy = 'cut_f' in s
    for atom, (start, stop) in enumerate(s['gslice_by_atom']):
        c = centers[atom]+radius[atom]*unit[:, :3]
        rho = np.linalg.norm(c[:, None]-centers, axis=2)
        if swig:
            x = (rho-rad)/s['R_sw_J']
            x[:, atom] = 1.
            _near_cutoff(x, 1.e-8)
            f = pcm.switch_h(np.where(x < 1.e-8, 0., x))
        else:
            xi = pcm.XI[s['ng']]/(radius[atom]*np.sqrt(weights[:, None]))
            u, v = xi*(rad-rho), xi*(rad+rho)
            f = .5*(erfc(u)+erfc(v)) if policy else 1.-.5*(erf(u)+erf(v))
            f[:, atom] = 1.
            if not policy:
                _near_cutoff(f, 1.e-8)
                f[f < 1.e-8] = 0.
        switch = f.prod(axis=1)
        weight = weights*switch
        if policy:
            value, threshold = ((weight*radius[atom]**2, s['cut_a']) if s['cut_a'] > 0.
                                else (switch, s['cut_f']))
            _near_cutoff(value, threshold)
            keep = value > threshold
            index = atom*s['ng']+np.flatnonzero(keep)
            if not np.array_equal(s['raw_index'][start:stop], index):
                raise ValueError('modified MOIST ISWIG surface selection')
        else:
            _near_cutoff(weight, 1.e-16)
            keep = weight > 1.e-16
        if (int(keep.sum()) != stop-start
                or not np.allclose(c[keep], s['grid_coords'][start:stop], atol=1.e-11, rtol=0.)
                or not np.allclose(radius[atom]**2*weight[keep], s['area'][start:stop],
                                   atol=1.e-13, rtol=1.e-10)):
            raise ValueError('expected an unmodified pressure surface')


def _sphere_block(s, ids, owner):
    """Logarithmic derivatives of a product of radial factors, at fixed radii."""
    centers = s['atom_coords']
    n, m = len(centers), len(ids)
    d = s['grid_coords'][ids, None]-centers
    rho = np.linalg.norm(d, axis=2)
    if (rho < 1.e-12).any():
        raise ValueError('surface point on a nucleus')
    if s['method'] == 'SWIG':
        span = s['R_sw_J']
        f, df, ddf = _step((rho-s['R_in_J'])/span, 0., 1.)
        df /= span
        ddf /= span**2
    else:
        xi = s['charge_exp'][ids, None]
        u, v = xi*(s['R_J']-rho), xi*(s['R_J']+rho)
        f = .5*(erfc(u)+erfc(v)) if 'cut_f' in s else 1.-.5*(erf(u)+erf(v))
        a, b = np.exp(-u*u), np.exp(-v*v)
        df = xi*(a-b)/np.sqrt(np.pi)
        ddf = 2.*xi**2*(u*a+v*b)/np.sqrt(np.pi)
    f[:, owner], df[:, owner], ddf[:, owner] = 1., 0., 0.
    if (f <= 0.).any():
        raise ValueError('nonpositive surface switch on a retained point')
    slope = df/f
    e = d/rho[..., None]
    log1 = -slope[..., None]*e
    log1[:, owner] = -log1.sum(axis=1)
    log2 = np.einsum('gi,gix,giy->gixy', ddf/f-slope**2-slope/rho, e, e)
    log2 += (slope/rho)[..., None, None]*np.eye(3)
    # Each distance depends on R_owner - R_i. Only the owner and diagonal
    # blocks of the log Hessian survive, but the product also has L' x L'.
    a1 = s['area'][ids, None, None]*log1
    a2 = np.einsum('gix,gjy->gijxy', a1, log1)
    log2 *= s['area'][ids, None, None, None]
    idx = np.arange(n)
    a2[:, idx, idx] += log2
    a2[:, owner, :] -= log2
    a2[:, :, owner] -= log2
    a2[:, owner, owner] += log2.sum(axis=1)
    dc = np.zeros((m, 3, n, 3))
    dc[:, :, owner] = np.eye(3)
    return SurfaceBlock(ids, dc.reshape(m, 3, -1), a1.reshape(m, -1),
                        a2.transpose(0, 1, 3, 2, 4).reshape(m, 3*n, 3*n))


def _check_model(model):
    if model.follows_density:
        raise NotImplementedError('no second-order response of an isodensity surface')
    if model.surface_discretization_method.upper() not in ('SWIG', 'ISWIG', 'DROP', 'CFC-DROP'):
        raise NotImplementedError('pressure Hessians require a static sphere or DROP surface')


def _surface_blocks(model):
    _check_model(model)
    if model.surface is None:
        model.build()
    s = model.surface
    if (model._built_for != model._parameters()
            or not np.array_equal(s['atom_coords'], model.mol.atom_coords())):
        raise ValueError('stale pressure surface, reset after changing geometry')
    if model.surface_discretization_method.upper() in ('DROP', 'CFC-DROP'):
        from ._pressure_drop import blocks
        cls = drop.CFC if model.surface_discretization_method == 'CFC-DROP' else drop.SvdW
        if type(s) is not drop.Surface or type(s._level) is not cls:
            raise ValueError('expected a static DROP surface')
        yield from blocks(s, model.max_memory)
        return
    if type(s) is not drop.Spheres:
        raise NotImplementedError('a static switched sphere surface is required')
    if (s['method'] != model.surface_discretization_method.upper()
            or s['ng'] != gen_grid.LEBEDEV_ORDER[model.lebedev_order]):
        raise ValueError('stale surface, reset after changing cavity settings')
    _check_spheres(s)
    words = 4*(3*model.mol.natm)**2 + 48*model.mol.natm
    step = int(min(256.e6, model.max_memory*2.e5)/(8*words))
    if step < 1:
        raise MemoryError('max_memory too small for a pressure surface Hessian block')
    for atom, (start, stop) in enumerate(s['gslice_by_atom']):
        for i in range(start, stop, step):
            yield _sphere_block(s, np.arange(i, min(i+step, stop)), atom)


def _volume(s, b):
    """Hessian of sum a (c - centroid).n / 3 on this block."""
    count = len(s['atom_coords'])
    r = s['grid_coords'][b.points]-s['atom_coords'].mean(axis=0)
    n = s['norm_vec'][b.points]
    r1 = b.c1-np.tile(np.eye(3), count)/count
    dist = np.einsum('gx,gx->g', r, n)
    dist1 = np.einsum('gxu,gx->gu', r1, n)
    if b.n1 is not None:
        dist1 += np.einsum('gx,gxu->gu', r, b.n1)
    mixed = b.a1.T @ dist1
    h = np.einsum('g,guv->uv', dist, b.a2)
    if b.c2 is not None:
        area = s['area'][b.points]
        h += np.einsum('g,gxuv,gx->uv', area, b.c2, n)
        h += np.einsum('g,gx,gxuv->uv', area, r, b.n2)
        mixed += np.einsum('g,gxu,gxv->uv', area, r1, b.n1)
    return (h+mixed+mixed.T)/3.


def volume_hessian(model):
    """Volume Hessian in bohr, indexed (atom, atom, x, y)."""
    n = model.mol.natm
    h = np.zeros((3*n, 3*n))
    for b in _surface_blocks(model):
        h += _volume(model.surface, b)
    return h.reshape(n, 3, n, 3).transpose(0, 2, 1, 3)


def _check_scf(mf, mo_energy, mo_coeff, mo_occ):
    """The coupled response uses the converged SCF density and its occupied space."""
    for value, ref in zip((mo_energy, mo_coeff, mo_occ), (mf.mo_energy, mf.mo_coeff, mf.mo_occ)):
        if value is not None and value is not ref and not np.array_equal(host(value), host(ref)):
            raise ValueError('pressure Hessians require the converged SCF orbitals')
    if mf._pressure_reference != mf._pressure_settings():
        raise ValueError('pressure SCF is stale or missing, reset and converge with these settings')
    occ, eps = host(mf.mo_occ), host(mf.mo_energy)
    if not np.isfinite(eps).all():
        raise ValueError('finite orbital energies are required for pressure response')
    for c in mf.mo_coeff if occ.ndim == 2 else (mf.mo_coeff,):
        if c.dtype.kind == 'c':
            raise NotImplementedError('pressure Hessians require real orbitals')
        if not array_module(c).isfinite(c).all():
            raise ValueError('finite orbitals are required for pressure response')
    if occ.ndim == 1:
        occ, eps = occ[None]*.5, eps[None]
    if not np.isin(occ, (0., 1.)).all():
        raise NotImplementedError('fractional occupations are not supported in pressure Hessians')
    for o, e in zip(occ, eps):
        if np.any(o) and np.any(o == 0) and np.min(e[o == 0])-np.max(e[o == 1]) < 1.e-7:
            raise ValueError('a positive occupied-virtual gap is required for pressure response')
    if mf.do_disp() or getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('no dispersion or relativistic terms in analytic pressure Hessians')


def _with_fock(inner_h1, mf, v, grid1):
    """Add explicit pressure and moving-grid terms in the backend's representation."""
    xp = array_module(mf.mo_coeff)
    unrestricted = getattr(mf.mo_occ, 'ndim', 2) == 2

    def make_h1(coeff, occ, *args, **kwargs):
        h1 = inner_h1(coeff, occ, *args, **kwargs)
        for spin, block in enumerate(h1 if unrestricted else (h1,)):
            if xp is np:
                for atom in range(mf.mol.natm):
                    if v is not None:
                        block[atom] += v[atom]
                    if grid1 is not None:
                        block[atom] += grid1[spin, atom]
            else:
                c, w = (coeff[spin], occ[spin]) if unrestricted else (coeff, occ)
                mocc = c[:, w > 0]
                for atom, change in enumerate(v):
                    block[atom] += c.T @ xp.asarray(change) @ mocc
        return h1

    return make_h1


class PressureHessian(lib.StreamObject):
    """Total SCF Hessian. The inner method supplies the electronic response."""

    def __init__(self, mf):
        model = mf.with_pressure
        _check_model(model)
        if any(cls.__name__ in ('ROHF', 'ROKS') for cls in type(mf).__mro__):
            raise NotImplementedError('pressure Hessians require RHF, RKS, UHF or UKS')
        solvent = getattr(mf, 'with_solvent', None)
        if solvent is not None and (
                type(solvent).__name__ != 'PCM' or getattr(solvent, 'frozen', False)):
            raise NotImplementedError('only equilibrium PCM has a pressure Hessian')
        self.base, self.mol = mf, mf.mol
        self.stdout, self.verbose = mf.stdout, mf.verbose
        self.inner = mf.undo_pressure().Hessian()
        if hasattr(mf, 'xc') and hasattr(mf, 'do_nlc') and mf.do_nlc():
            raise NotImplementedError('no pressure Hessian with nonlocal correlation')
        self.atmlst = None
        self.de_pressure = self.de = None
        self.response_tol = mf.conv_tol_cpscf
        self.response_residual = None
        self._settings = tuple(k for k in ('max_memory', 'max_cycle', 'level_shift',
                                           'grid_response', 'auxbasis_response')
                               if hasattr(self.inner, k))
        for key in self._settings:
            setattr(self, key, getattr(self.inner, key))
        if hasattr(mf, 'xc'):
            self.grid_response = True
        self._keys = set(vars(self))

    def kernel(self, mo_energy=None, mo_coeff=None, mo_occ=None, atmlst=None):
        mf = self.base
        if not mf.converged or self.mol is not mf.mol:
            raise ValueError('converge the pressure SCF first, then construct its Hessian')
        if atmlst is None:
            atmlst = self.atmlst
        if atmlst is not None:
            idx = np.asarray(atmlst)
            if (idx.ndim != 1 or idx.dtype.kind not in 'iu' or len(np.unique(idx)) != len(idx)
                    or not idx.size or idx.min() < 0 or idx.max() >= self.mol.natm):
                raise ValueError('atmlst must contain distinct atom indices')
        model = mf.with_pressure
        _check_scf(mf, mo_energy, mo_coeff, mo_occ)
        settings = {key: getattr(self, key) for key in self._settings}
        self.de_pressure = self.de = self.response_residual = None
        settings['solve_mo1'] = checked_solver(self)
        xp = array_module(mf.mo_coeff)
        v = grid1 = reaction = None
        grid2 = 0.
        if model.gostshyp:
            dm = mf.make_rdm1()
            partial, v = model.fixed_derivatives(dm)

            def reaction(total):
                return model.response(dm, total)
        else:
            partial = model.pv*GPA*volume_hessian(model)
        if getattr(self, 'grid_response', False):
            if xp is np:
                from ._pressure_grid import motion
                grid2, grid1 = motion(mf)
                settings['grid_response'] = False
            elif 'grid_response' not in settings or mf.small_rho_cutoff > 1.e-20:
                # The native moving-grid Hessian rebuilds whole atomic grids.
                raise NotImplementedError('GPU pressure Hessians need grid response support '
                                          'and no density pruning (small_rho_cutoff=0)')
        if xp is not np:
            gpu_response(self.inner, mf, settings, reaction)
        if v is not None or grid1 is not None:
            h1 = settings.get('make_h1', self.inner.make_h1)
            settings['make_h1'] = _with_fock(h1, mf, v, grid1)
        # Evaluate all coordinates before taking subblocks. Some backends
        # require all atoms or silently disregard a subset.
        # GPU4PySCF normally solves CPKS on a coarser, independent SG-1
        # grid. A derivative of the discrete SCF energy needs the SCF grid.
        response = {'cphf_grids': mf.grids} if xp is not np and hasattr(mf, 'xc') else {}
        with lib.temporary_env(self.inner, base=mf, atmlst=None, **settings):
            with lib.temporary_env(mf, **response):
                h = self.inner.kernel(mo_energy, mo_coeff, mo_occ)+grid2
        if self.response_residual is None:
            raise RuntimeError('the backend bypassed the pressure CPHF/CPKS solve')
        if atmlst is not None:
            h, partial = h[np.ix_(idx, idx)], partial[np.ix_(idx, idx)]
        self.de_pressure = partial
        self.de = h+partial
        return self.de

    hess = kernel
