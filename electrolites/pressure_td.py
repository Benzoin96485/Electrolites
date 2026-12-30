"""Spin-conserving electronic excitations and relaxed derivatives at fixed pressure.

Use solve() on a pressure.attach() SCF. Only static sphere and SvdW-DROP
surfaces are supported. Electronic response includes the GOSTSHYP density
kernel; gradients and pressure slopes also include its density derivative.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from . import (_pressure_hessian, _td_reference, _td_resolvent, _td_response,
               _tda_cpcm, _utd_response, _utd_second, excited_population,
               pressure, soc_td, triplet_grad, utd_cpcm)
from ._population import array_module, host
from ._td_pressure import Field

__all__ = ['PressureTD', 'solve', 'analyze', 'slopes', 'tait', 'kernel']


def _positive(value):
    return isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value) and value > 0


def _check(mf):
    if not isinstance(mf, pressure.SCFWithPressure):
        raise TypeError('use pressure.attach before the pressure SCF')
    if not mf.converged or mf.e_tot is None or not np.isfinite(float(mf.e_tot)):
        raise ValueError('converge the pressure SCF first')
    m = mf.with_pressure
    _pressure_hessian._check_model(m)
    _pressure_hessian._check_scf(mf, None, None, None)
    if m.mol is not mf.mol or m.surface is None or m._built_for != m._parameters():
        raise ValueError('stale pressure surface, rebuild and converge again')
    if (mf.mol.has_ecp() or getattr(mf.mol, 'pseudo', None)
            or any('ROHF' in t.__name__ or 'ROKS' in t.__name__ for t in type(mf).__mro__)):
        raise NotImplementedError('use all-electron RHF, RKS, UHF or UKS')
    xp = array_module(mf.mo_coeff)
    if xp is not np and mf.mo_coeff.device.id != xp.cuda.runtime.getDevice():
        raise ValueError('activate the GPU holding the pressure orbitals')
    return xp


def _driver(mf, tda, unrestricted, singlet, equilibrium, optical):
    """Use native TDA or full TD containers only for orbitals and amplitudes."""
    mf = mf.undo_pressure()
    gpu = array_module(mf.mo_coeff) is not np
    pcm = getattr(mf, 'with_solvent', None)
    if (pcm is None and (equilibrium or optical is not None)) or (equilibrium and optical is not None):
        raise ValueError('optical requires nonequilibrium C-PCM and equilibrium requires C-PCM')
    if not tda and hasattr(mf, 'xc'):
        # The pure KS convenience driver can return a squared Casida action.
        if gpu:
            from gpu4pyscf.tdscf import rks, uks
        else:
            from pyscf.tdscf import rks, uks
        td = (uks if unrestricted else rks).TDDFT(mf)
        if pcm is not None:
            if gpu:
                from gpu4pyscf.solvent.tdscf.pcm import make_tdscf_object as wrap
            else:
                from pyscf.solvent._attach_solvent import _for_tdscf as wrap
            td = wrap(td, equilibrium_solvation=equilibrium)
    else:
        driver = mf.TDA if tda else mf.TDHF
        td = driver() if pcm is None else driver(equilibrium_solvation=equilibrium)
    if not unrestricted:
        td.singlet = singlet
    td.frozen = None
    if pcm is None:
        return td, td, None
    if not equilibrium:
        optical = 1.3328**2 if optical is None else optical
        if not _positive(optical) or optical < 1.:
            raise ValueError('optical dielectric must be finite and at least one')
        td.with_solvent.eps = float(optical)
        td.with_solvent.build()
    bare, solvent = _tda_cpcm.prepare(td, unrestricted=unrestricted)
    return td, bare, solvent


def _workspace(mf, pairs, field, tda, block_size, max_memory):
    n, g = mf.mol.nao, len(field.model._active)
    kind, exchange = _td_response._functional(mf)
    work = _td_reference._workspace(mf, pairs, kind, block_size, False, bool(exchange), 80,
                                    full=not tda)
    # Dense transition and orbital blocks, eigensystem and AO work batches.
    work += 8.e-6*(24*pairs**2 + (168+12*min(pairs, 32))*n*n)
    # Packed pressure integrals and a host block of their first derivatives.
    work += 8.e-6*g*(n*(n+1)+32+4*min(pairs, 32))
    work += min(.2*field.model.max_memory, 8.e-6*12*n*n*g)
    if field.pcm is not None:
        work += field.pcm.workspace(False)
    if work > max_memory:
        raise MemoryError(f'estimated pressure TD workspace {work:.1f} MB exceeds max_memory')
    if field.xp is not np:
        from . import _tda_gpu
        _tda_gpu.check_memory(work)
    return work


def _check_fock(mf, c, xp):
    t = c.swapaxes(-1, -2)
    if not xp.allclose(t @ mf.get_ovlp() @ c, xp.eye(mf.mol.nao), rtol=0., atol=1.e-8):
        raise ValueError('nonorthonormal pressure orbitals')
    dm = mf.make_rdm1()
    vhf = mf.get_veff(mf.mol, dm)
    f = mf.get_fock(dm=dm, vhf=vhf)
    err = float(xp.abs(t @ f @ c-xp.eye(mf.mol.nao)*xp.asarray(mf.mo_energy)[..., None, :]).max())
    if not err < 1.e-6:
        raise ValueError(f'stale or unconverged pressure orbitals, Fock error {err:.3g}')
    return err


@dataclass(frozen=True, repr=False)
class PressureTD:
    """Computed energies (Eh) and signed amplitudes on the reference backend.

    This is a result object, with no vacuum TD restart or gradient shortcuts.
    The private derivative driver retains one extra root for isolation checks.
    """
    mol: object
    e: object
    xy: tuple
    tda: bool
    singlet: bool | None
    workspace_mb: float
    fock_residual: float
    _bare: object
    _original: object
    _field: Field
    _space: object
    _block_size: int
    _scf_energy: float
    _parameters: tuple

    def _check(self):
        m, pcm = self._field.model, self._field.pcm
        if m.surface is not self._field.surface or m._parameters() != self._parameters:
            raise ValueError('stale pressure reference, solve again')
        if pcm is not None:
            if (pcm.surface is not pcm.pcm.surface or pcm.pcm.eps < 1.
                    or 1.-1./pcm.pcm.eps != pcm.static):
                raise ValueError('stale C-PCM reference, solve again')
        if self._field.xp is not np:
            xp = self._field.xp
            if self.e.device.id != xp.cuda.runtime.getDevice():
                raise ValueError('activate the GPU holding the pressure roots')

    def transition_dipole(self):
        """Electronic length moments (a.u.) in the absence of local-field factors."""
        self._check()
        xp = self._field.xp
        if self.singlet is False:
            return np.zeros((len(self.e), 3))
        c, occ = self._bare._scf.mo_coeff, host(self._bare._scf.mo_occ)
        r = xp.asarray(self.mol.intor_symmetric('int1e_r', comp=3))
        moments = xp.zeros((len(self.e), 3))
        for i in range(2 if self.singlet is None else 1):
            a, f = (c[i], occ[i]) if self.singlet is None else (c, occ)
            ov = a[:, f > 0].T @ r @ a[:, f == 0]
            for j, (x, y) in enumerate(self.xy):
                if self.singlet is None:
                    amp = x[i] if self.tda else x[i]+y[i]
                else:
                    amp = 2*x if self.tda else 2*(x+y)
                moments[j] += xp.einsum('xij,ij->x', ov, amp)
        return host(moments)

    def oscillator_strength(self):
        """Electric-dipole oscillator strengths in the length gauge."""
        return (2./3.)*host(self.e)*(self.transition_dipole()**2).sum(axis=1)



def solve(mf, *, nstates=1, tda=True, singlet=None, equilibrium=False, optical=None,
          max_memory=None, block_size=512):
    """Solve dense TDA or stable full TD in a static pressure cavity.

    For RHF/RKS, singlet defaults to True. Leave it unset for UHF/UKS.
    With C-PCM, optical is the transition dielectric (default 1.3328**2).
    Set equilibrium=True for the static dielectric in both channels.
    """
    xp = _check(mf)
    if max_memory is None:
        max_memory = mf.max_memory
    if (not _positive(max_memory) or not _positive(mf.max_memory)
            or any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1
                   for v in (nstates, block_size))):
        raise ValueError('use a positive finite memory limit and positive integer counts')
    if any(not isinstance(v, (bool, np.bool_)) for v in (tda, equilibrium)):
        raise ValueError('tda and equilibrium must be boolean')
    occ = host(mf.mo_occ)
    c, n = xp.asarray(mf.mo_coeff), mf.mol.nao
    unrestricted = occ.ndim == 2
    if unrestricted:
        if singlet is not None:
            raise ValueError('omit singlet for UHF or UKS')
        if tuple(occ.sum(axis=1)) != mf.mol.nelec or c.shape != (2, n, n):
            raise ValueError('complete occupied and virtual orbitals required for both spins')
        pairs = sum(k*(n-k) for k in mf.mol.nelec)
    else:
        if singlet is None:
            singlet = True
        if not isinstance(singlet, (bool, np.bool_)):
            raise ValueError('singlet must be boolean for a restricted reference')
        singlet = bool(singlet)
        if c.shape != (n, n):
            raise ValueError('requires a complete restricted orbital basis')
        no = int(np.count_nonzero(occ))
        pairs = no*(n-no)
    if nstates > pairs:
        raise ValueError(f'nstates exceeds {pairs} occupied-virtual pairs')
    original, bare, pcm = _driver(mf, tda, unrestricted, singlet, equilibrium, optical)
    base = bare._scf
    _td_response._check_environment(bare)
    if not unrestricted:
        soc_td._reference(base)
        if xp is not np:
            from . import _tda_gpu
            _tda_gpu.check_reference(bare, tda_only=False)
    elif xp is not np:
        from gpu4pyscf.scf.uhf import UHF
        if not isinstance(base, UHF) or c.dtype != xp.float64:
            raise NotImplementedError('requires native double precision UHF/UKS on GPU')
    field = Field(mf.with_pressure, mf.make_rdm1(), pcm)
    work = _workspace(base, pairs, field, tda, block_size, max_memory)
    residual = _check_fock(mf, c, xp)
    if pcm is not None:
        pcm.build()
        pcm.check_ground(base)
    if unrestricted:
        space = _utd_second.Space(base, c, occ, field)
        a, b = space.a, space.b

        def unpack(vec):
            return (0, 0) if vec is None else tuple(u.T for u in space.split(vec))
    else:
        space = None
        a, b = _td_resolvent.orbital_blocks(base, singlet, field)

        def unpack(vec):
            return 0 if vec is None else vec.reshape(n-no, no).T/np.sqrt(2.)
    count = min(nstates+1, pairs)
    e, x, y = soc_td._diagonalize(a, b, tda, count, xp, 1.e-8)
    bare.e, bare.nstates, bare.converged = e, count, np.ones(count, dtype=bool)
    bare.xy = [(unpack(x[:, i]), unpack(None if tda else y[:, i])) for i in range(count)]
    return PressureTD(mf.mol, e[:nstates], tuple(bare.xy[:nstates]), bool(tda), singlet, work,
                      residual, bare, original, field, space, block_size,
                      float(mf.e_tot), field.model._parameters())


def _restricted(result, state, gradient, grid_response, root_tol):
    td, field = result._bare, result._field
    amps = _td_response._amplitudes(td, state)
    xp, occ, _, plus, _, _ = amps
    c = td._scf.mo_coeff
    q = 2*c[:, occ == 0] @ plus @ c[:, occ > 0].T if result.singlet else xp.zeros_like(field.dm)
    r = _td_response.quadratic(td, amps, block_size=result._block_size, root_tol=root_tol,
                               solvent=field, extra_source=field.third(q))
    grad = triplet_grad._contract(td, r, result._block_size, grid_response) if gradient else None
    return r.ground, r.difference, q, r.orbital_residual, r.root_residual, grad


def _unrestricted(result, state, gradient, grid_response, root_tol):
    td, field = result._bare, result._field
    fixed, c, occ, keep, amps, tda = excited_population._fixed(td, state)
    t = fixed['transition']
    q = t.sum(axis=0)
    z, residual, err, w = _utd_response.correction(
        td, state, c, occ, keep, amps, tda, fixed, solvent=field, derivatives=True,
        block_size=result._block_size, root_tol=root_tol, orbital_solver=result._space.solve,
        extra_source=field.third(q))
    ground, diff = fixed['ground'], fixed['difference']+z
    grad = utd_cpcm._contract(td, ground, diff, t, w, result._block_size, grid_response) if gradient else None
    return ground, diff, q, residual, err, grad


def _dielectric(field, z, q, info):
    """Differentiate -(1-1/epsilon) times the stationary surface contraction."""
    pcm, xp = field.pcm, field.xp
    rows = xp.stack((field.dm, z, .5*(q+q.T)))
    v = xp.einsum('ijg,kij->kg', pcm.b, rows)
    v[0] += pcm.pcm.v_grids_n
    u, t = pcm.solve(v[[0, 2]])
    info.update(d_ground=-.5*float(v[0] @ u)/info['eps']**2,
                d_difference=-float(v[1] @ u)/info['eps']**2,
                d_transition=-float(v[2] @ t)/info['transition_eps']**2)


def tait(solvent, gpa):
    """Static and optical dielectric constants, slopes and curvatures at 25 °C.

    For methylcyclohexane (MCH) or acetonitrile (ACN), use the continuous
    Tait fits and Lorentz-Lorenz model in Pausch, SI Eqs. 1–6, DOI
    10.1021/acs.jpclett.5c03809.s001. Pressure is in GPa. Slopes are per GPa
    and curvatures are second derivatives per GPa squared.
    Check the liquid range separately. The experimental values themselves
    can differ from the fits. No SCF, model or geometry is modified.
    """
    # eps(1 bar), n(1 bar), A, B, A', B', static and density data limits (bar).
    fits = {'MCH': (2.020, 1.423, .064507, 994.857, .096093, 891.728, 4000, 4500),
            'ACN': (35.95, 1.344, .108504, 945.188, .101659, 917.660, 3000, 3000)}
    if not isinstance(solvent, str) or solvent.upper() not in fits:
        raise ValueError('select MCH or ACN for the 25 °C Tait fit')
    if not _positive(gpa) or not .0001 <= gpa <= .6:
        raise ValueError('use a pressure in the tabulated interval [0.0001, 0.6] GPa')
    eps, n, a, b, ar, br, limit, rho_limit = fits[solvent.upper()]
    p = 1.e4*float(gpa)

    def relative(u, v):
        ratio = 1./(1.-u*np.log1p((p-1.)/(1.+v)))
        slope = ratio**2*1.e4*u/(v+p)
        return ratio, slope, slope*(2.*slope/ratio-1.e4/(v+p))

    f, df, ddf = relative(a, b)
    rho, drho, ddrho = relative(ar, br)
    k = (n*n-1.)/(n*n+2.)
    c = rho*k
    return dict(eps=eps*f, optical=(1.+2.*c)/(1.-c), static_slope=eps*df,
                optical_slope=3.*k*drho/(1.-c)**2, static_curvature=eps*ddf,
                optical_curvature=3.*k*ddrho/(1.-c)**2+6.*(k*drho)**2/(1.-c)**3,
                static_extrapolated=p > limit,
                optical_extrapolated=p > rho_limit)


def slopes(analysis, *, gostshyp=1., pv=1., static=0., optical=0.):
    """Total, ground and excitation slopes along a specified pressure path.

    Pass the rates of change of GOSTSHYP pressure, pV pressure and the
    static and optical dielectric constants per GPa. Both pressure rates
    default to unity. Set either to zero to disable that contribution.
    Under equilibrium solvation, static includes the transition channel.
    The cavity has no explicit pressure dependence at fixed geometry.
    """
    if any(isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v)
           for v in (gostshyp, pv, static, optical)):
        raise ValueError('finite real pressure and dielectric slopes required')
    p = analysis['pressure']
    ground = pv*p['d_pv']+gostshyp*p['d_ground']
    excitation = gostshyp*p['d_excitation']
    if static or optical:
        pcm = analysis.get('cpcm')
        if pcm is None or (pcm['equilibrium'] and optical):
            raise ValueError('dielectric slopes must match the C-PCM response channels')
        ground += static*pcm['d_ground']
        excitation += static*pcm['d_difference']
        excitation += (static if pcm['equilibrium'] else optical)*pcm['d_transition']
    return dict(ground=ground, excitation=excitation, total=ground+excitation)


def analyze(result, state=1, *, gradient=True, grid_response=True, min_gap=1.e-7,
            root_tol=1.e-6):
    """Relax an isolated one-based root and return total and excitation pressure slopes.

    Derivatives are in Eh/GPa with independent pV and GOSTSHYP pressures.
    Dielectric constants, radii and cavity parameters are fixed. The optional
    nuclear gradient is in Eh/bohr. Dipoles are at the coordinate origin.
    """
    if not isinstance(result, PressureTD):
        raise TypeError('supply a result from pressure_td.solve')
    if isinstance(state, bool) or not isinstance(state, Integral) or not 1 <= state <= len(result.e):
        raise ValueError('choose a computed one-based state')
    if (not _positive(min_gap) or not _positive(root_tol)
            or any(not isinstance(v, (bool, np.bool_)) for v in (gradient, grid_response))):
        raise ValueError('use positive finite tolerances and boolean gradient switches')
    result._check()
    bare, field = result._bare, result._field
    xp = field.xp
    energy = _td_response._energy(bare, state)
    other = np.delete(host(bare.e), state-1)
    gap = float(np.min(abs(other-energy), initial=np.inf))
    if gap < min_gap:
        raise ValueError(f'pressure root is not isolated, separation {gap:.6g} Eh')
    calculate = _unrestricted if result.singlet is None else _restricted
    ground, diff, q, residual, err, grad = calculate(result, state, gradient, grid_response, root_tol)
    z = diff.sum(axis=0) if result.singlet is None else diff
    details = field.explicit(z, q, gradient=gradient)
    mol = result.mol
    with mol.with_common_orig((0., 0., 0.)):
        r = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    dipole = mol.atom_charges() @ mol.atom_coords()-host(xp.einsum('xij,ji->x', r, field.dm+z))
    out = dict(state=int(state), tda=result.tda, singlet=result.singlet, energy=result._scf_energy+energy,
               excitation=energy, separation=gap, density=ground+diff, difference=diff, dipole=dipole,
               pressure=details, orbital_residual=residual, root_residual=err, fock_residual=result.fock_residual,
               workspace_mb=result.workspace_mb, backend='cpu' if xp is np else 'gpu')
    if xp is not np:
        out.update(device=int(r.device.id), host_terms=['pressure_integrals', 'surface_moments',
                                                       'dipole_integrals'])
        if gradient:
            out['host_terms'].extend(['nuclear_repulsion', 'surface_derivatives', 'gradient_assembly'])
    if gradient:
        g, grid = grad
        out.update(gradient=g+details['gradient'], grid_gradient=grid)
    pcm = field.pcm
    if pcm is not None:
        terms = pcm.details(result._original, q)
        _dielectric(field, z, q, terms)
        if gradient:
            parts = pcm.first(field.dm, z, q/np.sqrt(2.), components=True, split=True)
            out['gradient'] += parts['gradient']
            terms.update(parts)
        out['cpcm'] = terms
    if not np.isfinite(dipole).all() or (gradient and not np.isfinite(out['gradient']).all()):
        raise RuntimeError('nonfinite relaxed pressure response')
    return out


def kernel(result, state=1, **kwargs):
    """Total derivative with respect to nuclear coordinates in Eh/bohr."""
    return analyze(result, state, gradient=True, **kwargs)['gradient']
