"""Electronic circular dichroism: rotatory strengths of closed-shell TD
states on the GPU (roadmap M1, first queue item 7, "basic ECD").

For RHF/RKS TDA (CIS / Tamm-Dancoff) and TDDFT (RPA) singlet states, with
the transition moments from GPU4PySCF's ``_contract_multipole`` (device
contractions of the AO integrals with the amplitudes):

* electric transition dipole, length form ``d_n = <0|r|n>`` (from
  ``X + Y``);
* velocity form ``v_n = <0|nabla|n>`` (from ``X - Y``), so that
  ``d_n = v_n / omega_n`` for exact states (hypervirial relation);
* magnetic transition dipole ``l_n = Im <0|L|n>``, ``L = (r - O) x p``,
  (from ``X - Y``), about the gauge origin ``O``.

With ``mu = -r`` and ``m = -L/2`` (atomic units, ``mu_B = 1/2``), the
rotatory strength ``R_n = Im(<0|mu|n> . <n|m|0>)`` is

* length gauge: ``R_n = -1/2 d_n . l_n``.  Moving the origin by ``a``
  changes ``l_n`` by a term along ``a x v_n``, so ``R_n`` changes by a
  multiple of ``d_n . (a x v_n)``: origin dependent unless ``d_n`` and
  ``v_n`` are parallel (complete basis);
* velocity gauge: ``R_n = -1/2 (v_n / omega_n) . l_n``, origin independent
  in any basis (``v_n . (a x v_n) = 0``).

Units: ``R`` in atomic units ``e^2 a_0 hbar / m_e`` and in the customary
``10^-40 esu^2 cm^2`` (1 a.u. = 471.44 x 10^-40 cgs, i.e. 235.72 with
``R = d . L``).  Gauge origin: ``origin='charge'`` (default, the centre
of nuclear charge, as PySCF's ``transition_magnetic_dipole``), ``'mass'``
(the centre of mass with average atomic masses, ORCA's default), or a point
in bohr.  The velocity-gauge values and the oscillator strengths do not
depend on it.

ORCA 6 freezes the core orbitals in CIS/TDDFT by default; compare with
``! NoFrozenCore`` (this module, like GPU4PySCF's TD, correlates all
orbitals).

For spin-conserving UHF/UKS rotatory strengths use
``ops.analyze(td, multipoles=True)`` or ``xas.analyze`` with spin windows.

For the full semiclassical interaction use ``semiclassical=True``
with ``ops.analyze``, ``ops.transient`` or ``xas.analyze``, then
``spectrum(lines, grid_ev, gauge='semiclassical')``. The
``rotatory_strengths`` driver here is limited to the singlet dipoles
above.

    from electrolites import ecd
    td = mf.TDDFT().set(nstates=10).run()
    out = ecd.rotatory_strengths(td)          # length and velocity gauge
"""
import numpy as np

from pyscf.data import nist
from pyscf.lib import logger

__all__ = ['rotatory_strengths', 'spectrum', 'gauge_origin', 'AU2CGS_R']

#: 1 a.u. of rotatory strength (e a0 * e hbar / m_e) in 1e-40 esu^2 cm^2
AU2CGS_R = (nist.E_CHARGE * nist.LIGHT_SPEED_SI * 10 * nist.BOHR_SI * 100
            * 2 * nist.BOHR_MAGNETON * 1e3 * 1e40)


def _charge_center(mol):
    z = mol.atom_charges()
    return np.einsum('z,zx->x', z, mol.atom_coords()) / z.sum()


def gauge_origin(mol, origin='charge'):
    """``'charge'`` (centre of nuclear charge), ``'mass'`` (centre of
    mass, average atomic masses) or a point in bohr."""
    if origin is None or (isinstance(origin, str) and origin == 'charge'):
        return _charge_center(mol)
    if isinstance(origin, str):
        if origin != 'mass':
            raise ValueError(f'gauge origin {origin!r}: charge, mass or a '
                             'point (bohr)')
        m = mol.atom_mass_list(isotope_avg=True)
        return m @ mol.atom_coords() / m.sum()
    return np.asarray(origin, float).reshape(3)


def _check(td):
    import cupy as cp
    mf = td._scf
    occ = np.asarray(cp.asnumpy(cp.asarray(mf.mo_occ)))
    if occ.ndim != 1 or np.any((occ > .5) & (occ < 1.5)):
        raise NotImplementedError('ECD: closed-shell RHF/RKS TD states only')
    if not getattr(td, 'singlet', True):
        raise ValueError('ECD: triplet states have no electric dipole '
                         'transition moments in a spin-free treatment')
    if getattr(td, 'frozen', None):
        raise NotImplementedError('ECD: frozen orbitals')
    if td.xy is None:
        raise RuntimeError('run the TD calculation first')


def rotatory_strengths(td, origin='charge', states=None, verbose=None):
    """Rotatory strengths of the states of a converged RHF/RKS TDA/TDDFT.

    Returns a dict (host arrays, one entry per state): ``e`` (excitation
    energies, Eh), ``e_ev``, ``d`` (``<0|r|n>``), ``v`` (``<0|nabla|n>``),
    ``l`` (``Im <0|L|n>`` about ``origin``), ``R_length`` / ``R_velocity``
    (a.u.), ``R_length_cgs`` / ``R_velocity_cgs`` (1e-40 esu^2 cm^2),
    ``f_length`` / ``f_velocity`` (oscillator strengths) and ``origin``."""
    import cupy as cp
    _check(td)
    mol = td.mol
    log = logger.new_logger(td, verbose)
    t0 = log.init_timer()
    if mol.has_ecp() or getattr(mol, 'pseudo', None):
        raise NotImplementedError('ECD: the velocity and magnetic dipoles '
                                  'need the [r, V_ECP] commutator')
    o = gauge_origin(mol, origin)
    xy = td.xy if states is None else [td.xy[i] for i in states]
    e = np.asarray(cp.asnumpy(cp.asarray(td.e)))
    if states is not None:
        e = e[list(states)]
    with mol.with_common_orig(_charge_center(mol)):
        r_ints = mol.intor_symmetric('int1e_r', comp=3)
    d = np.asarray(td._contract_multipole(r_ints, hermi=True, xy=xy))
    # int1e_ipovlp = (nabla mu | nu) = -<mu|nabla|nu>
    p_ints = mol.intor('int1e_ipovlp', comp=3, hermi=0)
    v = -np.asarray(td._contract_multipole(p_ints, hermi=False, xy=xy))
    # int1e_cg_irxp = <mu| (r - O) x nabla |nu> = i <mu|L|nu>  (real,
    # antisymmetric); Im <0|L|n> = -<0|(r - O) x nabla|n>
    with mol.with_common_orig(o):
        l_ints = mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    lm = -np.asarray(td._contract_multipole(l_ints, hermi=False, xy=xy))
    r_len = -.5 * np.einsum('nx,nx->n', d, lm)
    r_vel = -.5 * np.einsum('nx,nx->n', v, lm) / e
    out = dict(e=e, e_ev=e * nist.HARTREE2EV, d=d, v=v, l=lm,
               R_length=r_len, R_velocity=r_vel,
               R_length_cgs=r_len * AU2CGS_R, R_velocity_cgs=r_vel * AU2CGS_R,
               f_length=2. / 3 * e * np.einsum('nx,nx->n', d, d),
               f_velocity=2. / 3 / e * np.einsum('nx,nx->n', v, v),
               origin=o)
    log.timer('ECD rotatory strengths', *t0)
    for n in range(len(e)):
        log.note('state %2d  %8.4f eV  f(len) %.6f  R(len) %10.4f  R(vel) '
                 '%10.4f  (1e-40 cgs)', n + 1, out['e_ev'][n],
                 out['f_length'][n], out['R_length_cgs'][n],
                 out['R_velocity_cgs'][n])
    return out


def spectrum(res, grid_ev, sigma_ev=0.2, gauge='velocity'):
    """Gaussian-broadened ECD spectrum, ``Delta epsilon`` in L mol^-1 cm^-1
    on ``grid_ev`` (eV), from :func:`rotatory_strengths` or OPS lines.
    For finite-wavelength ECD use gauge='semiclassical' with plane-wave results.
    ``Delta eps(E) = E / (22.94 * sqrt(pi) * sigma) * sum_n R_n
    exp(-((E - E_n) / sigma)^2)`` with ``E`` in eV and ``R`` in 1e-40 cgs
    (Diedrich and Grimme, JPCA 107, 2524 (2003))."""
    grid = np.asarray(grid_ev, float)
    r = res['R_%s_cgs' % gauge]
    energy = res['e_ev'] if 'e_ev' in res else res['energy_ev']
    g = np.exp(-((grid[:, None] - np.asarray(energy)[None]) / sigma_ev)**2)
    return grid / (22.94 * np.sqrt(np.pi) * sigma_ev) * (g @ r)
