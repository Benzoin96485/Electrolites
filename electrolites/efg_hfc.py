"""Electric field gradients and first-order hyperfine couplings (Fermi
contact and spin dipolar) on the GPU (roadmap M1, first queue item 5).

Both nonrelativistic properties are one-electron expectation values of the total and of
the spin density, and come from one device integral: GPU4PySCF's
``int1e_grids_ipip2`` contracted with a density gives, at every nucleus
``K`` at once, ``M_ab(K) = sum P_{mu nu} <mu| d_a d_b 1/|r - R_K| |nu>``
including its contact term, ``tr M = -4 pi rho(R_K)``.

Conventions (the same as pyscf-properties ``prop.efg`` / ``prop.hfc``):

* EFG tensor (atomic units, E_h / (e a_0^2)):
  ``V = V_nuc - (M - tr(M)/3)``, with ``V_nuc`` the field gradient of the
  other nuclei.  Principal values ordered ``|V_zz| >= |V_yy| >= |V_xx|``,
  asymmetry ``eta = (V_xx - V_yy) / V_zz`` (between 0 and 1), nuclear
  quadrupole coupling ``C_Q = e^2 q Q / h = V_zz Q * 234.9647... MHz`` with
  ``Q`` in barn: the isotope and ``|Q|`` of
  ``pyscf.data.nucprop.ISOTOPE_QUAD_MOMENT`` (Stone, ADNDT 2016), which
  stores magnitudes only, with the sign restored from :data:`NEGATIVE_Q`
  (Pyykkö, Mol. Phys. 116, 1328 (2018)), unless ``quad_moments`` gives it.
  Mössbauer: for 57Fe the quadrupole splitting
  ``Delta E_Q = (e Q V_zz / 2) sqrt(1 + eta^2/3)`` is reported as a
  magnitude in mm/s, with ``Q`` of the 3/2 excited state (0.16 b by
  default) and ``1 mm/s = E_gamma / (h c) = 11.6245 MHz`` (14.4125 keV).
  ORCA 7.0.0 converts with 11.6 MHz per mm/s, about 0.21 % larger
  splittings in velocity units. See electrolites.mossbauer for
  calibrated isomer shifts and spectra.
* Hyperfine tensor (MHz), for ``H = S . A . I`` with the ground-state spin
  ``S`` (``mol.spin / 2``):
  ``A = alpha^2 (g_e / 2) g_N (m_e / 2 m_p) / (2 S) * F``, with
  ``F = M_s - tr(M_s) I`` of the spin density, i.e. ``F = (8 pi / 3)
  rho_s(R) I + T`` (Fermi contact plus the traceless spin-dipolar tensor
  ``T``).  Returns ``A_iso = tr A / 3`` (Fermi contact), ``A_dip = A -
  A_iso I`` (spin dipolar) and ``A`` itself; ``g_N`` of the default isotope
  of ``pyscf.data.nucprop.ISOTOPE_GYRO`` unless given.  No spin-orbit
  (PSO) term: second-order SOC contributions are a separate deliverable.
  With scalar_rel, the hyperfine operators instead come from magnetic_pc.

    from electrolites import efg_hfc
    efg_hfc.efg(mf)          # every atom
    efg_hfc.hfc(mf_uks, atoms=[0])
    efg_hfc.gradients(mf_uks, atoms=[0])  # analytic nuclear derivatives
"""
import numpy as np

from pyscf.data import nist
from pyscf.data.nucprop import ISOTOPE_QUAD_MOMENT
from pyscf.lib import logger

from . import nuclear_isotopes as ni

__all__ = ['field_gradient_integrals', 'efg', 'hfc', 'quadrupole_moment',
           'gradients', 'efg_grad', 'hfc_grad']

#: e * (E_h / (e a0^2)) * 1 barn / h, in MHz
AU_BARN_TO_MHZ = nist.E_CHARGE * nist.AUEFG / nist.PLANCK * 1e-6 * 1e-28
#: 57Fe Mossbauer gamma energy (keV) and the 3/2 state's quadrupole (barn)
FE57_EGAMMA_KEV = 14.4125
FE57_Q_EXCITED = 0.16
#: (Z, isotope) with a negative quadrupole moment among the default isotopes
#: of ``pyscf.data.nucprop.ISOTOPE_QUAD_MOMENT`` (which lists |Q|)
NEGATIVE_Q = frozenset({(3, 7), (8, 17), (16, 33), (17, 35), (20, 43),
                        (21, 45), (24, 53), (29, 63), (32, 73), (40, 91),
                        (41, 93), (42, 95), (53, 127), (54, 131), (55, 133),
                        (83, 209)})


def quadrupole_moment(z):
    """(isotope, I, Q in barn, signed) of element ``z``'s default
    quadrupolar isotope."""
    iso, spin_i, q = ISOTOPE_QUAD_MOMENT[z]
    return iso, spin_i, (-q if (z, iso) in NEGATIVE_Q else q)


def _atoms(mol, atoms):
    return list(range(mol.natm)) if atoms is None else [int(a) for a in atoms]


def field_gradient_integrals(mol, dm, atoms=None):
    """``M_ab(K)`` for the AO density ``dm`` at the listed nuclei:
    host array ``(len(atoms), 3, 3)`` including the contact term. A NumPy
    density (a CPU mean field) uses libcint on the host."""
    if isinstance(dm, np.ndarray):
        return np.array([_host_field_gradient(mol, dm, k) for k in _atoms(mol, atoms)])
    import cupy as cp
    from gpu4pyscf.gto.int3c1e_ipip import int1e_grids_ipip2
    atoms = _atoms(mol, atoms)
    xyz = mol.atom_coords()[atoms]
    m = cp.asnumpy(int1e_grids_ipip2(mol, xyz, dm=cp.asarray(dm)))
    return np.ascontiguousarray(m.reshape(3, 3, len(atoms)).transpose(2, 0, 1))


def _host_field_gradient(mol, dm, k):
    """Second derivatives of 1/r from those of the orbitals, by parts."""
    with mol.with_rinv_origin(mol.atom_coord(k)):
        m = np.einsum('xij,ij->x', mol.intor('int1e_ipiprinv', comp=9), dm)
        m += np.einsum('xij,ij->x', mol.intor('int1e_iprinvip', comp=9), dm)
    m = m.reshape(3, 3)
    return m + m.T


def _nuclear_efg(mol, k):
    mask = np.ones(mol.natm, dtype=bool)
    mask[k] = False
    dr = mol.atom_coords()[mask] - mol.atom_coord(k)
    d = np.linalg.norm(dr, axis=1)
    rr = 3 * np.einsum('ix,iy->ixy', dr, dr) - np.eye(3) * (d**2)[:, None,
                                                                   None]
    return np.einsum('i,ixy->xy', mol.atom_charges()[mask] / d**5, rr)


def _principal(v):
    e, pas = np.linalg.eigh(v)
    order = np.argsort(abs(e))                    # |Vxx| <= |Vyy| <= |Vzz|
    e, pas = e[order], pas[:, order]
    eta = (e[0] - e[1]) / e[2] if abs(e[2]) > 1e-12 else 0.
    return e, pas, eta


def _total_dm(dm):
    return dm if dm.ndim == 2 else dm[0] + dm[1]


def efg(mf, atoms=None, dm=None, quad_moments=None, verbose=None):
    """EFG tensors at the listed nuclei (default all).

    ``quad_moments`` maps an atom index or symbol to Q (barn) or an
    Isotope record from nuclear_isotopes.select.
    Returns a list of dicts: ``atom``, ``symbol``, ``V`` (3x3, a.u.),
    ``V_el`` / ``V_nuc`` (its parts), ``principal`` (Vxx, Vyy, Vzz), ``axes``,
    ``eta``, ``rho0`` (contact density in bohr^-3), ``isotope``, ``I``,
    ``Q`` and ``C_Q_MHz`` (``None`` when
    ``I <= 1/2``); 57Fe also gets ``mossbauer_dEQ_mm_s`` (magnitude) and
    ``mossbauer_e2qQ_MHz`` (signed, with the excited-state Q).  A mean field from
    ``scalar_rel.scalar_relativistic`` uses picture-change corrected operators.
    """
    mol = mf.mol
    atoms = _atoms(mol, atoms)
    if dm is None:
        dm = mf.make_rdm1()
    scalar = getattr(mf, 'with_x2c', None)
    if hasattr(scalar, 'field_gradient'):         # DKH/X2C picture change (scalar_rel)
        m = scalar.field_gradient(dm, atoms)
    else:
        m = field_gradient_integrals(mol, _total_dm(dm), atoms)
    return _efg_records(mol, atoms, m, quad_moments, logger.new_logger(mf, verbose))


def _efg_records(mol, atoms, m, quad_moments, log):
    """Apply the same charge signs, isotope data and principal-axis ordering."""
    out = []
    for k, mk in zip(atoms, m):
        v_el = -(mk - np.eye(3) * np.trace(mk) / 3)
        v_nuc = _nuclear_efg(mol, k)
        v = v_nuc + v_el
        e, pas, eta = _principal(v)
        z = int(mol.atom_charge(k) + mol.atom_nelec_core(k))
        symb = mol.atom_pure_symbol(k)
        value = quad_moments.get(k, quad_moments.get(symb)) if quad_moments else None
        if isinstance(value, ni.Isotope):
            ni._check_site(mol, k, value)
            iso, spin_i, q = value.A, value.I, value.Q
            if q is None:
                raise ValueError(f'unknown quadrupole moment of {iso}{symb}')
        else:
            iso, spin_i, q = quadrupole_moment(z)
            if value is not None:
                q = value
        res = dict(atom=k, symbol=symb, V=v, V_el=v_el, V_nuc=v_nuc,
                   rho0=-np.trace(mk)/(4*np.pi),
                   principal=e, axes=pas, eta=eta, isotope=iso, I=spin_i,
                   Q=q, C_Q_MHz=(e[2] * q * AU_BARN_TO_MHZ
                                 if spin_i > .5 else None))
        if symb == 'Fe' and (not isinstance(value, ni.Isotope) or iso == 57):
            # Delta E_Q = e Q Vzz / 2 sqrt(1 + eta^2 / 3) -> mm/s via
            # E_gamma / c
            de_mhz = .5 * e[2] * FE57_Q_EXCITED * AU_BARN_TO_MHZ \
                * np.sqrt(1 + eta**2 / 3)
            de_ev = de_mhz * 1e6 * nist.PLANCK / nist.E_CHARGE
            res['mossbauer_dEQ_mm_s'] = abs(de_ev) / (FE57_EGAMMA_KEV * 1e3) \
                * nist.LIGHT_SPEED_SI * 1e3
            res['mossbauer_e2qQ_MHz'] = e[2] * FE57_Q_EXCITED * AU_BARN_TO_MHZ
        out.append(res)
        log.note('EFG %3d %-2s  Vxx %12.6f Vyy %12.6f Vzz %12.6f a.u.  '
                 'eta %.4f%s', k, symb, *e, eta,
                 '' if res['C_Q_MHz'] is None else
                 f'  C_Q({iso}{symb}) {res["C_Q_MHz"]:.4f} MHz')
    return out


def _scalar_derivatives(record, dv):
    """Do not differentiate a nonunique eigenvalue or principal-axis label."""
    v, e, p = record['V'], record['principal'], record['axes']
    gap = 1.e-9*max(1., max(abs(e)))
    isolated = np.diff(abs(e)) > gap
    de = np.einsum('ik,...ij,jk->...k', p, dv, p)
    out = dict(dprincipal=None, dVzz=None, deta=None, dC_Q_MHz=None)
    if isolated[-1]:
        out['dVzz'] = de[..., 2]
        if record['C_Q_MHz'] is not None:
            out['dC_Q_MHz'] = de[..., 2]*record['Q']*AU_BARN_TO_MHZ
        if isolated[0]:
            out['dprincipal'] = de
            out['deta'] = (de[..., 0]-de[..., 1]-record['eta']*de[..., 2])/e[2]
    if 'mossbauer_dEQ_mm_s' in record:
        # The absolute splitting is proportional to the Frobenius norm.
        norm2 = np.sum(v*v)
        out['dmossbauer_dEQ_mm_s'] = None if norm2 <= gap**2 else (
            record['mossbauer_dEQ_mm_s']*np.einsum('ij,...ij->...', v, dv)/norm2)
        out['dmossbauer_e2qQ_MHz'] = (None if not isolated[-1] else
                                      record['mossbauer_e2qQ_MHz']*de[..., 2]/e[2])
    return out


def _hyperfine_site(mol, k, g_factors):
    iso, g_n = ni._magnetic(mol, k, g_factors)
    fac = (nist.ALPHA**2 * .5 * nist.G_ELECTRON
           * .5 * (nist.E_MASS / nist.PROTON_MASS) / mol.spin
           * nist.HARTREE2J / nist.PLANCK * 1e-6)
    return iso, g_n, fac * g_n


def hfc(mf, atoms=None, dm=None, g_factors=None, verbose=None, *,
        picture_change=None, magnetization='charge'):
    """Fermi-contact and spin-dipolar hyperfine tensors (MHz) at the listed
    nuclei of an open-shell (UHF/UKS/ROHF/ROKS) ``mf``.

    ``g_factors`` maps an atom index or element symbol to ``g_N``.  Returns a
    list of dicts: ``atom``, ``symbol``, ``isotope``, ``g_N``, ``A``,
    ``A_iso`` (FC), ``A_dip`` (SD, traceless), ``principal_dip`` and
    ``rho_spin`` (spin density at the nucleus, a.u.).

    With ``scalar_rel.scalar_relativistic`` use the picture-changed nuclear
    dipole operator. See ``magnetic_pc.magnetic_operators`` for options.
    ``A_iso`` and ``A_dip`` are the isotropic and symmetric traceless
    projections of the combined spin term. The remainder is ``A_antisym``.
    ``rho_spin`` is the bare spin density averaged over the magnetization,
    not a density inferred from the relativistic isotropic coupling.
    """
    mol = mf.mol
    if mol.spin <= 0:
        raise ValueError('hyperfine couplings need an open-shell state '
                         '(mol.spin > 0)')
    atoms = _atoms(mol, atoms)
    scalar = getattr(mf, 'with_x2c', None)
    if scalar is not None:
        from electrolites._population import host, spin_dm
        from electrolites.magnetic_pc import _Magnetic
        from electrolites.scalar_rel import ScalarHelper
        if not isinstance(scalar, ScalarHelper) or scalar.mol is not mol:
            raise NotImplementedError('use scalar_rel.scalar_relativistic '
                                      'for magnetic picture change')
        xp, d = spin_dm(mf, dm)
        spin = d[0] - d[1]
        spin = scalar.xp.asarray(host(spin) if xp is not scalar.xp else spin)
        op = _Magnetic(scalar, picture_change)
    else:
        if picture_change not in (None, 0) or magnetization != 'charge':
            raise ValueError('use scalar_rel.scalar_relativistic for magnetic operator options')
        if dm is None:
            dm = mf.make_rdm1()
        if dm.ndim != 3:
            raise ValueError('hfc needs the alpha and beta densities')
        ms = field_gradient_integrals(mol, dm[0] - dm[1], atoms)
    log = logger.new_logger(mf, verbose)
    out = []
    for i, k in enumerate(atoms):
        if scalar is not None:
            f, rho, zeta = op.site(k, magnetization, spin_dm=spin)
        else:
            mk = ms[i]
            f = mk - np.eye(3) * np.trace(mk)
            rho = -np.trace(mk) / (4 * np.pi)
        symb = mol.atom_pure_symbol(k)
        iso, g_n, prefactor = _hyperfine_site(mol, k, g_factors)
        a = prefactor * f
        a_iso = np.trace(a) / 3
        a_dip = .5 * (a + a.T) - np.eye(3) * a_iso
        out.append(dict(atom=k, symbol=symb, isotope=iso, g_N=g_n, A=a,
                        A_iso=a_iso, A_dip=a_dip,
                        principal_dip=np.linalg.eigvalsh(a_dip), rho_spin=rho))
        if scalar is not None:
            out[-1].update(A_antisym=.5 * (a - a.T), picture_change=op.order,
                           magnetization_zeta=zeta)
        log.note('HFC %3d %d%-2s  A_iso %12.4f MHz  A_dip %s', k, iso, symb,
                 a_iso, np.round(np.linalg.eigvalsh(a_dip), 4))
    return out


def gradients(mf, atoms=None, *, g_factors=None, grid_response=True, tol=1e-10,
              max_cycle=80, directions=None):
    """Analytic Cartesian nuclear derivatives of EFG and FC/SD hyperfine tensors.

    Requires converged all-electron molecular RHF/RKS or UHF/UKS in vacuum
    or with equilibrium PCM. The solvent polarizes the SCF state. The EFG
    operator includes the molecular electrons and nuclei only. The
    nonrelativistic and scalar responses follow the SCF choice of
    direct, RI-J or RI-JK interactions, including the motion of the
    auxiliary basis.
    For an unrestricted state with mol.spin > 0, both observables share the
    coupled orbital response. Other states return EFG and contact density only.
    `atoms` selects probe nuclei in return order. By default every atom
    is displaced along each Cartesian axis. Optional `directions` specifies
    one (natm, 3) displacement or a stack (n, natm, 3) in bohr per mode
    unit. The orbital equations are projected onto the span of these
    directions before solution. The input amplitudes are preserved.
    `g_factors` uses the same isotope convention as `hfc`. By default the
    XC grid follows the atoms, including the derivative of its weights.
    The solvent cavity always follows the molecule.

    Returns a list of dicts. Each holds `atom`, `symbol`, `backend` (SCF
    response), `response_residual` and `grid_response`, with derivatives
    `dV`, `dV_el`, `dV_nuc` (a.u./bohr), `drho0` (bohr^-4) and, for
    hyperfine couplings, `dA`, `dA_iso`, `dA_dip` (MHz/bohr), `drho_spin`
    (bohr^-4), `isotope`, `g_N` and `prefactor` (MHz bohr^3). Host arrays
    start with (displaced atom, xyz), followed by (3, 3) for tensors.
    With `directions`, a single mode axis of length n replaces the two
    displacement axes, even for n=1. Derivatives are per mode unit.
    A PCM result includes a `solvent` dict with the method, dielectric,
    surface, Lebedev order and equilibrium flag. No spin-orbit terms.
    DKH1, DKH2 and X2C use both picture-changed operators and a shared
    scalar orbital response. See docs/M3_EFG_HFC_GRAD.md.
    """
    if getattr(mf, 'with_x2c', None) is not None:
        from ._scalar_property_grad import derivatives
    else:
        from ._efg_hfc_grad import derivatives
    return derivatives(mf, atoms, g_factors, grid_response, tol, max_cycle, 'both', directions)


def efg_grad(mf, atoms=None, *, grid_response=True, tol=1e-10, max_cycle=80, directions=None):
    """EFG and contact-density derivatives only. See `gradients`."""
    if getattr(mf, 'with_x2c', None) is not None:
        from ._scalar_property_grad import derivatives
    else:
        from ._efg_hfc_grad import derivatives
    return derivatives(mf, atoms, None, grid_response, tol, max_cycle, 'efg', directions)


def hfc_grad(mf, atoms=None, *, g_factors=None, grid_response=True, tol=1e-10,
             max_cycle=80, directions=None, picture_change=None, magnetization='charge'):
    """Analytic spin hyperfine derivatives. See `gradients` for axes and units.

    With scalar_rel.scalar_relativistic, picture_change and magnetization
    have the same meaning as for hfc. The derivative of the antisymmetric
    part is returned separately as dA_antisym.
    """
    if getattr(mf, 'with_x2c', None) is not None:
        from ._scalar_property_grad import derivatives
        return derivatives(mf, atoms, g_factors, grid_response, tol, max_cycle,
                           'hfc', directions, picture_change, magnetization)
    if picture_change is not None or magnetization != 'charge':
        raise ValueError('use scalar_rel.scalar_relativistic for magnetic operator options')
    from ._efg_hfc_grad import derivatives
    return derivatives(mf, atoms, g_factors, grid_response, tol, max_cycle, 'hfc', directions)
