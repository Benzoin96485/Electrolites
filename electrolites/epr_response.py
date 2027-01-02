"""EPR parameters from the linear response of UHF/UKS determinants.

* :func:`g_tensor` -- g matrix: relativistic mass correction, diamagnetic
  gauge correction and orbital-Zeeman/spin-orbit cross term, with a common
  gauge origin or London orbitals (GIAO).
* :func:`hyperfine_soc` -- second-order spin-orbit (PSO x SOC) hyperfine
  tensors. :func:`electrolites.efg_hfc.hfc` has the first-order terms.
* :func:`hyperfine_gauge` -- diamagnetic gauge correction of these tensors.
* :func:`zfs` -- spin-spin and coupled-perturbed spin-orbit parts of D.

The spin-orbit operator is the effective one-electron SOMF operator of
:mod:`electrolites.somf`, H_SO = sum_k (i z_k) s_k with real antisymmetric
z_k. Imaginary perturbations leave the density of an LDA or GGA functional
unchanged, so exact exchange alone couples the response equations. For
meta-GGA g and hyperfine tensors the current dependence of Dobson's
kinetic-energy density adds a second coupling term.
Definitions, signs and validation: docs/M3_EPR_RESPONSE.md.
"""
from dataclasses import dataclass

import numpy as np
from pyscf.data import nist
from pyscf.scf import _vhf

from . import somf
from ._hf1e import stationary_fock
from ._nuclear_response import _coupled
from ._polar_response import _orbitals, _solve
from ._population import array_module, host

__all__ = ['g_tensor', 'hyperfine_soc', 'hyperfine_gauge', 'hyperfine_gauge_integrals', 'zfs',
           'GTensor', 'HyperfineSOC', 'HyperfineGauge', 'ZFS']

ORIGINS = ('charge', 'nuclear', 'spin')
GAUGE_GRID = (150, 590)           # radial, angular points per atom


@dataclass
class GTensor:
    """``g[a, b]`` of H = mu_B B_a g_ab S_b. Contributions are 3x3 shifts in ppm.

    ``principal`` are the square roots of the eigenvalues of g g^T in
    ascending order and the columns of ``axes`` the field directions.
    ``origin`` is None with London orbitals.
    """
    g: np.ndarray
    shift_ppm: np.ndarray
    contributions: dict
    principal: np.ndarray
    axes: np.ndarray
    origin: np.ndarray | None
    residual: float


@dataclass
class HyperfineSOC:
    """``A[N, a, b]`` in MHz of H = S_a A_ab I_b, spin-orbit part only."""
    atoms: list
    isotopes: list
    g_N: np.ndarray
    A: np.ndarray
    A_iso: np.ndarray
    residual: float


@dataclass
class HyperfineGauge:
    """Gauge correction ``A[N, a, b]`` in MHz of H = S_a A_ab I_b and its parts."""
    atoms: list
    isotopes: list
    g_N: np.ndarray
    A: np.ndarray
    contributions: dict
    residual: float


@dataclass
class ZFS:
    """Traceless D (cm^-1) of H = S.D.S, D and E of the total, and its parts.

    ``contributions`` are 3x3 matrices before the trace is removed.
    """
    tensor_cm: np.ndarray
    D_cm: float
    E_cm: float
    axes: np.ndarray
    contributions: dict
    residual: float


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------

def _reference(mf, min_spin=1, *, allow_mgga=False):
    """Array module, (hyb, omega, long-range excess) and S of a valid reference."""
    mol = mf.mol
    if hasattr(mol, 'lattice_vectors') or not mf.istype('UHF'):
        raise NotImplementedError('EPR response needs a molecular UHF or UKS reference')
    if mol.spin < min_spin:
        raise ValueError(f'EPR response needs at least {min_spin} unpaired electrons')
    if not mf.converged:
        raise ValueError('converge the SCF first')
    if np.iscomplexobj(mf.mo_coeff[0]):
        raise NotImplementedError('real orbitals only')
    hyb, omega, excess = 1., 0., 0.
    if hasattr(mf, 'xc'):
        ni = mf._numint
        kind = ni._xc_type(mf.xc)
        if kind == 'MGGA' and allow_mgga:
            from pyscf.dft import libxc

            if libxc.needs_laplacian(mf.xc) or mf.do_nlc():
                raise NotImplementedError('meta-GGA EPR needs density, gradient and tau only')
            if getattr(mf, 'with_solvent', None) is not None:
                raise NotImplementedError('meta-GGA EPR with implicit solvent')
        elif kind == 'MGGA':
            raise NotImplementedError('meta-GGA spin-flip response for zero-field splitting')
        elif kind not in ('LDA', 'GGA', 'HF'):
            raise NotImplementedError('unsupported EPR exchange-correlation functional')
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)
        if kind == 'MGGA' and omega < 0:
            raise NotImplementedError('negative range separation')
        excess = alpha - hyb if omega else 0.
    xp = array_module(mf.mo_coeff[0])
    f = stationary_fock(mf, xp)
    for s in (0, 1):
        c, n = xp.asarray(mf.mo_coeff[s]), host(mf.mo_occ[s])
        g = _absmax(c[:, n == 0].T @ f[s] @ c[:, n > 0])
        if g > 1e-4:
            raise ValueError(f'the orbital gradient {g:.1e} is too large; tighten the SCF')
    return xp, (hyb, omega, excess), .5*mol.spin


def _orbital_reference(mf, tol, max_cycle, *, london=False):
    """Keep solution orbitals and energies and remove the time-even PCM kernel."""
    if getattr(mf, 'with_solvent', None) is None:
        return mf, *_reference(mf, allow_mgga=True), None
    from .nmr import _magnetic_reference

    if not mf.istype('UHF'):
        raise NotImplementedError('EPR response needs a molecular UHF or UKS reference')
    if mf.mol.spin < 1:
        raise ValueError('EPR response needs at least one unpaired electron')
    if mf.mol.has_ecp():
        raise NotImplementedError('EPR in PCM requires an all-electron reference')
    # Use the stationary potential for the orbital gradient. Solving
    # the PCM again here would overwrite the caller's stored charges.
    state = _magnetic_reference(mf, tol, max_cycle, london=london)
    omega, alpha, hyb = state.rsh
    hybrid = hyb, omega, alpha-hyb if omega else 0.
    return state.mf, state.xp, hybrid, .5*mf.mol.spin, state.f1


def _absmax(a):
    return float(abs(a).max()) if a.size else 0.


def _densities(mf):
    dm = host(mf.make_rdm1())
    return dm[0] + dm[1], dm[0] - dm[1]


def _origin(mol, dm, dms, origin):
    """Common gauge origin in bohr."""
    if not isinstance(origin, str):
        o = np.asarray(origin, dtype=float)
        if o.shape != (3,) or not np.isfinite(o).all():
            raise ValueError('origin: three finite coordinates in bohr')
        return o
    if origin == 'nuclear':
        q = mol.atom_charges()
        return q @ mol.atom_coords() / q.sum()
    if origin not in ORIGINS:
        raise ValueError(f"origin {origin!r}: 'giao', {ORIGINS} or coordinates")
    d = dm if origin == 'charge' else dms
    with mol.with_common_orig((0., 0., 0.)):
        r = np.einsum('xij,ji->x', mol.intor_symmetric('int1e_r', comp=3), d)
    return r / np.einsum('ij,ji', mol.intor_symmetric('int1e_ovlp'), d)


def _somf(mf, dm, soc):
    if soc not in somf.PRESETS:
        raise ValueError(f'soc {soc!r}: one of {tuple(somf.PRESETS)}')
    device = 'cpu' if array_module(mf.mo_coeff[0]) is np else 'auto'
    return somf.somf_integrals(mf.mol, dm, soc, device=device)


def _spin_orbit(mf, dm, dms, soc):
    """Real z[s] (2, 3, nao, nao): the operator is i z[s]/2 on spin s.

    'spin-resolved' is the Breit-Pauli mean field of the determinant itself,
    J[P] + 2 J[P_s] - 3 K[P_alpha] and -J[P] + 2 J[P_s] + 3 K[P_beta].
    """
    if soc != 'spin-resolved':
        z = _somf(mf, dm, soc)
        return np.array([z, -z])
    if mf.mol.has_ecp():
        raise NotImplementedError('spin-resolved spin-orbit coupling with an ECP')
    device = 'cpu' if array_module(mf.mo_coeff[0]) is np else 'auto'
    (j, k), (js, ks) = (somf._somf_jk(mf.mol, np.ascontiguousarray(d), device=device)
                        for d in (dm, dms))
    h = somf._pnucxp(mf.mol)
    return somf.BP_PREFACTOR*np.array([h + j + 2.*js - 1.5*(k + ks),
                                       -h - j + 2.*js + 1.5*(k - ks)])


def _response(mf, f1, xp, tol, max_cycle, sb=None):
    """Real d_s with P_s^(1) = i d_s for the perturbations i f1[s] (n, nao, nao).

    ``sb`` is the real antisymmetric first-order overlap (P gains the
    occupied-occupied block).
    """
    orbitals = _orbitals(mf, xp)
    co, cv, _, _, _ = orbitals
    occ = [host(n) > 0 for n in mf.mo_occ]
    rhs, oo = [], None
    for s in (0, 1):
        f = xp.asarray(f1[s]) @ co[s]
        if sb is not None:
            f = f - (xp.asarray(sb) @ co[s])*xp.asarray(mf.mo_energy[s])[occ[s]]
        rhs.append(cv[s].T @ f)
    if sb is not None:
        oo = [-.5*(o.T @ xp.asarray(sb) @ o) for o in co]
    # An odd (antisymmetric) density has identically zero direct Coulomb
    # potential. A fitted JK builder may instead double one triangle.
    from .nmr import magnetic_kernel

    tau = None
    if hasattr(mf, 'xc') and mf._numint._xc_type(mf.xc) == 'MGGA':
        from ._london_tau import LondonTau
        tau = LondonTau(mf, xp)
    kernel = magnetic_kernel(mf, tau)
    u, _, residual = _coupled(mf, orbitals, rhs, xp, tol, max_cycle, oo=oo, odd=True,
                              kernel=kernel)
    out = []
    for s in (0, 1):
        c1 = cv[s] @ u[s]
        if oo is not None:
            c1 = c1 + co[s] @ oo[s]
        d = c1 @ co[s].T
        out.append(host(d - d.swapaxes(-1, -2)))
    return np.array(out), residual


# ---------------------------------------------------------------------------
# g matrix
# ---------------------------------------------------------------------------

def _traceless(t):
    """Half of (r_a r'_b - delta_ab r.r'), libcint's sign of dz_b/dB_a."""
    return .5*(t - np.trace(t)*np.eye(3))


def _contract(mats, dm):
    return np.einsum('xij,ij->x', mats, dm).reshape(3, 3)


def _gauge_1e(mol, dms, origin):
    """Tr[P_s dz_b/dB_a] of the nuclear spin-orbit term (origin None: London)."""
    out = np.zeros((3, 3))
    name = 'int1e_giao_a11part' if origin is None else 'int1e_cg_a11part'
    for k in range(mol.natm):
        with mol.with_rinv_origin(mol.atom_coord(k)):
            # a11part carries the factor 1/2.
            t = 2.*_traceless(_contract(mol.intor(name, comp=9), dms))
            if origin is None:
                t += _contract(mol.intor('int1e_a01gp', comp=9), dms)
        out += mol.atom_charge(k)*t
    return out*somf.BP_PREFACTOR


def _gauge_2e(mol, dm, dms, origin, resolved=False):
    """Tr[P_s dz_b/dB_a] of the two-electron mean field, J - 3/2 K.

    ``resolved`` adds the Coulomb field of the spin density, 2 J[P_s] on P.
    The exchange of the determinant is the same in both cases.
    """
    def coulomb_sum(j):
        t = _contract(j[0], dms)
        return t + 2.*_contract(j[1], dm) if resolved else t

    def build(name, sym='s2kl', scripts=('lk->s1ij', 'jk->s1il')):
        return _vhf.direct_mapdm(mol._add_suffix(name), sym, scripts, dms2, 9,
                                 mol._atm, mol._bas, mol._env)

    dms2 = np.array([dm, dms])
    swap = dms2[::-1]
    j, k = build('int2e_ip1v_r1' if origin is None else 'int2e_ip1v_rc1')
    coulomb = _traceless(coulomb_sum(j))
    exchange = _traceless(sum(_contract(a, d) for a, d in zip(k, swap)))
    if origin is None:
        j, k = build('int2e_ipvg1_xp1')
        coulomb -= coulomb_sum(j)
        exchange -= sum(_contract(a, d) for a, d in zip(k, swap))
        k = build('int2e_ipvg2_xp1', 'aa4', 'jk->s1il')
        exchange += sum(_contract(a, d) for a, d in zip(k, swap)).T
    return (coulomb - 1.5*exchange)*somf.BP_PREFACTOR


def _london_fock(mf, hyb, omega, excess, xp, f1_pcm=None):
    """Imaginary first-order Fock and overlap matrices of London orbitals."""
    from .nmr import _london_source

    if getattr(mf, 'with_solvent', None) is not None or (hasattr(mf, 'xc') and mf.do_nlc()):
        raise NotImplementedError('London orbitals with a solvent model or VV10')
    kind = mf._numint._xc_type(mf.xc) if hasattr(mf, 'xc') else 'HF'
    rsh = omega, hyb+excess, hyb
    f1, s1, _ = _london_source(mf, xp, kind, rsh, 4096, f1_pcm)
    return f1, host(s1)


def _g_parts(mf, dm, dms, spin_density, d, d0, origin, soc, gauge_2e):
    """Contributions Tr[P_s h] and Tr[P^(1) z] to S g/(g_e/2), dimensionless.

    The spin-orbit operator is built from dm and its first-order part d0.
    spin_density and d belong to the state and differ from dms and d0 for a
    correlated method.
    """
    mol = mf.mol
    z = _spin_orbit(mf, dm, dms, soc)
    z1 = _spin_orbit(mf, dm, dms, '1e')
    parts = {'mass': -nist.ALPHA**2*np.eye(3)
             * np.einsum('ij,ij', mol.intor_symmetric('int1e_kin'), spin_density),
             'gauge_2e': np.zeros((3, 3)),
             'soc_1e': np.einsum('sapq,sbpq->ab', d, z1),
             'soc_2e': np.einsum('sapq,sbpq->ab', d, z - z1)}
    with mol.with_common_orig((0., 0., 0.) if origin is None else origin):
        parts['gauge_1e'] = _gauge_1e(mol, spin_density, origin)
        if gauge_2e and soc != '1e':
            parts['gauge_2e'] = _gauge_2e(mol, dm, spin_density, origin, soc == 'spin-resolved')
            if soc != 'spin-resolved':
                # The mean field follows the density: -3/2 K[P^(1)] on P_s.
                device = 'cpu' if array_module(mf.mo_coeff[0]) is np else 'auto'
                k = somf._somf_jk(mol, np.ascontiguousarray(spin_density), with_j=False,
                                  device=device)[1]
                parts['gauge_2e'] -= 1.5*somf.BP_PREFACTOR*np.einsum(
                    'apq,bpq->ab', d0.sum(axis=0), k)
    return parts


def _g_result(parts, spin, g_factor, origin, residual):
    scale = .5*g_factor/spin
    parts = {k: 1e6*scale*v for k, v in parts.items()}
    shift = sum(parts.values())
    g = g_factor*np.eye(3) + 1e-6*shift
    e, axes = np.linalg.eigh(g @ g.T)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return GTensor(g, shift, parts, np.sqrt(e), axes, origin, residual)


def g_tensor(mf, origin='charge', *, soc='exact', gauge_2e=True,
             g_factor=nist.G_ELECTRON, conv_tol=1e-9, max_cycle=50):
    """g matrix of a converged UHF/UKS reference.

    The SCF response uses conventional, RI-J or RI-JK interactions.
    Meta-GGAs use the current-corrected kinetic-energy density in both
    the fixed-density London source and the induced field.
    The separate SOMF and gauge operators retain their selected definitions.
    Equilibrium C-PCM, COSMO, IEF-PCM and SS(V)PE provide the scalar SCF
    potential and its London phase. Magnetic operators belong to the solute.

    origin : 'charge' (centre of the electronic charge), 'spin', 'nuclear',
        three coordinates in bohr, or 'giao' for London orbitals.
    soc : SOMF preset, see :func:`electrolites.somf.somf_integrals`, or
        'spin-resolved' for the spin-orbit mean field of the determinant.
    gauge_2e : include the two-electron gauge correction and the response of
        the SOMF exchange to the field, which belong together: only their sum
        is translation invariant. Exact integrals for every ``soc`` but '1e',
        O(N^4) on the host.
    g_factor : free-electron value. All relativistic terms scale with
        g_factor/2. Use 2. for the pure Breit-Pauli prefactors.
    """
    london = isinstance(origin, str) and origin == 'giao'
    mf, xp, (hyb, omega, excess), spin, f1_pcm = _orbital_reference(
        mf, conv_tol, max_cycle, london=london)
    mol = mf.mol
    if mol.has_ecp():
        raise NotImplementedError('the gauge correction of an ECP is not available')
    plain = mol.intor_symmetric('int1e_kin') + mol.intor_symmetric('int1e_nuc')
    if not np.allclose(host(mf.get_hcore()), plain, rtol=0, atol=1e-8):
        raise NotImplementedError('g needs the nonrelativistic hcore without external fields')
    dm, dms = _densities(mf)
    sb = None
    if london:
        o = None
        f1, sb = _london_fock(mf, hyb, omega, excess, xp, f1_pcm)
    else:
        o = _origin(mol, dm, dms, origin)
        with mol.with_common_orig(o):
            f1 = -.5*mol.intor('int1e_cg_irxp', comp=3, hermi=2)
        f1 = np.array([f1, f1])
    d, residual = _response(mf, f1, xp, conv_tol, max_cycle, sb)
    parts = _g_parts(mf, dm, dms, dms, d, d, o, soc, gauge_2e)
    return _g_result(parts, spin, g_factor, o, residual)


# ---------------------------------------------------------------------------
# Hyperfine tensors
# ---------------------------------------------------------------------------

def _nuclei(mol, atoms, g_factors):
    """Checked atom list, isotopes and nuclear g factors."""
    from .nuclear_isotopes import _magnetic
    atoms = list(range(mol.natm)) if atoms is None else [int(a) for a in atoms]
    if any(not 0 <= a < mol.natm for a in atoms):
        raise ValueError('atom index out of range')
    if any(mol.atom_nelec_core(a) for a in atoms):
        raise NotImplementedError('hyperfine coupling of a nucleus with an ECP')
    isotopes, gn = [], []
    for k in atoms:
        iso, g = _magnetic(mol, k, g_factors)
        isotopes.append(iso)
        gn.append(g)
    return atoms, isotopes, np.array(gn, dtype=float)


def _hyperfine_unit(g_factor, spin):
    """(g/2) alpha^2 / (2 m_p S) in MHz."""
    return (.5*g_factor*nist.ALPHA**2*.5*nist.E_MASS/nist.PROTON_MASS/spin
            * nist.HARTREE2J/nist.PLANCK*1e-6)


def _orbital_field(mol, atoms, d):
    """Contraction of i d[s, a] with l_N/r_N^3 = -i prinvxp, (N, a, b)."""
    out = []
    for k in atoms:
        with mol.with_rinv_origin(mol.atom_coord(k)):
            pso = -mol.intor_asymmetric('int1e_prinvxp', 3)
        out.append(np.einsum('sapq,bpq->ab', d, pso))
    return np.array(out).reshape(-1, 3, 3)


def orbital_hyperfine(mol, atoms, d, spin, g_n, g_factor=nist.G_ELECTRON):
    """Hyperfine tensors (MHz) from the density i d[a] induced by spin-orbit coupling."""
    return (_hyperfine_unit(g_factor, spin)*np.asarray(g_n, float)[:, None, None]
            * _orbital_field(mol, atoms, np.asarray(d)[None]))


def hyperfine_soc(mf, atoms=None, *, soc='exact', g_factors=None,
                  g_factor=nist.G_ELECTRON, conv_tol=1e-9, max_cycle=50):
    """Second-order spin-orbit hyperfine tensors (MHz), A[spin, nucleus].

    One response calculation with three spin-orbit perturbations serves
    every nucleus. ``g_factors`` maps an atom index or an element symbol to
    g_N, as in :func:`electrolites.efg_hfc.hfc`. ``soc`` as in :func:`g_tensor`.
    """
    mf, xp, _, spin, _ = _orbital_reference(mf, conv_tol, max_cycle)
    atoms, isotopes, gn = _nuclei(mf.mol, atoms, g_factors)
    z = _spin_orbit(mf, *_densities(mf), soc)
    d, residual = _response(mf, .5*z, xp, conv_tol, max_cycle)
    out = _hyperfine_unit(g_factor, spin)*gn[:, None, None]*_orbital_field(mf.mol, atoms, d)
    return HyperfineSOC(atoms, isotopes, gn, out,
                        np.trace(out, axis1=1, axis2=2)/3, residual)


def _charges(mol, charges):
    q = mol.atom_charges().astype(float) if charges is None else np.asarray(charges, float)
    if q.shape != (mol.natm,) or not np.isfinite(q).all():
        raise ValueError('charges: one number per atom')
    return q


def _gauge_blocks(mol, atom, charges, grid, size=20000):
    """Yield points r, weight * r_K/r_K^3 and sum_A Z_A r_A/r_A^3 without A = K."""
    from pyscf.dft.gen_grid import Grids
    grids = Grids(mol)
    grids.atom_grid, grids.prune, grids.verbose = tuple(grid), None, 0
    grids.build(with_non0tab=False)

    def field(r):
        return r/np.linalg.norm(r, axis=1).clip(1e-12)[:, None]**3
    xyz = mol.atom_coords()
    for i in range(0, len(grids.weights), size):
        r = grids.coords[i:i+size]
        e = sum((charges[a]*field(r - xyz[a]) for a in range(mol.natm)
                 if a != atom and charges[a]), np.zeros_like(r))
        yield r, grids.weights[i:i+size, None]*field(r - xyz[atom]), e


def hyperfine_gauge_integrals(mol, atom, orbitals, *, charges=None, grid=GAUGE_GRID):
    """V[k, l] = sum_A Z_A [delta_kl r_A.r_K - r_A,k r_K,l] / (r_A^3 r_K^3), A != K.

    k belongs to the nuclear magnetic moment and l to the electron spin. Real
    symmetric matrices over ``orbitals``, by quadrature on atomic grids.
    """
    n = orbitals.shape[1]
    t = np.zeros((3, 3, n, n))
    for r, f, e in _gauge_blocks(mol, atom, _charges(mol, charges), grid):
        phi = mol.eval_gto('GTOval', r) @ orbitals
        for k in range(3):
            for m in range(3):
                t[k, m] += (phi*(e[:, k]*f[:, m])[:, None]).T @ phi
    return np.einsum('kl,mmpq->klpq', np.eye(3), t) - t


def _hyperfine_gauge_2e(mol, atom, dm, dms, resolved, grid):
    """t[k, l] of the electrons in place of Z_A r_A/r_A^3: -(J - 3/2 K)."""
    t = np.zeros((3, 3))
    zero = np.zeros(mol.natm)
    size = max(50, int(1e8/(24*mol.nao**2)))
    for r, f, _ in _gauge_blocks(mol, atom, zero, grid, size):
        phi = mol.eval_gto('GTOval', r)
        # field of an orbital product: int p(r') (r - r')/|r - r'|^3
        e = -mol.intor('int1e_grids_ip', comp=3, grids=r)
        a, b = phi @ dm, phi @ dms

        def coulomb(p, x):
            return 2.*np.einsum('kgpq,pq->kg', e, p)*np.einsum('gp,gp->g', x, phi)
        g = -coulomb(dm, b)
        if resolved:
            g -= 2.*coulomb(dms, a)
        ae, be = (np.einsum('gp,kgpq->kgq', x, e) for x in (a, b))
        # K has two terms, equal for symmetric densities
        g += 3.*(np.einsum('kgq,gq->kg', ae, b) + np.einsum('kgq,gq->kg', be, a))
        t += g @ f
    return t


def hyperfine_gauge(mf, atoms=None, *, charges=None, gauge_2e=False, soc='exact',
                    g_factors=None, g_factor=nist.G_ELECTRON, grid=GAUGE_GRID,
                    conv_tol=1e-9, max_cycle=50):
    """Gauge correction of hyperfine tensors (MHz), A[spin, nucleus].

    It belongs to :func:`hyperfine_soc`: only the sum is independent of the
    gauge of the nuclear vector potential. The spin-orbit field of the nucleus
    itself is left out (its integral diverges for spin density at the nucleus).

    charges : one per atom, by default the nuclear charges. Use effective charges
        together with an effective-charge spin-orbit operator.
    gauge_2e : add the two-electron mean field of ``soc``, with the response
        of its exchange. Meant for nuclei outside the electron density.
    grid : (radial, angular) points per atom.
    """
    mf, xp, _, spin, _ = _orbital_reference(mf, conv_tol, max_cycle)
    mol = mf.mol
    if mol.has_ecp():
        raise NotImplementedError('the gauge correction of an ECP is not available')
    atoms, isotopes, gn = _nuclei(mol, atoms, g_factors)
    dm, dms = _densities(mf)
    charges = _charges(mol, charges)

    def tensor(t):
        return .5*somf.BP_PREFACTOR*(np.trace(t)*np.eye(3) - t.T)
    one, two, residual = [], np.zeros((len(atoms), 3, 3)), 0.
    for k in atoms:
        t = np.zeros((3, 3))
        for r, f, e in _gauge_blocks(mol, k, charges, grid):
            phi = mol.eval_gto('GTOval', r)
            t += (e*np.einsum('gp,gp->g', phi @ dms, phi)[:, None]).T @ f
        one.append(tensor(t))
    if gauge_2e and soc != '1e':
        if soc not in ('exact', 'spin-resolved'):
            raise NotImplementedError("gauge_2e needs soc='exact' or 'spin-resolved'")
        resolved = soc == 'spin-resolved'
        for i, k in enumerate(atoms):
            two[i] = tensor(_hyperfine_gauge_2e(mol, k, dm, dms, resolved, grid))
        if not resolved:
            # the mean field follows the density: -3/2 K[P^(1)] on P_s
            device = 'cpu' if xp is np else 'auto'
            x = somf._somf_jk(mol, np.ascontiguousarray(dms), with_j=False, device=device)[1]
            x = -.75*somf.BP_PREFACTOR*x
            d, residual = _response(mf, np.array([x, x]), xp, conv_tol, max_cycle)
            two += _orbital_field(mol, atoms, d)
    unit = _hyperfine_unit(g_factor, spin)*gn[:, None, None]
    parts = {'gauge_1e': unit*np.array(one).reshape(-1, 3, 3), 'gauge_2e': unit*two}
    return HyperfineGauge(atoms, isotopes, gn, sum(parts.values()), parts, residual)


# ---------------------------------------------------------------------------
# Zero-field splitting
# ---------------------------------------------------------------------------

def _uno_spin_density(mf, dm):
    """Spin density of the 2S singly occupied natural orbitals of ``dm``."""
    s = host(mf.get_ovlp())
    e, u = np.linalg.eigh(s)
    half = (u*np.sqrt(e)) @ u.T
    back = (u/np.sqrt(e)) @ u.T
    n, v = np.linalg.eigh(half @ dm @ half)
    na, nb = mf.mol.nelec
    n, v = n[::-1], v[:, ::-1]
    edge = [n[nb-1] - n[nb] if nb else 1., n[na-1] - n[na] if na < len(n) else 1.]
    if min(edge) < 1e-3:
        raise ValueError('the singly occupied natural orbitals are not separated')
    c = back @ v[:, nb:na]
    return c @ c.T


def _spin_spin(mol, dms, spin, g_factor):
    """First-order dipolar D (hartree) for the spin density of a determinant."""
    j, k, x = _vhf.direct_mapdm(
        mol._add_suffix('int2e_ip1ip2'), 's1', ('lk->s1ij', 'jk->s1il', 'jl->s1ik'),
        dms, 9, mol._atm, mol._bas, mol._env)
    # The derivatives act on both factors of each orbital product.
    t = 4.*_contract(j, dms) - 2.*_contract(k, dms) - 2.*_contract(x, dms)
    t = .5*(t + t.T)
    return t*(.5*g_factor*nist.ALPHA)**2/(4.*spin*(2.*spin - 1.))


def _flip_response(mf, z, hybrid, xp, tol, max_cycle):
    """Imaginary response of the (beta, alpha) density block to i z s_-.

    Returns the densities driven by the alpha-to-beta and by the
    beta-to-alpha excitations, (2, 3, nao, nao), in this order.

    The global spin rotation is a null vector of the Hartree-Fock equations.
    The sum of both sources is orthogonal to it. Each one alone is not if
    the reference is spin contaminated, so project this component out.
    """
    hyb, omega, excess = hybrid
    (ca, cb), (va, vb), _, _, _ = _orbitals(mf, xp)
    e = [xp.asarray(x) for x in mf.mo_energy]
    n = [host(x) > 0 for x in mf.mo_occ]
    gap = xp.concatenate([(e[1][~n[1]][:, None] - e[0][n[0]]).ravel(),
                          (e[0][~n[0]] - e[1][n[1]][:, None]).ravel()])
    if not bool((gap > 0).all()):
        raise ValueError('positive spin-flip orbital gaps required')
    cut = vb.shape[1]*ca.shape[1]

    def density(u):
        x = u[:, :cut].reshape(-1, vb.shape[1], ca.shape[1])
        y = u[:, cut:].reshape(-1, cb.shape[1], va.shape[1])
        return vb @ x @ ca.T + cb @ y @ va.T

    def project(f):
        return xp.hstack([(vb.T @ f @ ca).reshape(len(f), -1),
                          (cb.T @ f @ va).reshape(len(f), -1)])

    null = None
    if not hasattr(mf, 'xc') or mf._numint._xc_type(mf.xc) == 'HF' and hyb == 1 and not excess:
        s = xp.asarray(mf.get_ovlp())
        null = xp.concatenate([(vb.T @ s @ ca).ravel(), -(cb.T @ s @ va).ravel()])
        null /= xp.linalg.norm(null)

    def aop(u):
        u = u.reshape(-1, gap.size)
        if not hyb and not excess:
            return xp.zeros_like(u)
        d = density(u)
        f = 0. if null is None else (u @ null)[:, None]*null
        if hyb:
            f = f - hyb*project(xp.asarray(mf.get_k(mf.mol, d, hermi=0)))
        if excess:
            f = f - excess*project(xp.asarray(mf.get_k(mf.mol, d, hermi=0, omega=omega)))
        return f/gap

    source = -project(xp.asarray(z))
    b = xp.zeros((6, gap.size))
    b[:3, :cut], b[3:, cut:] = source[:, :cut], source[:, cut:]
    if null is not None:
        b -= (b @ null)[:, None]*null
    b /= gap
    u = _solve(aop, b, xp, tol, max_cycle)
    residual = _absmax((b - u - aop(u))*gap)
    if not np.isfinite(residual) or residual > max(1e-8, 20*tol):
        raise RuntimeError(f'unconverged spin-flip response (max residual {residual:.3g})')
    return host(density(u)).reshape(2, 3, mf.mol.nao, mf.mol.nao), residual


def _soc_prefactors(spin, formula):
    """Weights of the (0, -1, +1) spin blocks."""
    if formula == 'neese':
        return (.25/spin**2, .5/(spin*(2*spin-1)), .5/((spin+1)*(2*spin+1)))
    if formula == 'pederson-khanna':
        return (.25/spin**2,)*3
    raise ValueError(f"formula {formula!r}: 'neese' or 'pederson-khanna'")


def zfs(mf, *, spin_spin='uno', formula='neese', soc='exact',
        g_factor=nist.G_ELECTRON, conv_tol=1e-9, max_cycle=50):
    """Zero-field splitting of a converged UHF/UKS reference with S >= 1.

    spin_spin : 'uno' (2S singly occupied natural orbitals), 'direct' (the
        unrestricted spin density) or None.
    formula : prefactors of the spin-flip blocks, 'neese' (2007) or
        'pederson-khanna' (1/4S^2 throughout).
    soc : SOMF preset, or None for the spin-spin part alone.
    ``g_factor`` enters the spin-spin part only.
    """
    xp, hybrid, spin = _reference(mf, min_spin=2)
    prefactors = _soc_prefactors(spin, formula)
    if spin_spin not in ('uno', 'direct', None):
        raise ValueError("spin_spin: 'uno', 'direct' or None")
    if spin_spin is None and soc is None:
        raise ValueError('select at least one contribution')
    dm, dms = _densities(mf)
    parts, residual = {}, 0.
    if spin_spin is not None:
        p = dms if spin_spin == 'direct' else _uno_spin_density(mf, dm)
        parts['spin_spin'] = _spin_spin(mf.mol, p, spin, g_factor)
    if soc is not None:
        z = _somf(mf, dm, soc)
        d0, r0 = _response(mf, np.array([z, z]), xp, conv_tol, max_cycle)
        flips, r1 = _flip_response(mf, z, hybrid, xp, conv_tol, max_cycle)
        residual = max(r0, r1)
        # 0: E2 = z.d/2 per spin; the spin flips enter with opposite sign.
        blocks = (.5*d0.sum(axis=0), -flips[0], -flips[1])
        for name, w, d in zip(('soc_0', 'soc_-1', 'soc_+1'), prefactors, blocks):
            t = w*np.einsum('apq,bpq->ab', z, d)
            parts[name] = .5*(t + t.T)
    return _zfs_result(parts, residual)


def _zfs_result(parts, residual):
    """Principal values of the sum of contributions in hartree."""
    parts = {k: v*nist.HARTREE2WAVENUMBER for k, v in parts.items()}
    total = sum(parts.values())
    total = total - np.eye(3)*np.trace(total)/3
    vals, axes = np.linalg.eigh(total)
    order = np.argsort(abs(vals))
    (dx, dy, dz), axes = vals[order], axes[:, order]
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return ZFS(total, 1.5*dz, .5*(dx-dy), axes, parts, residual)
