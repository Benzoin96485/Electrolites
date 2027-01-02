"""Finite-field magnetic circular dichroism in a spin-orbit state space.

All fields are in tesla, temperatures in kelvin and energies in hartree
except where indicated. See docs/M3_MCD.md for the state approximations,
polarization convention, gauge origin and quadrature.
"""
from dataclasses import dataclass, field
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist
from pyscf.dft.LebedevGrid import LEBEDEV_NGRID, MakeAngularGrid

from . import qdpt, soc_td
from ._population import array_module, host
from .ecd import gauge_origin

__all__ = ['Model', 'run', 'from_td', 'from_adc', 'from_cas', 'from_rocis', 'analyze', 'spectrum']


@dataclass
class Model:
    """Zero-field eigenenergies and Hermitian operators in the same basis.

    Dipole and momentum are in atomic units. The Zeeman operator is
    dimensionless L + g_e S. The optional Fourier contraction is supplied
    by the TD, ADC, CAS and ROCIS drivers. Small state-space operations run on CPU.
    """

    energies: np.ndarray
    dipole: np.ndarray
    momentum: np.ndarray
    zeeman: np.ndarray
    metadata: dict = field(default_factory=dict)
    _wave: object = field(default=None, repr=False)

    def __post_init__(self):
        e = np.asarray(self.energies)
        if (e.ndim != 1 or len(e) < 2 or np.iscomplexobj(e) or not np.isfinite(e).all()
                or np.any(np.diff(e) < 0)):
            raise ValueError('provide at least two finite, ordered real energies')
        self.energies = e.astype(float) - float(e[0])
        for name in ('dipole', 'momentum', 'zeeman'):
            a = np.asarray(getattr(self, name), dtype=complex)
            if (a.shape != (3, len(e), len(e)) or not np.isfinite(a).all()
                    or not np.allclose(a, a.conj().transpose(0, 2, 1), rtol=0, atol=1e-10)):
                raise ValueError(f'{name} must contain three finite Hermitian matrices')
            setattr(self, name, a)

    def magnetic_response(self, temperature, field=(0., 0., 0.)):
        """Equilibrium moment and differential susceptibility in the retained space."""
        return qdpt._magnetic_response(self.energies, self.zeeman, temperature, field)


def run(mf, nroots=4, *, tda=True, solver='auto', conv_tol=1e-9, max_cycle=200,
        lindep=None, **options):
    """Solve a restricted TDA or full X,Y response and prepare the magnetic model.

    nroots is the number of roots per spin. The solver and SOMF options
    are those of soc_td.run. Use analyze to apply one or more fields
    without repeating the electronic-structure calculation.
    """
    channels, info = soc_td._solve_channels(mf, nroots, tda, solver, conv_tol, max_cycle, lindep)
    model = from_td(*channels, **options)
    model.metadata.update(info)
    return model


def from_td(singlets, triplets, *, origin='mass', convention='singles', **options):
    """Build a model from restricted response roots sharing an SCF reference.

    The common gauge origin may be 'charge', 'mass' or a point in bohr.
    Use the same origin when comparing calculations in a truncated space.
    'singles' uses unit singles projections for excited-state operators.
    'orca7' selects the empirical ORCA 7.0.0 MCD operator conventions,
    including a different excited-singlet normalization. See M3_MCD.md.
    """
    if convention not in ('singles', 'orca7'):
        raise ValueError("convention must be 'singles' or 'orca7'")
    point = gauge_origin(singlets._scf.mol, origin)
    mix = soc_td.mix(singlets, triplets, origin=point, **options)
    return _td_operators(singlets, triplets, mix, point, convention)


def _td_operators(singlets, triplets, mix, point, convention='singles', *, magnetic_only=False,
                  include_spin=True):
    """Use the same SOC eigenvectors for electric and magnetic matrix elements."""
    mf = singlets._scf
    mol, occ, no = soc_td._reference(mf)
    xp = soc_td._xp(mix.metadata['backend'])
    nv = len(occ)-no
    _, s, plus, tda = soc_td._read(singlets, no, nv, xp)
    _, t, tplus, _ = soc_td._read(triplets, no, nv, xp)
    minus = plus
    array = host if xp is np else xp.asarray
    if not tda:
        minus = np.sqrt(2.)*xp.stack([array(x-y) for x, y in singlets.xy])
    c = host(mf.mo_coeff) if xp is np else xp.asarray(mf.mo_coeff)
    c = c[:, np.argsort(-occ, kind='stable')]
    u = mix.vectors
    dipole = mix.dipoles
    k = len(s)+1
    # The ORCA comparison uses sqrt(2) in an excited-singlet bilinear.
    # Split it equally over bra and ket, keeping reference transitions
    # and the SOC Hamiltonian unchanged. TDA dipoles use ordinary singles.
    match = convention == 'orca7'
    if not tda and (match or convention == 'response'):
        # Time-odd matrix elements use X-Y in each response block.
        # Circular emission pairs this with soc_td's X+Y length model.
        s = minus
        t = np.sqrt(2.)*xp.stack([array(x-y) for x, y in triplets.xy])
        if match:
            with mol.with_common_orig(point):
                r = c.T @ xp.asarray(-mol.intor_symmetric('int1e_r', comp=3)) @ c
            dipole = u.conj().T @ _response_dipole(plus, tplus, r, xp) @ u
            s = 2.**.25 * minus

    def odd(ao):
        op = c.T @ xp.asarray(ao) @ c
        mat = host(soc_td._one_body(s, t, minus, op, xp))
        return u.conj().T @ mat @ u

    with mol.with_common_orig(point):
        z = odd(-1j * mol.intor('int1e_cg_irxp', comp=3, hermi=2))
    if include_spin:
        spin = np.kron(np.eye(len(t)), qdpt._spin(1))
        z += nist.G_ELECTRON * (u[k:].conj().T @ spin @ u[k:])
    if magnetic_only:
        return -.5*z
    p = odd(1j * mol.intor('int1e_ipovlp', comp=3))
    info = dict(mix.metadata, origin=point, source='td', convention=convention)
    if match and tda:
        s = 2.**.25 * s
    wave = _fourier(mol, u, _td_density(c, s, t, minus, xp), xp)
    return Model(mix.energies, dipole, p, z, info, wave)


def _response_dipole(plus, tplus, r, xp):
    """Unnormalized X+Y projections for the ORCA 7 full-response comparison."""
    s = 2.**.25 * plus
    mat = soc_td._one_body(s, tplus, plus, r, xp)
    no, k = s.shape[1], len(s)+1
    # The determinant dipole contributes its overlap in each projected
    # block. Subtract one common multiple of the identity as in soc_td.
    ref = 2*xp.trace(r[:, :no, :no], axis1=1, axis2=2)
    for amplitudes, block, copies in ((s, slice(1, k), 1), (tplus, slice(k, None), 3)):
        a = amplitudes.reshape(len(amplitudes), -1)
        overlap = a.conj() @ a.T - xp.eye(len(a))
        mat[:, block, block] += ref[:, None, None]*xp.kron(overlap, xp.eye(copies))
    return host(mat)


def from_adc(singlets, triplets, *, origin='charge', verify_count=True,
             integrals=None, **options):
    """Build a finite-field model from two matched RHF EE-ADC(2) results.

    Both spectra must be valence or share the same CVS projection. Include
    whole spatial multiplets. The default checks counts in both windows.
    Pass SOMF options to adc_soc.Transitions.mix or supply real antisymmetric
    AO integrals for i z dot s (hartree, including the relativistic factor).
    Use all-zero integrals to disable spin-orbit coupling. The Zeeman term
    always includes both orbital and spin contributions. The retained
    states truncate all field-induced mixing, also for CVS.
    """
    from . import adc_soc
    if integrals is not None and options:
        raise ValueError('choose supplied integrals or SOMF options')
    data = adc_soc.densities(singlets, triplets, verify_count=verify_count)
    mol = data.mol
    if origin is not None and not isinstance(origin, str):
        point = np.asarray(origin)
        if (point.shape != (3,) or point.dtype.kind not in 'fiu'
                or not np.isfinite(point).all()):
            raise ValueError('origin must be a finite Cartesian point in bohr')
    point = gauge_origin(mol, origin)
    mix = (data.mix(origin=point, **options) if integrals is None
           else data.interact(integrals, origin=point))
    u = mix.vectors
    with mol.with_common_orig(point):
        # Restore i only on the small projected matrices to avoid copying
        # all real root-pair densities into complex storage.
        orbital = -1j * data._scalar(mol.intor('int1e_cg_irxp', comp=3, hermi=2))
    # Total spin acts exactly on each spin-adapted multiplet. The order
    # of the triplet projections in adc_soc is M = +1, 0, -1.
    k, nt = len(data._ss), len(data._tt)
    orbital[:, k:, k:] += nist.G_ELECTRON * np.kron(np.eye(nt), qdpt._spin(1))
    z = u.conj().T @ orbital @ u
    p = 1j * (u.conj().T @ data._scalar(mol.intor('int1e_ipovlp', comp=3)) @ u)
    info = dict(mix.metadata, source='adc', convention='ISR')
    n = data._coeff.shape[1]
    wave = _fourier(mol, u, _adc_density(data), array_module(data._ss),
                    extra_elements=2*(k*k+nt*nt)+4*n*n+2*mol.nao**2+2*len(u))
    return Model(mix.energies, mix.dipoles, p, z, info, wave)


def _adc_density(data):
    """Spin-summed AO densities for ordered complex pairs in the field."""
    c = data._coeff
    k, nt = len(data._ss), len(data._tt)
    ss = data._ss.reshape(k*k, -1)
    tt = data._tt.reshape(nt*nt, -1)

    def project(weights, block):
        w = weights.reshape(len(weights), -1)
        return (w.real @ block) + 1j * (w.imag @ block)

    def density(bra, ket):
        # Equal spin projections contribute coherently within each pair.
        s = bra[:, :k, None].conj() * ket[:, None, :k]
        t = (bra[:, k:].reshape(-1, nt, 3).conj()
             @ ket[:, k:].reshape(-1, nt, 3).swapaxes(1, 2))
        dm = project(s, ss) + project(t, tt)
        return c @ dm.reshape(-1, c.shape[1], c.shape[1]) @ c.T

    return density


def from_cas(interaction, *, origin='charge'):
    """Use a qdpt.casci result, including shifts and spin-spin coupling if present."""
    r = interaction
    if not isinstance(r, qdpt.Interaction) or r.mol is None:
        raise ValueError('provide an interaction from qdpt.casci with AO properties')
    point = gauge_origin(r.mol, origin)
    p = 1j*r.mol.intor('int1e_ipovlp', comp=3)
    momentum = r.one_body(r.active.T @ p @ r.active)
    info = dict(r.metadata, origin=point, source='cas')
    wave = _fourier(r.mol, r.vectors, _cas_density(r), np)
    return Model(r.relative_energies, r.dipole(point), momentum, r.zeeman(point), info, wave)


def from_rocis(result, *, origin='charge'):
    """Use the mixed states of rocis_soc or gs_rocis_soc for valence or L edges.

    result comes from analyze or l_edge of either module with magnetic=True.
    All retained levels are mixed by the field and populated. origin is the
    gauge origin of the orbital Zeeman operator, 'charge', 'mass' or a point
    in bohr. See docs/M3_ROCIS_MCD.md.
    """
    r = result.get('magnetic') if isinstance(result, dict) else None
    if r is None or r._plane_wave is None:
        raise ValueError('provide a ROCIS spin-orbit result computed with magnetic=True')
    mol, density = r._plane_wave
    point = gauge_origin(mol, origin)
    u = r.vectors
    info = dict(r.metadata, origin=point, source='rocis')
    wave = _fourier(mol, u, density, np, extra_elements=density.elements)
    return Model(r.energies, r.dipoles, u.conj().T @ r.momentum @ u, r.zeeman(point), info, wave)


def _td_density(c, s, t, minus, xp):
    """Bilinear spin-free AO densities for antisymmetric spatial operators."""
    o, v = s.shape[1:]
    k = len(s)+1

    def amplitudes(x):
        singlets = (x[:, 1:k] @ s.reshape(len(s), -1)).reshape(-1, 1, o, v)
        triplets = x[:, k:].reshape(len(x), -1, 3).transpose(0, 2, 1)
        triplets = (triplets @ t.reshape(len(t), -1)).reshape(-1, 3, o, v)
        return xp.concatenate([singlets, triplets], axis=1)

    def density(bra, ket):
        # bra and ket are rows of coefficients in the spin-free basis.
        # The inactive reference density has zero contraction with pxp.
        left, right = amplitudes(bra).conj(), amplitudes(ket)
        dm = xp.empty((len(bra), o+v, o+v), dtype=complex)
        dm[:, o:, o:] = (left.swapaxes(-1, -2) @ right).sum(axis=1)
        dm[:, :o, :o] = -(right @ left.swapaxes(-1, -2)).sum(axis=1)
        # An antisymmetric operator needs only the difference of OV and VO.
        # Use X-Y for reference transitions, even in a full response.
        lm = bra[:, 1:k] @ minus.reshape(len(s), -1)
        rm = ket[:, 1:k] @ minus.reshape(len(s), -1)
        ov = bra[:, :1].conj()*rm - ket[:, :1]*lm.conj()
        dm[:, :o, o:] = np.sqrt(2.)*ov.reshape(-1, o, v)
        dm[:, o:, :o] = 0.
        return c @ dm @ c.T

    return density


def _cas_density(r):
    """Contract spin-free CAS transition densities over equal S and M."""
    root, spin, ms = np.asarray(r.labels).T
    root = root.astype(int)
    i, j = np.nonzero((spin[:, None] == spin) & (ms[:, None] == ms))
    blocks = r.transition_dm[root[i], root[j]].reshape(len(i), -1)
    c = r.active

    def density(bra, ket):
        dm = (bra[:, i].conj()*ket[:, j]) @ blocks
        return c @ dm.reshape(-1, c.shape[1], c.shape[1]) @ c.T

    return density


def _fourier(mol, vectors, density, xp, *, extra_elements=0):
    """Evaluate the transverse plane-wave operator for each field-dependent gap."""
    from pyscf.gto.ft_ao import ft_aopair
    # Account for large ADC pair weights even in a tiny AO basis.
    batch = max(1, (64 << 20)//(16*(3*mol.nao**2+extra_elements)))

    def contract(u, directions, gap, active, i, j):
        d, pair = np.nonzero(active)
        k = nist.ALPHA*gap[d, pair]
        out = np.zeros(gap.shape+(3,), complex)
        coeff = vectors @ u
        for start in range(0, len(d), batch):
            sl = slice(start, start+batch)
            a, b, wave = d[sl], pair[sl], k[sl]
            bra = xp.asarray(coeff[a, :, i[b]])
            ket = xp.asarray(coeff[a, :, j[b]])
            dm = density(bra, ket)
            # FT(grad mu x grad nu) = -k x FT(mu p nu) for exp(-i k.r).
            # A 90-degree transverse rotation preserves both helicities.
            pair_op = ft_aopair(mol, directions[a]*wave[:, None], intor='GTO_ft_pxp', comp=3)
            moment = xp.einsum('xdij,dij->dx', xp.asarray(pair_op), dm)
            out[a, b] = host(moment)/wave[:, None]
            del pair_op, dm
        return out
    return contract


def _grid(angular_points, direction):
    if direction is not None:
        d = np.asarray(direction)
        if (d.shape != (3,) or np.iscomplexobj(d) or not np.isfinite(d).all()
                or not 0 < np.linalg.norm(d) < np.inf):
            raise ValueError('direction must be a finite nonzero real vector')
        return d[None]/np.linalg.norm(d), np.ones(1)
    if (not isinstance(angular_points, Integral) or angular_points < 6
            or angular_points not in LEBEDEV_NGRID):
        raise ValueError('choose a Lebedev grid with at least six points')
    grid = MakeAngularGrid(int(angular_points))
    return grid[:, :3], grid[:, 3]


def _polarized(v, directions, scale):
    """Sum and difference of the two circular strengths in the transverse plane."""
    d = directions[:, None, :]
    transverse = np.cross(d, v)
    total = (abs(transverse)**2).sum(axis=-1)
    difference = (np.cross(v.conj(), v).imag*d).sum(axis=-1)
    return scale*total, scale*difference


def analyze(model, field, *, temperature=300., ninitial=None, angular_points=26,
            direction=None, semiclassical=False):
    """Absorption and signed circular difference for a field along the beam.

    field is a signed scalar in tesla. For a powder use angular_points
    Lebedev directions. For a single orientation specify a beam direction
    in the molecule's frame. ninitial counts the lowest initial states
    after diagonalization, including all projections of a populated multiplet.
    By default include all levels with population above 1e-12 in any
    orientation at the applied field or at zero. Populations are normalized
    over the entire retained space. Transition indices are zero-based.
    Arrays f_* and df_* have rows for orientations and columns for pairs.
    They include populations, before multiplication by quadrature weights.
    df_semiclassical includes natural CD. Use spectrum to subtract it at
    the same photon energy. Gaps at most 1e-10 Eh have zero weight.
    """
    for key, value in [('field', field), ('temperature', temperature)]:
        if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
            raise ValueError(f'{key} must be a finite real scalar')
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    if not isinstance(semiclassical, (bool, np.bool_)):
        raise ValueError('semiclassical must be a boolean')
    n = len(model.energies)
    directions, weights = _grid(angular_points, direction)
    mu = nist.BOHR_MAGNETON / nist.HARTREE2J
    h = np.diag(model.energies) + field*mu*np.einsum('da,aij->dij', directions, model.zeeman)
    e, u = np.linalg.eigh(h)
    kt = nist.BOLTZMANN * temperature / nist.HARTREE2J

    def populations(levels):
        w = np.exp(-(levels-levels[..., :1])/kt)
        return w / w.sum(axis=-1, keepdims=True)

    pop = populations(e)
    zero_pop = populations(model.energies)
    if ninitial is None:
        ninitial = int(np.count_nonzero(np.maximum(pop.max(axis=0), zero_pop) > 1e-12))
    if (not isinstance(ninitial, Integral) or isinstance(ninitial, bool)
            or not 1 <= ninitial <= n):
        raise ValueError('ninitial must count initial states in the retained space')
    if ninitial < n and (np.any(e[:, ninitial]-e[:, ninitial-1] <= 1e-10)
                         or (semiclassical and
                             model.energies[ninitial]-model.energies[ninitial-1] <= 1e-10)):
        raise ValueError('include the complete degenerate initial manifold')
    # Generate only the requested pairs. Expanding all upper-triangle
    # indices can be expensive for a large manifold and one initial state.
    i, j = np.triu_indices(ninitial, 1, n)
    gap = e[:, j]-e[:, i]
    active = gap > 1e-10
    factor = np.divide(pop[:, i], gap, out=np.zeros_like(gap), where=active)
    out = dict(field=float(field), temperature=float(temperature), directions=directions,
               weights=weights, levels=e, populations=pop, initial=i, final=j,
               energy=gap, energy_ev=gap*nist.HARTREE2EV, active=active)

    def moment(op):
        matrix = u[:, None, :, :ninitial].conj().swapaxes(-2, -1) @ op @ u[:, None]
        return matrix[:, :, i, j].transpose(0, 2, 1)

    out['f_length'], out['df_length'] = _polarized(moment(model.dipole), directions, factor*gap**2)
    out['f_velocity'], out['df_velocity'] = _polarized(moment(model.momentum), directions, factor)
    if semiclassical:
        if model._wave is None:
            raise ValueError('full plane waves require a molecular TD, ADC, CAS or ROCIS model')
        wave = model._wave(u, directions, gap, active, i, j)
        out['f_semiclassical'], out['df_semiclassical'] = _polarized(wave, directions, factor)
        if field == 0:
            out['zero_energy_ev'] = out['energy_ev']
            out['df_zero_semiclassical'] = out['df_semiclassical']
        else:
            gap0 = np.broadcast_to(model.energies[j]-model.energies[i], gap.shape)
            mask = gap0 > 1e-10
            scale = np.divide(zero_pop[i], gap0, out=np.zeros_like(gap0), where=mask)
            u0 = np.broadcast_to(np.eye(n), u.shape)
            wave0 = model._wave(u0, directions, gap0, mask, i, j)
            out['zero_energy_ev'] = gap0*nist.HARTREE2EV
            out['df_zero_semiclassical'] = _polarized(wave0, directions, scale)[1]
    return out


def spectrum(result, grid_ev, *, fwhm_ev=.2, gauge='length'):
    """Broaden every orientation separately and then sum with its weight.

    absorption, cd, natural_cd and mcd are oscillator strength densities
    per eV. The full plane-wave result subtracts the zero-field spectrum
    after broadening. epsilon and delta_epsilon are molar absorptivities
    and their magnetic circular difference in L mol^-1 cm^-1, using the
    ORCA mapspc conversion f = 4.33e-9 times the integral over cm^-1.
    left and right are the absorption of fully polarized light, with mean
    absorption and difference 2 cd. As in ORCA, cd, mcd and delta_epsilon
    are half the difference of these two absorptivities.
    """
    if gauge not in ('length', 'velocity', 'semiclassical') or 'f_'+gauge not in result:
        raise ValueError('choose a computed length, velocity or semiclassical spectrum')
    grid = np.asarray(grid_ev)
    if (grid.ndim != 1 or not len(grid) or np.iscomplexobj(grid)
            or not np.isfinite(grid).all()):
        raise ValueError('give a finite 1D photon energy grid in eV')
    if (not isinstance(fwhm_ev, Real) or isinstance(fwhm_ev, bool)
            or not np.isfinite(fwhm_ev) or fwhm_ev <= 0):
        raise ValueError('fwhm_ev must be finite and positive')
    sigma = fwhm_ev/np.sqrt(8*np.log(2.))

    def broaden(energy, *strengths):
        centers = energy.ravel()
        values = np.column_stack([(result['weights'][:, None]*v).ravel() for v in strengths])
        batch = max(1, (16 << 20)//(8*len(grid)))
        y = np.zeros((len(grid), len(strengths)))
        for first in range(0, len(centers), batch):
            sl = slice(first, first+batch)
            z = (grid[:, None]-centers[sl])/sigma
            y += np.exp(-.5*z*z) @ values[sl]
        return y.T / (sigma*np.sqrt(2*np.pi))

    f, cd = broaden(result['energy_ev'], result['f_'+gauge], result['df_'+gauge])
    natural = np.zeros_like(cd)
    if gauge == 'semiclassical':
        if result['field'] == 0:
            natural = cd.copy()
        else:
            natural, = broaden(result['zero_energy_ev'], result['df_zero_semiclassical'])
    magnetic = cd-natural
    scale = nist.HARTREE2EV / (nist.HARTREE2WAVENUMBER*4.33e-9)
    return dict(energy_ev=grid, absorption=f, cd=cd, natural_cd=natural, mcd=magnetic,
                epsilon=f*scale, delta_epsilon=magnetic*scale, left=f+cd, right=f-cd)
