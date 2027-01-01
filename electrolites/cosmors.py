"""openCOSMO-RS 24a screening profiles, activity coefficients and solvation energies.

See docs/M6_COSMORS.md for the published parameters, explicit ORCA 7.0.0
reproduction options, and the distinction between binned and direct moments.
"""
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist
from pyscf.data.elements import ELEMENTS
from pyscf.data.elements import charge as nuclear_charge
from scipy import constants
from scipy.spatial.distance import cdist
from scipy.special import logsumexp

from . import _cosmors_surface, _eeq
from ._population import host, real_array

R = constants.R/1000.
KJ = nist.HARTREE2J*constants.N_A/1000.
T0 = 298.15
WATER = 18.0153/.99705  # cm^3/mol at 298.15 K
#: BP86 with PW92 local correlation, as used for the fit in ORCA 6.0.
XC, BASIS = 'b88,p86-pz+pw', 'def2-tzvpd'
#: Müller et al. Table 1, 10.1016/j.fluid.2024.114250 (CC BY 4.0).
#: Units kJ/mol, Angstrom, e. The published version replaces the preprint's I by Br.
PARAMETERS = {'r_av': .5, 'r_corr': 1., 'a_eff': 5.925, 'alpha': 7281., 'f_corr': 2.4,
              'c_hb': 43327., 'c_hb_t': 1.5, 'sigma_hb': .00961, 'a_std': 41.624, 'z': 10.,
              'eta': -18.61, 'omega_ring': 1.1, 'grid': 'orthogonal', 'water_volume': None,
              'tau': {'H': .123, 'C': .096, 'N': .003, 'O': .015, 'F': .023, 'Si': .018,
                      'P': .015, 'S': .146, 'Cl': .143, 'Br': .171}}
#: ORCA 7.0.0 reproduction controls from its generated JSON. The extra iodine
#: parameter is absent from the final paper. Ring counts remain independent.
ORCA7 = dict(PARAMETERS, alpha=5950.*np.exp(.202), c_hb=36700.*np.exp(.166),
             sigma_hb=.009611, grid='surroundings', eta=-4.448*4.184, omega_ring=.263*4.184,
             water_volume=WATER,
             tau={k: v*4.184 for k, v in {'H': .02934, 'C': .02288, 'N': .0007008,
                  'O': .003545, 'F': .005609, 'Si': .004216, 'P': .003608, 'S': .03499,
                  'Cl': .03414, 'Br': .04085, 'I': .213}.items()})
#: ORCA 7.0.0 COSMORSCalc cavity radii (Angstrom).
RADII = {'H': 1.3, 'C': 2., 'N': 1.83, 'O': 1.72, 'F': 1.72, 'Si': 2.2, 'P': 2.106, 'S': 2.16,
         'Cl': 2.05, 'Br': 2.16, 'I': 2.32}
#: González de Castilla Mena (2025), Eq. 2.115.
ORTHOGONAL = .816
_ACCEPTORS = (6, 7, 8, 9, 15, 16, 17, 35, 53)


def _finite(value, name):
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return float(value)


def _positive(value, name):
    value = _finite(value, name)
    if value <= 0:
        raise ValueError(f'{name} must be positive')
    return value


def _parameters(settings):
    if settings is None or (isinstance(settings, str) and settings == '24a'):
        settings = {}
    if isinstance(settings, str) and settings == 'orca7':
        settings = ORCA7
    if not isinstance(settings, Mapping) or set(settings)-set(PARAMETERS):
        raise ValueError("parameters must be '24a', 'orca7' or a mapping of known parameters")
    p = dict(PARAMETERS, **settings)
    if p['grid'] not in ('orthogonal', 'surroundings'):
        raise ValueError("the descriptor grid must be 'orthogonal' or 'surroundings'")
    for key, value in p.items():
        if key == 'water_volume' and value is None:
            continue
        if key not in ('tau', 'grid'):
            positive = ('r_av', 'r_corr', 'a_eff', 'a_std', 'water_volume')
            check = _positive if key in positive else _finite
            p[key] = check(value, key)
    if not isinstance(p['tau'], Mapping) or not set(p['tau']) <= set(ELEMENTS[1:]):
        raise ValueError('tau must map element symbols to surface parameters')
    p['tau'] = {k: _finite(v, 'tau') for k, v in p['tau'].items()}
    return p


def _averages(x, area, sigma, radii):
    """ORCA 7 manual Eq. 2.87. Reuse squared distances for both widths."""
    r2 = area/np.pi
    out = np.empty((len(radii), len(x)))
    step = max(1, 1_000_000//len(x))
    for i in range(0, len(x), step):
        d2 = cdist(x[i:i+step], x, 'sqeuclidean')
        for row, radius in zip(out, radii):
            width = r2+radius**2
            w = r2*radius**2/width*np.exp(-d2/width)
            row[i:i+step] = w @ sigma/w.sum(axis=1)
    return out


def _ring_distances(z, x):
    z, x = _eeq.geometry(z, x)
    r = np.linalg.norm(x[:, None]-x, axis=2)
    gap = r-1.3*(_eeq.COVALENT[z-1][:, None]+_eeq.COVALENT[z-1])
    np.fill_diagonal(gap, np.inf)
    return gap


def ring_atoms(z, x):
    """Count ring atoms using a distance graph and coordinates in bohr."""
    bond = _ring_distances(z, x) < 0.

    def connected(i, j):
        seen, new = {i}, [i]
        while new:
            new = [k for n in new for k in np.flatnonzero(bond[n]).tolist() if k not in seen]
            new = list(dict.fromkeys(new))
            seen.update(new)
        return j in seen
    out = set()
    for i, j in np.argwhere(np.triu(bond)).tolist():
        bond[i, j] = bond[j, i] = False
        if connected(i, j):
            out |= {i, j}
        bond[i, j] = bond[j, i] = True
    return len(out)


class Segments:
    """Screening surface of a molecule in a conductor.

    Positions are in Angstrom, areas in Angstrom², charges in e. `atom` maps
    segments to zero-based atom indices and `z` gives their nuclear charges.
    `volume` is in Angstrom³. `e_conductor` is the corrected total energy
    in the conductor and `e_diel` is its difference from the gas energy,
    both in hartree. `rings` counts atoms in rings.
    Set `parameters='orca7'` for the parameters of ORCA 7.0.0's executable.
    """

    def __init__(self, coords, area, charge, atom, z, volume, e_diel=None, rings=0, parameters=None,
                 *, e_conductor=None):
        self.parameters = _parameters(parameters)
        self.coords, self.area, self.charge = (
            real_array(np, host(v), 'segment data').copy() for v in (coords, area, charge))
        self.atom, self.z = host(atom), host(z)
        if (self.z.ndim != 1 or not self.z.size or self.z.dtype.kind not in 'iu' or
                np.any((self.z < 1) | (self.z >= len(ELEMENTS)))):
            raise ValueError('positive integer nuclear charges are required')
        if self.area.ndim != 1 or not self.area.size:
            raise ValueError('expected a nonempty vector of segment areas')
        n = len(self.area)
        if self.coords.shape != (n, 3) or self.charge.shape != (n,) or self.atom.shape != (n,):
            raise ValueError('inconsistent segment data')
        if self.atom.dtype.kind not in 'iu' or np.any((self.atom < 0) | (self.atom >= len(self.z))):
            raise ValueError('invalid segment atom indices')
        self.atom, self.z = self.atom.astype(int), self.z.astype(int)
        if not (self.area > 0.).all():
            raise ValueError('areas must be positive')
        if not isinstance(rings, Integral) or isinstance(rings, bool) or not 0 <= rings <= len(self.z):
            raise ValueError('rings must be an integer number of ring atoms')
        self.volume = _positive(volume, 'cavity volume')
        self.e_diel = None if e_diel is None else _finite(e_diel, 'dielectric energy')
        self.e_conductor = (None if e_conductor is None
                            else _finite(e_conductor, 'total conductor energy'))
        self.rings = int(rings)
        raw = self.charge/self.area
        radii = self.parameters['r_av'], self.parameters['r_corr']
        self.sigma, self.surroundings = _averages(self.coords, self.area, raw, radii)

    @property
    def sigma_orthogonal(self):
        """Density of the surroundings minus 0.816 times the local density."""
        return self.surroundings - ORTHOGONAL*self.sigma

    def atom_areas(self):
        return np.bincount(self.atom, self.area, len(self.z))

    def moments(self, order=6, *, step=None, limit=.03):
        """Surface integrals of sigma^l through `order`. Use step=.001 for ORCA histograms."""
        if not isinstance(order, Integral) or order < 0:
            raise ValueError('moment order must be a nonnegative integer')
        s, a = (self.sigma, self.area) if step is None else self.profile(step, limit)
        return np.array([a @ s**i for i in range(order+1)])

    def hb_moments(self, threshold=(.0085, .01, .012, .014), *, step=None, limit=.03):
        """Acceptor then donor moments. Use step=.001 for ORCA histograms."""
        s, a = (self.sigma, self.area) if step is None else self.profile(step, limit)
        t = real_array(np, threshold, 'HB moment thresholds')
        if t.ndim != 1 or not t.size or np.any(t < 0):
            raise ValueError('expected nonnegative HB moment thresholds')
        return np.array([np.maximum(v-t[:, None], 0.) @ a for v in (s, -s)])

    def profile(self, step=.001, limit=.03):
        """Linearly distribute area over bins, folding values outside ±limit onto the ends."""
        step, limit = _positive(step, 'step'), _positive(limit, 'limit')
        n = int(round(limit/step))
        if not n or not np.isclose(limit, n*step, atol=0., rtol=1e-12):
            raise ValueError('limit must be a positive multiple of step')
        at = np.clip(self.sigma/step, -n, n)+n
        i = np.minimum(np.floor(at).astype(int), 2*n-1)
        area = np.bincount(i, self.area*(i+1-at), 2*n+1)+np.bincount(i+1, self.area*(at-i), 2*n+1)
        return step*np.arange(-n, n+1), area

    def molar_volume(self):
        """QSPR molar volume (cm³/mol). The ORCA control supplies water's measured value."""
        if self.parameters['water_volume'] is not None and sorted(self.z) == [1, 1, 8]:
            return self.parameters['water_volume']
        m = self.moments(4)
        return float(.6977*self.area.sum()-.3161e4*m[2]+.03244e8*m[4]+.9431*len(self.z)
                     +8.113*(self.z == 14).sum()-.07067)

    def _cells(self, step):
        """Common cell selection for segment populations and their derivatives."""
        orth = self.parameters['grid'] == 'orthogonal'
        features = self.sigma, self.sigma_orthogonal if orth else self.surroundings
        # Do not split a type lying on a grid line into two populations
        # simply because the orthogonalization lost a few final bits.
        pos = np.array(features)/step
        near = np.rint(pos)
        pos = np.where(abs(pos-near) <= 4.*np.spacing(abs(pos)), near, pos)
        low = np.floor(pos).astype(int)
        return orth, low, pos-low, abs(pos-near)*step

    def types(self, step=.001):
        """Segment types (sigma, sigma orthogonal, donor, acceptor) and their areas.

        The 24a grid uses sigma and sigma orthogonal. The ORCA 7.0.0 control
        bins the surroundings before orthogonalization. None keeps every segment.
        """
        z = self.z[self.atom]
        kind = (z == 1).astype(int) + 2*np.isin(z, _ACCEPTORS)
        if step is None:
            s, o, area = self.sigma, self.sigma_orthogonal, self.area
        else:
            step = _positive(step, 'step')
            orth, low, part, _ = self._cells(step)
            keys, areas = [], []
            for i in (0, 1):
                for j in (0, 1):
                    keys.append(np.column_stack((low[0]+i, low[1]+j, kind)))
                    areas.append(self.area*(part[0] if i else 1.-part[0])
                                 * (part[1] if j else 1.-part[1]))
            keys, back = np.unique(np.vstack(keys), axis=0, return_inverse=True)
            area = np.bincount(back.ravel(), np.concatenate(areas))
            keep = area > 0.
            s, o, kind = step*keys[keep, 0], step*keys[keep, 1], keys[keep, 2]
            if not orth:
                o = o - ORTHOGONAL*s
            area = area[keep]
        return (s, o, kind == 1, kind == 2), area


def read_orcacosmo(path, *, gas_energy=None, rings=None, parameters=None, volume_origin='centroid'):
    """Read the neutral, corrected `.orcacosmo` files of ORCA 7.0.0 COSMORSCalc.

    `gas_energy` is the gas-phase energy in hartree. It is only required for
    a solute in `gsolv`. As in `segments` the default volume is integrated
    about the nuclear centroid. Select `volume_origin='file'` to replay the
    volume printed in the file, which can depend on the placement of the molecule.
    """
    atoms, points, normals, charges, volume, energy = _cosmors_surface.read(path)
    z = atoms[:, 4].astype(int)
    if volume_origin == 'centroid':
        x = points[:, :3]-atoms[:, :3].mean(axis=0)
        volume = np.einsum('g,gx,gx->', points[:, 3], x, normals)/3.
    elif volume_origin != 'file':
        raise ValueError("volume_origin must be 'centroid' or 'file'")
    if rings is None:
        rings = ring_atoms(z, atoms[:, :3])
    e = None if gas_energy is None else energy-_finite(gas_energy, 'gas-phase energy')
    return Segments(points[:, :3]*nist.BOHR, points[:, 3]*nist.BOHR**2, charges,
                    points[:, 9].astype(int), z, volume*nist.BOHR**3, e, rings, parameters,
                    e_conductor=energy)


def segments(mf, *, cavity='ISWIG', lebedev_order=None, point_potential=True, radii=None,
             rings=None, parameters=None, area_cutoff=None, width_table=None,
             volume_origin='centroid'):
    """Compute a neutral molecule's screening surface from a gas-phase SCF object.

    The conductor is solved at the same geometry as the gas phase. The iSwiG
    default takes the nearest Lebedev grid to 5 charges/Angstrom² per sphere
    with JPCB 2005 widths and an area cutoff of 0.035700 bohr². `area_cutoff`
    overrides this in Angstrom². `lebedev_order` selects a common order.
    `radii` updates the cavity radii by element symbol in Angstrom.
    The alternative DROP surface uses order 29 by default.

    `parameters='orca7'` selects ORCA's numerical parameters. For specific
    reproduction tests `rings=0` disables the ring correction and
    `volume_origin='zero'` uses the coordinate origin in the volume quadrature.
    This last choice breaks translational invariance. `rings` otherwise counts
    the atoms belonging to one or more cycles of the distance graph.
    """
    mol = mf.mol
    if mol.charge:
        raise ValueError('openCOSMO-RS 24a is parameterized for neutral molecules')
    if hasattr(mf, 'with_solvent'):
        raise ValueError('a gas-phase SCF object is needed')
    if volume_origin not in ('centroid', 'zero'):
        raise ValueError("volume_origin must be 'centroid' or 'zero'")
    p = _parameters(parameters)
    z = [nuclear_charge(e) for e in mol.elements]
    if any(i == 0 for i in z):
        raise NotImplementedError('ghost atoms have no COSMO-RS radius')
    known = {**RADII, **(radii or {})}
    if not set(known) <= set(ELEMENTS[1:]):
        raise ValueError('radii must map element symbols to radii in Angstrom')
    missing = sorted({ELEMENTS[i] for i in z}-set(known))
    if missing:
        raise ValueError(f'no COSMO-RS radius for {missing}')
    table = np.zeros(len(ELEMENTS))
    for key, value in known.items():
        table[nuclear_charge(key)] = _positive(value, 'radius')/nist.BOHR
    solution = _cosmors_surface.attach(mf, z, table, cavity, lebedev_order, point_potential,
                                       area_cutoff, width_table)
    gas = mf if mf.converged else mf.copy()
    if not gas.converged:
        gas.kernel()
        if not gas.converged:
            raise RuntimeError('gas-phase SCF not converged')
    solution.kernel(gas.make_rdm1())
    if not solution.converged:
        raise RuntimeError('conductor SCF not converged')
    solvent = solution.with_solvent
    surface = solvent._host
    v = solvent._solute(solution.make_rdm1())[0]
    # The stored conductor matrix is -S^-1. Apply it to ones instead of
    # constructing another inverse. Keep all matrix operations on the SCF device.
    q = solvent._matrix @ v
    unit = solvent._matrix.sum(axis=1)
    shift = -(q.sum()+mol.charge)/unit.sum()*unit
    atom = np.repeat(np.arange(mol.natm), [j-i for i, j in surface['gslice_by_atom']])
    volume = surface.volume()
    if volume_origin == 'zero':
        volume = np.einsum('g,gx,gx->', surface['area'], surface['grid_coords'],
                           surface['norm_vec'])/3.
    correction = .5*float(shift @ v)
    out = Segments(surface['grid_coords']*nist.BOHR, surface['area']*nist.BOHR**2,
                   host(q+shift), atom, z, volume*nist.BOHR**3,
                   float(solution.e_tot-gas.e_tot)+correction,
                   ring_atoms(z, mol.atom_coords()) if rings is None else rings, p,
                   e_conductor=float(solution.e_tot)+correction)
    out.scf = {'gas': gas, 'conductor': solution, 'outlying_charge': float(q.sum()+mol.charge),
               'energy_correction': correction}
    return out


def _interaction_terms(a, b, p, xp):
    """Return the misfit per area and the unscaled donor–acceptor product."""
    s, o, donor, accept = (v[:, None] for v in a)
    t, u, other_donor, other_accept = b
    e = .5*p['alpha']*(s+t)*((s+t)+p['f_corr']*(o+u))
    lim = p['sigma_hb']
    pair = (donor & other_accept)*xp.minimum(0., s+lim)*xp.maximum(0., t-lim)
    pair += (accept & other_donor)*xp.minimum(0., t+lim)*xp.maximum(0., s-lim)
    return e, pair


def _interaction(a, b, p, temperature, xp):
    """Segment-pair free energies in kJ/mol, Gerlach Eqs. 6–9."""
    e, pair = _interaction_terms(a, b, p, xp)
    hb = p['c_hb']*max(0., 1.-p['c_hb_t']+p['c_hb_t']*T0/temperature)
    return p['a_eff']*(e+hb*pair)


def _log_projection(a, b, log_weight, p, temperature, xp):
    """Log of each COSMOSPACE denominator without exponentiating large energies."""
    if xp is np:
        stable_sum = logsumexp
    else:
        from cupyx.scipy.special import logsumexp as stable_sum
    rows = max(1, 1_000_000//len(log_weight))
    out = xp.empty(len(a[0]))
    for i in range(0, len(out), rows):
        block = slice(i, i+rows)
        energy = _interaction([v[block] for v in a], b, p, temperature, xp)
        out[block] = stable_sum(log_weight-energy/(R*temperature), axis=1)
    return out


def _solve(mix, x, p, temperature, xp, tol=1e-13, cycles=20000):
    """Solve ln(Gamma) = -ln(B @ (x*Gamma)) with geometric damping."""
    kernel = None
    if len(x) <= 2048:
        logits = -_interaction(mix, mix, p, temperature, xp)/(R*temperature)
        if float(xp.max(abs(logits))) < 180.:
            kernel = xp.exp(logits)
    log_g = xp.zeros(len(x))
    log_x = xp.log(x)
    for _ in range(cycles):
        if kernel is None:
            denom = _log_projection(mix, mix, log_x+log_g, p, temperature, xp)
        else:
            denom = xp.log(kernel @ (x*xp.exp(log_g)))
        delta = -.5*(denom+log_g)
        log_g += delta
        # Subtraction of two large log activities cannot resolve an absolute
        # residual smaller than a few ulps. Keep the fixed tolerance near zero.
        if float(xp.max(abs(delta)-4.*np.finfo(float).eps*abs(log_g))) < tol:
            return log_g
    raise RuntimeError('the segment activity coefficients did not converge')


def _liquid(molecules, x, temperature, reference, backend):
    if backend == 'cpu':
        xp = np
    elif backend == 'gpu':
        import cupy as xp
    else:
        raise ValueError("backend must be 'cpu' or 'gpu'")
    x = real_array(np, host(x), 'mole fractions')
    if (not len(molecules) or x.shape != (len(molecules),) or np.any(x < 0.) or
            abs(x.sum()-1.) > 1e-8):
        raise ValueError('mole fractions that add up to one are needed')
    x = x/x.sum()
    if reference not in ('pure', 'conductor'):
        raise ValueError("the reference is 'pure' or 'conductor'")
    temperature = _positive(temperature, 'temperature')
    p = molecules[0].parameters
    # The solute-only terms and solvent volume override never enter activities.
    shared = set(p)-{'tau', 'eta', 'omega_ring', 'water_volume'}
    if any(any(m.parameters[k] != p[k] for k in shared) for m in molecules):
        raise ValueError('all molecules need the same parameters for liquid interactions')
    return x, temperature, p, xp


def _combinatorial(molecules, x, p, *, response=False):
    """Staverman–Guggenheim including the limit at infinite dilution."""
    area, volume = np.array([[m.area.sum(), m.volume] for m in molecules]).T
    phi, theta = volume/(x @ volume), area/(x @ area)
    ratio = phi/theta
    value = np.log(phi)+1.-phi-.5*p['z']*area/p['a_std']*(np.log(ratio)+1.-ratio)
    if not response:
        return value
    jac = np.outer(1.-phi, 1.-phi)
    jac -= .5*p['z']*(x @ area)/p['a_std']*np.outer(theta-phi, theta-phi)
    return value, jac


def _activities(molecules, x, temperature, reference, step, backend):
    x, temperature, p, xp = _liquid(molecules, x, temperature, reference, backend)
    blocks, weights = zip(*(m.types(step) for m in molecules))
    types = [tuple(xp.asarray(v) for v in b) for b in blocks]
    areas = [xp.asarray(a) for a in weights]

    on = np.flatnonzero(x > 0)
    mix = tuple(xp.concatenate(items) for items in zip(*(types[i] for i in on)))
    share = xp.concatenate([x[i]*areas[i] for i in on])
    share /= share.sum()
    log_g = _solve(mix, share, p, temperature, xp)
    residual = xp.empty(len(molecules))
    start = 0
    for i, (a, t) in enumerate(zip(areas, types)):
        if x[i] > 0:
            g = log_g[start:start+len(a)]
            start += len(a)
        else:
            g = -_log_projection(t, mix, xp.log(share)+log_g, p, temperature, xp)
        if reference == 'pure':
            pure = g if x[i] == 1. else _solve(t, a/a.sum(), p, temperature, xp)
            g = g-pure
        residual[i] = (a @ g)/p['a_eff']

    return host(residual), _combinatorial(molecules, x, p)


def ln_gamma(molecules, x, temperature=T0, *, reference='pure', step=.001, combinatorial=True,
             backend='cpu'):
    """Log activity coefficients of all components, including zero-fraction solutes.

    `x` is a vector of mole fractions. Reference the residual term to the
    respective pure liquids or to a conductor (reference='conductor').
    `step` is the descriptor grid width in e/Angstrom². None keeps every
    segment. `backend='gpu'` solves COSMOSPACE on a CUDA device and returns
    the component results as a NumPy array.
    """
    residual, comb = _activities(molecules, x, temperature, reference, step, backend)
    return residual+comb if combinatorial else residual


def activity_response(molecules, x, temperature=T0, *, reference='pure', step=.001,
                      combinatorial=True, backend='cpu', max_memory=2048.):
    """Implicit COSMOSPACE responses at fixed conductor surfaces.

    `ln_gamma` uses the same conventions as :func:`ln_gamma`. `dln_gamma_dn[i,j]`
    is total moles times the derivative with respect to moles of component j,
    i.e. the direction e_j − x, also defined at zero concentration. Multiply
    this matrix by a zero-sum mole-fraction change for a simplex derivative.
    `dln_gamma_dT` is per kelvin. `partial_h` and `contact_h` (kJ/mol) are
    respectively partial molar enthalpies and per-molecule mean contact
    energies. Both include separate `_misfit` and `_hb` contributions. Only
    the pure-liquid reference gives excess quantities (`g_excess`, `h_excess`,
    `s_excess`, the latter in kJ/mol/K). Other temperatures extrapolate the
    298.15 K fit. `max_memory` in MB bounds the estimated dense response work.

    The segment solve and linear responses run on `backend`. Component results
    are returned on the host. See docs/M6_COSMORS_RESPONSE.md.
    """
    from ._cosmors_response import response
    return response(molecules, x, temperature, reference, step, combinatorial, backend, max_memory)


def conformer_response(conformers, x, temperature=T0, *, energies=None, degeneracies=None,
                       step=.001, combinatorial=True, backend='cpu', max_memory=2048.,
                       max_cycle=40):
    """Self-consistent liquid populations and relaxed activity derivatives.

    Pass a nonempty sequence of `Segments` per neutral chemical species and
    one mole fraction per species. Supply fixed relative conductor energies
    in **kJ/mol** and positive statistical weights in nested sequences with
    the same grouping. Defaults use corrected `e_conductor` (hartree) from
    `segments` or `read_orcacosmo` and unit weights. Each singleton may omit
    its energy. Dielectric shifts `e_diel` alone cannot determine populations.

    Returns `populations`, `pure_populations` and their temperature slopes,
    `dpopulations_dn` and the relaxed `ln_gamma`, `dln_gamma_dn`, `dln_gamma_dT`,
    `partial_h` and excess quantities of :func:`activity_response`. Only a
    stable local equilibrium is accepted. The populations and responses
    extend the single-conformer model without refitting or changing `gsolv`.
    See docs/M6_COSMORS_CONFORMERS.md for the assumptions and limitations.
    """
    from ._cosmors_conformers import equilibrium
    return equilibrium(conformers, x, temperature, energies, degeneracies, step, combinatorial,
                       backend, max_memory, max_cycle)


def gsolv(solute, solvent, *, molar_volume=None, step=.001, backend='cpu'):
    """Solvation free energy at 298.15 K and 1 mol/L in both phases.

    `molar_volume` is a solvent volume in cm³/mol, by default the 24a model.
    Energy terms and `dgsolv` are in kJ/mol and `dgsolv_kcal` in kcal/mol.
    """
    tau, volume = _gsolv_inputs(solute, solvent, molar_volume)
    res, comb = _activities([solute, solvent], [0., 1.], T0, 'conductor', step, backend)
    return _gsolv_terms(solute, tau, volume, res, comb)


def _gsolv_inputs(solute, solvent, molar_volume):
    p = solute.parameters
    if solute.e_diel is None:
        raise ValueError('the solute needs its energy in the conductor')
    symbols = [ELEMENTS[z] for z in solute.z]
    missing = sorted(set(symbols)-set(p['tau']))
    if missing:
        raise ValueError(f'no solute surface parameter tau for {missing} in this parameter set')
    tau = [p['tau'][k] for k in symbols]
    volume = solvent.molar_volume() if molar_volume is None else molar_volume
    return tau, _positive(volume, 'molar volume')


def _gsolv_terms(solute, tau, volume, res, comb):
    p = solute.parameters
    gas = R*T0/101.325*1e6
    out = {'dielectric': solute.e_diel*KJ, 'residual': R*T0*res[0],
           'combinatorial': R*T0*comb[0], 'surface': -float(solute.atom_areas() @ tau),
           'ring': -p['omega_ring']*solute.rings,
           'volume': -R*T0*np.log(gas/volume), 'offset': -p['eta']}
    out = {k: float(v) for k, v in out.items()}
    out['dgsolv'] = sum(out.values())
    out.update(dgsolv_kcal=out['dgsolv']/4.184, molar_volume=volume)
    return out
