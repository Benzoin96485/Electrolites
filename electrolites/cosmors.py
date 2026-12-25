"""openCOSMO-RS: sigma profiles, activity coefficients and solvation free energies.

``segments(mf)`` turns a gas-phase SCF object into the screening charges of the
molecule in a conductor. ``ln_gamma`` gives activity coefficients of a mixture and
``gsolv`` the solvation free energy of a neutral solute with the parameters
openCOSMO-RS 24a (Mueller et al. 2025). Equations and sources: ``docs/M6_COSMORS.md``.
"""
import numpy as np
from pyscf.data import nist
from pyscf.data.elements import ELEMENTS
from pyscf.data.elements import charge as nuclear_charge
from scipy import constants

from . import _eeq, moist
from ._population import host

R = constants.R/1000.
KJ = nist.HARTREE2J*constants.N_A/1000.
T0 = 298.15
#: functional and basis of the parameterization: BP86 with the PW92 local correlation
XC, BASIS = 'b88,p86-pz+pw', 'def2-tzvpd'
#: openCOSMO-RS 24a in kJ/mol, Angstrom and e: Table 1 of 10.1016/j.fluid.2024.114250
#: (CC BY 4.0); r_corr, z and the slope of c_hb(T) from the ORCA 7 manual.
PARAMETERS = {'r_av': .5, 'r_corr': 1., 'a_eff': 5.925, 'alpha': 7281., 'f_corr': 2.4,
              'c_hb': 43327., 'c_hb_t': 1.5, 'sigma_hb': .00961, 'a_std': 41.624, 'z': 10.,
              'eta': -18.61, 'omega_ring': 1.1,
              'tau': {'H': .123, 'C': .096, 'N': .003, 'O': .015, 'F': .023, 'Si': .018,
                      'P': .015, 'S': .146, 'Cl': .143, 'I': .891}}
#: cavity radii (Angstrom) that ORCA 7 prints for COSMO-RS
RADII = {'H': 1.3, 'C': 2., 'N': 1.83, 'O': 1.72, 'F': 1.72, 'Si': 2.2, 'P': 2.106, 'S': 2.16,
         'Cl': 2.05, 'Br': 2.16, 'I': 2.32}
#: share of sigma in the density averaged with r_corr (Klamt et al. 1998)
ORTHOGONAL = .816
#: molar volume of liquid water at 298.15 K, 18.0153 g/mol over 0.99705 g/cm^3
WATER = 18.0153/.99705


def _average(x, area, sigma, radius):
    """Charge densities averaged over the surroundings (Angstrom, e/Angstrom^2)."""
    r2 = area/np.pi
    width = r2+radius**2
    out = np.empty(len(x))
    step = max(1, 20_000_000//len(x))
    for i in range(0, len(x), step):
        d2 = ((x[i:i+step, None]-x)**2).sum(axis=2)
        w = r2*radius**2/width*np.exp(-d2/width)
        out[i:i+step] = w @ sigma/w.sum(axis=1)
    return out


def ring_atoms(z, x):
    """Number of atoms in rings; bonds are shorter than 1.3 times the covalent radii."""
    z, x = _eeq.check(z), np.asarray(x, dtype=float)
    r = np.linalg.norm(x[:, None]-x, axis=2)
    bond = r < 1.3*(_eeq.COVALENT[z-1][:, None]+_eeq.COVALENT[z-1])
    np.fill_diagonal(bond, False)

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
    """Surface segments of one molecule in a conductor (Angstrom, e, hartree).

    coords, area, charge, atom : positions, areas, screening charges and atom
        numbers of the segments. z : nuclear charges. volume : cavity volume.
    e_diel : energy in the conductor minus the gas phase. rings : atoms in rings.
    """

    def __init__(self, coords, area, charge, atom, z, volume, e_diel=None, rings=0, parameters=None):
        self.parameters = {**PARAMETERS, **(parameters or {})}
        self.coords, self.area, self.charge = (np.asarray(v, dtype=float)
                                               for v in (coords, area, charge))
        self.atom, self.z = np.asarray(atom, dtype=int), np.asarray(z, dtype=int)
        n = len(self.area)
        if self.coords.shape != (n, 3) or self.charge.shape != (n,) or self.atom.shape != (n,):
            raise ValueError('inconsistent segment data')
        if not (self.area > 0.).all() or not volume > 0.:
            raise ValueError('areas and volume must be positive')
        self.volume, self.e_diel, self.rings = float(volume), e_diel, rings
        raw = self.charge/self.area
        self.sigma = _average(self.coords, self.area, raw, self.parameters['r_av'])
        self.surroundings = _average(self.coords, self.area, raw, self.parameters['r_corr'])

    def atom_areas(self):
        return np.bincount(self.atom, self.area, len(self.z))

    def moments(self, order=6):
        """Integrals of sigma^l over the surface for l = 0 ... order."""
        return np.array([(self.area*self.sigma**i).sum() for i in range(order+1)])

    def hb_moments(self, threshold=(.0085, .01, .012, .014)):
        """Acceptor and donor moments: excess of |sigma| over the thresholds."""
        s = self.sigma*np.array([[1.], [-1.]])
        return np.array([[(self.area*np.maximum(v-t, 0.)).sum() for t in threshold] for v in s])

    def profile(self, step=.001, limit=.03):
        """Grid of sigma and the area on it, divided linearly between neighbours."""
        n = int(round(limit/step))
        at = np.clip(self.sigma/step, -n, n)+n
        i = np.minimum(np.floor(at).astype(int), 2*n-1)
        area = np.bincount(i, self.area*(i+1-at), 2*n+1)+np.bincount(i+1, self.area*(at-i), 2*n+1)
        return step*np.arange(-n, n+1), area

    def molar_volume(self):
        """Molar volume (cm^3/mol) of the pure liquid from the QSPR model of 24a."""
        if sorted(self.z) == [1, 1, 8]:
            return WATER
        m = self.moments(4)
        return float(.6977*self.area.sum()-.3161e4*m[2]+.03244e8*m[4]+.9431*len(self.z)
                     +8.113*(self.z == 14).sum()-.07067)

    def types(self, step=.001):
        """Segment types (sigma, sigma orthogonal, hydrogen flag) and their areas.

        sigma and the density of the surroundings are divided linearly over a grid;
        step=None keeps every segment.
        """
        hydrogen = self.z[self.atom] == 1
        if step is None:
            s, c, h, area = self.sigma, self.surroundings, hydrogen, self.area
        else:
            keys, areas = [], []
            low = [np.floor(v/step).astype(int) for v in (self.sigma, self.surroundings)]
            part = [v/step-i for v, i in zip((self.sigma, self.surroundings), low)]
            for i in (0, 1):
                for j in (0, 1):
                    keys.append(np.column_stack((low[0]+i, low[1]+j, hydrogen)))
                    areas.append(self.area*(part[0] if i else 1.-part[0])
                                 * (part[1] if j else 1.-part[1]))
            keys, back = np.unique(np.vstack(keys), axis=0, return_inverse=True)
            area = np.bincount(back.ravel(), np.concatenate(areas))
            keep = area > 0.
            s, c, h = step*keys[keep, 0], step*keys[keep, 1], keys[keep, 2] == 1
            area = area[keep]
        return (s, c-ORTHOGONAL*s, h), area


def segments(mf, *, cavity='ISWIG', lebedev_order=29, point_potential=True, radii=None,
             rings=None, parameters=None):
    """Segments of a molecule from a gas-phase SCF object.

    The object is converged in the gas phase, if necessary, and in a conductor
    (C-PCM with an infinite dielectric constant) at the same geometry. The charges
    are corrected for the solute charge outside of the cavity.

    cavity, lebedev_order, point_potential : as in ``moist.attach``; the defaults are
    close to the calculations behind 24a. radii : dictionary of radii (Angstrom) that
    replaces entries of ``RADII``. rings : number of atoms in rings, by default from
    the geometry.
    """
    mol = mf.mol
    if mol.charge:
        raise ValueError('openCOSMO-RS 24a is parameterized for neutral molecules')
    if hasattr(mf, 'with_solvent'):
        raise ValueError('a gas-phase SCF object is needed')
    z = [nuclear_charge(e) for e in mol.elements]
    known = {**RADII, **(radii or {})}
    missing = sorted({ELEMENTS[i] for i in z}-set(known))
    if missing:
        raise ValueError(f'no COSMO-RS radius for {missing}')
    table = np.zeros(120)
    for key, value in known.items():
        table[nuclear_charge(key)] = value/nist.BOHR
    gas = mf if mf.converged else mf.copy()
    if not mf.converged:
        gas.kernel()
    solution = moist.attach(mf.copy(), 'C-PCM', np.inf, cavity=cavity,
                            lebedev_order=lebedev_order, radii_table=table,
                            point_potential=point_potential)
    solution.kernel(gas.make_rdm1())
    if not (gas.converged and solution.converged):
        raise RuntimeError('SCF not converged')
    solvent, surface = solution.with_solvent, solution.with_solvent._host
    dm = host(solution.make_rdm1())
    v = host(solvent._solute(solvent._xp.asarray(dm))[0])
    q = host(solvent.charges(solvent._xp.asarray(dm)))
    # Lagrangian correction: the total charge is that of the solute, with the sign changed.
    unit = host(solvent.model.matrix()).sum(axis=1)
    shift = -(q.sum()+mol.charge)/unit.sum()*unit
    atom = np.repeat(np.arange(mol.natm), [j-i for i, j in surface['gslice_by_atom']])
    out = Segments(surface['grid_coords']*nist.BOHR, surface['area']*nist.BOHR**2, q+shift, atom, z,
                   surface.volume()*nist.BOHR**3,
                   float(solution.e_tot-gas.e_tot+.5*(shift @ v)),
                   ring_atoms(z, mol.atom_coords()) if rings is None else rings, parameters)
    out.scf = {'gas': gas, 'conductor': solution, 'outlying_charge': float(q.sum()+mol.charge)}
    return out


def _interaction(a, b, p, temperature):
    """Interaction energies (kJ/mol) of two sets of segment types."""
    (s, o, h), (t, u, g) = a, b
    s, o, h = s[:, None], o[:, None], h[:, None]
    e = .5*p['a_eff']*p['alpha']*((s+t)**2+p['f_corr']*(s+t)*(o+u))
    hb = p['c_hb']*max(0., 1.-p['c_hb_t']+p['c_hb_t']*T0/temperature)
    # Hydrogen is the only donor.
    lim = p['sigma_hb']
    pair = h*np.minimum(0., s+lim)*np.maximum(0., t-lim)
    pair = pair+g*np.minimum(0., t+lim)*np.maximum(0., s-lim)
    return e+p['a_eff']*hb*pair


def _solve(boltzmann, x, tol=1e-13, cycles=20000):
    """Segment activity coefficients g = 1/(B x g) of the mixture."""
    g = np.ones(len(x))
    for _ in range(cycles):
        # Geometric damping keeps g positive.
        new = np.sqrt(g/(boltzmann @ (x*g)))
        change = abs(new/g-1.).max()
        g = new
        if change < tol:
            return g
    raise RuntimeError('the segment activity coefficients did not converge')


def ln_gamma(molecules, x, temperature=T0, *, reference='pure', step=.001, combinatorial=True):
    """Logarithmic activity coefficients of the molecules in a mixture.

    molecules : list of ``Segments``. x : mole fractions, zero for infinite dilution.
    reference : 'pure' liquids or the ideal 'conductor' for the residual part.
    step : grid of the segment types (e/Angstrom^2), None for no grid.
    """
    x = np.asarray(x, dtype=float)
    if x.shape != (len(molecules),) or not (x >= 0.).all() or not abs(x.sum()-1.) < 1e-8:
        raise ValueError('mole fractions that add up to one are needed')
    if reference not in ('pure', 'conductor') or not temperature > 0.:
        raise ValueError("the reference is 'pure' or 'conductor' and T must be positive")
    p = molecules[0].parameters
    if any(m.parameters != p for m in molecules):
        raise ValueError('all molecules need the same parameters')
    types, areas = zip(*(m.types(step) for m in molecules))

    def residual(x):
        """Residual parts with the conductor as reference."""
        on = [i for i, v in enumerate(x) if v > 0.]
        mix = [np.concatenate([types[i][k] for i in on]) for k in range(3)]
        share = np.concatenate([x[i]*areas[i] for i in on])
        share /= share.sum()
        g = _solve(np.exp(-_interaction(mix, mix, p, temperature)/(R*temperature)), share)
        return np.array([-(a @ np.log(np.exp(-_interaction(t, mix, p, temperature)
                                             / (R*temperature)) @ (share*g)))/p['a_eff']
                         for t, a in zip(types, areas)])
    out = residual(x)
    if reference == 'pure':
        out -= [residual(row)[i] for i, row in enumerate(np.eye(len(x)))]
    if combinatorial:
        # Staverman and Guggenheim, with cavity volumes and areas.
        area, volume = np.array([[m.area.sum(), m.volume] for m in molecules]).T
        phi, theta = volume/(x @ volume), area/(x @ area)
        ratio = phi/theta
        out = out+np.log(phi)+1.-phi-.5*p['z']*area/p['a_std']*(np.log(ratio)+1.-ratio)
    return out


def gsolv(solute, solvent, *, molar_volume=None, step=.001):
    """Solvation free energy at 298.15 K for 1 mol/L in both phases, and its parts (kJ/mol).

    solute, solvent : ``Segments``. molar_volume : of the solvent (cm^3/mol), by
    default from the model of 24a. Returns a dictionary; 'dgsolv_kcal' is the sum
    in kcal/mol.
    """
    p = solute.parameters
    if solute.e_diel is None:
        raise ValueError('the solute needs its energy in the conductor')
    tau = {nuclear_charge(k): v for k, v in p['tau'].items()}
    missing = sorted({ELEMENTS[i] for i in solute.z}-{ELEMENTS[i] for i in tau})
    if missing:
        raise ValueError(f'the 24a table has no surface parameter tau for {missing}')
    volume = solvent.molar_volume() if molar_volume is None else float(molar_volume)
    if not volume > 0.:
        raise ValueError('the molar volume must be positive')
    pair = dict(molecules=[solute, solvent], x=[0., 1.], reference='conductor', step=step)
    total = ln_gamma(**pair)[0]
    res = ln_gamma(combinatorial=False, **pair)[0]
    gas = R*T0/101.325*1e6
    out = {'dielectric': solute.e_diel*KJ, 'residual': R*T0*res, 'combinatorial': R*T0*(total-res),
           'surface': -float(solute.atom_areas() @ [tau[i] for i in solute.z]),
           'ring': -p['omega_ring']*solute.rings,
           'volume': -R*T0*np.log(gas/volume), 'offset': -p['eta']}
    out = {k: float(v) for k, v in out.items()}
    out['dgsolv'] = sum(out.values())
    out.update(dgsolv_kcal=out['dgsolv']/4.184, molar_volume=volume)
    return out
