"""Tracked IP/EA-ADC(2) ion surfaces, IR and vibrationally resolved pole weights.

See docs/M3_ADC_ION_VIBRATION.md. Energy changes are final minus initial
in both sectors. Pole weights are integrated one-electron spectral
strengths, with no outgoing-electron wave or dipole approximation.
"""
from dataclasses import dataclass, replace

import numpy as np
from pyscf import lib
from pyscf.data import nist

from . import _vibronic, adc_vibration as av
from ._adc_ion_solve import _solve
from ._ion_band import Band
from ._population import host
from ._vibronic_ht import normal_displacements

__all__ = ['Band', 'Derivatives', 'Point', 'Scanner']


def _core_selection(core, uhf, frozen, nelec):
    """Select original occupied orbitals in each spin independently."""
    from numbers import Integral

    if uhf and (not isinstance(core, (list, tuple)) or len(core) != 2):
        raise ValueError('CVS-IP requires two UHF core lists, alpha and beta')
    groups = core if uhf else (core,)
    result = []
    for s, group in enumerate(groups):
        if (not isinstance(group, (list, tuple, np.ndarray)) or np.ndim(group) != 1 or not len(group)
                or any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < nelec[s]
                       for i in group) or len(group) != len(set(group))):
            raise ValueError('use distinct occupied core orbital indices in each spin')
        g = tuple(sorted(map(int, group)))
        inactive = set(frozen[s] if uhf else frozen)
        if inactive.intersection(g):
            raise ValueError('selected core orbitals cannot be frozen')
        result.append(g)
    return tuple(result) if uhf else result[0]


@dataclass(frozen=True)
class Point(av._Point):
    """An isolated ion and the aligned spin-resolved AO Dyson coefficients.

    RHF rows describe separate doublet partners with equal weights.
    UHF has one nonzero row for the removed or added electron.
    """
    sector: str
    channel: str
    dyson: np.ndarray
    _path: object

    @property
    def pole_strength(self):
        return self.weight

    @property
    def charge(self):
        return self.mol.charge + (-1 if self.sector == 'ea' else 1)


def _gram(center, directions, derivatives):
    """Inner products of the Dyson function and its nuclear derivatives.

    With a fixed AO order, differentiate only the signed coefficients
    numerically. For an AO on atom A, motion by u_A contributes exactly
    -u_A.grad(phi). Include both mixed terms and the overlap of gradients
    without projecting these derivatives into the central AO span.
    """
    mol = center.mol
    n, k = mol.nao, len(directions)
    shells = mol.aoslice_by_atom()
    centers = np.repeat(np.arange(mol.natm), shells[:, 3]-shells[:, 2])
    motion = -directions[:, centers, :].transpose(0, 2, 1)
    overlap = mol.intor_symmetric('int1e_ovlp')
    bra = mol.intor('int1e_ipovlp', comp=3)
    both = mol.intor('int1e_ipovlpip', comp=9).reshape(3, 3, n, n)
    gram = np.zeros((k+1, k+1))
    for spin, d in enumerate(center.dyson):
        c = np.vstack((d, derivatives[:, spin]))
        if not c.any():
            continue
        gram += (c @ overlap) @ c.T
        basis = motion*d
        mixed = sum(basis[:, a] @ bra[a] for a in range(3)) @ c.T
        gram[1:] += mixed
        gram[:, 1:] += mixed.T
        for a in range(3):
            for b in range(a+1):
                term = (basis[:, a] @ both[a, b]) @ basis[:, b].T
                gram[1:, 1:] += term if a == b else term + term.T
    gram = .5*(gram+gram.T)
    if (not np.isfinite(gram).all()
            or np.linalg.eigvalsh(gram)[0] < -1.e-9*max(1., np.max(abs(gram)))):
        raise ArithmeticError('invalid Dyson derivative Gram matrix')
    return gram


class _Reference(lib.GradScanner):
    """Optimizer view of the matched MP2 energy and gradient on the same path."""
    def __init__(self, scanner):
        self.base = scanner
        self.verbose, self.stdout, self.atmlst = scanner.verbose, scanner.stdout, None

    @property
    def mol(self):
        return self.base.mol

    @property
    def e_tot(self):
        return None if self.base.result is None else self.base.result.response.reference_energy

    def __call__(self, mol_or_geom):
        # Validate an optimizer's atom subset before advancing the shared path.
        indices = None if self.atmlst is None else np.arange(self.mol.natm)[list(self.atmlst)]
        self.base(mol_or_geom)
        grad = self.base.result.response.reference_gradient
        return self.e_tot, grad.copy() if indices is None else grad[indices]


class Scanner(av.Scanner):
    """Follow a charged doublet or an isolated UHF removal/addition channel.

    Use sector='ip', 'ea' or 'cvs-ip'. For CVS-IP select core_orbitals
    in original zero-based occupied MO numbering, separately for UHF
    alpha and beta. By default the selected cores remain correlated
    and two selected holes are allowed. Set correlate_core=False or
    include_double_core=False to change these independently.
    The call returns the total energy and gradient of
    the ion. The initial HF electron number is fixed throughout the scan.
    Use as_reference() to optimize the associated MP2 surface.

    nroots, backend, frozen, auxbasis, root_tol, z_tol, verify_count,
    origin, threshold, orbital_threshold, ambiguity_tol, min_weight and
    degeneracy_tol follow adc_vibration.Scanner. dyson_response=True
    also forms the Gram matrix of signed Dyson orbital derivatives on
    each call to hessian() or directional().
    """

    _derivative_name = 'pole_derivative'

    def __init__(self, mf, sector, index=0, *, core_orbitals=None, dyson_response=False,
                 correlate_core=True, include_double_core=True, **kwargs):
        if sector not in ('ip', 'ea', 'cvs-ip'):
            raise ValueError('choose ip, ea or cvs-ip')
        if (sector == 'cvs-ip') != (core_orbitals is not None):
            raise ValueError('specify core_orbitals exactly for CVS-IP')
        if not isinstance(dyson_response, (bool, np.bool_)):
            raise TypeError('dyson_response must be boolean')
        if not all(isinstance(x, (bool, np.bool_)) for x in (correlate_core, include_double_core)):
            raise TypeError('CVS flags must be boolean')
        if core_orbitals is None and not (correlate_core and include_double_core):
            raise ValueError('specify CVS options only for CVS-IP')
        self.correlate_core, self.include_double_core = bool(correlate_core), bool(include_double_core)
        self.sector, self._sector = sector, sector.upper()
        self.core_orbitals = None
        self.dyson_response = bool(dyson_response)
        super().__init__(mf, index=index, **kwargs)
        if core_orbitals is not None:
            self.core_orbitals = _core_selection(core_orbitals, self.uhf, self.frozen, self.mol.nelec)
            self._settings = self._model_key()

    def _model_key(self):
        return (*super()._model_key(), self.sector, self.core_orbitals,
                self.correlate_core, self.include_double_core)

    def _orbital_score(self, mf):
        score = super()._orbital_score(mf)
        if self.core_orbitals:
            score = min(score, av._space_overlap(self.base, mf, self.core_orbitals, self.uhf))
        return score

    def _solver(self, mf, frozen):
        kind = 'ea' if self.sector == 'ea' else 'ip'
        return _solve(mf, self.uhf, kind, self.core_orbitals, frozen, self.nroots,
                      self.backend, self.auxbasis, self.root_tol, correlate_core=self.correlate_core,
                      include_double_core=self.include_double_core)

    def _point(self, mf, tracker, *data):
        response = data[0]
        d = host(tracker._reference.moments[0]).copy()
        if self.uhf:
            s = int(np.argmax(np.abs(response.delta_occupations)))
            channel = ('alpha', 'beta')[s]
            if np.linalg.norm(d[1-s]) > 1.e-8:
                raise ArithmeticError('Dyson amplitude disagrees with the removed or added spin')
        else:
            channel = 'both'
            d = np.repeat(d/np.sqrt(2.), 2, axis=0)
        d.flags.writeable = False
        result = Point(*data, self.sector, channel, d, self._path)
        if not np.isclose(np.sum((d @ mf.get_ovlp())*d), result.weight, atol=1.e-9, rtol=1.e-8):
            raise ArithmeticError('Dyson norm disagrees with the tracked pole strength')
        return result

    @staticmethod
    def _observable(point):
        return point.weight

    @staticmethod
    def _cartesian(*data):
        return Derivatives(*data)

    def _differentiate(self, directions, step, order, min_overlap, cartesian):
        """Return the pole derivative and optionally the Dyson function Gram matrix."""
        if self.dyson_response:
            derivatives = np.zeros((len(directions), 2, self.mol.nao))

        def collect(j, scale, p):
            derivatives[j] += scale*p.dyson

        out = super()._differentiate(directions, step, order, min_overlap, cartesian,
                                     collect if self.dyson_response else None)
        if self.dyson_response:
            gram = _gram(self.result, directions, derivatives)
            if cartesian:
                return replace(out, dyson_gram=gram)
            out['dyson_gram'] = gram
        return out

    def as_reference(self):
        """Return a gradient scanner of the matched MP2 surface, sharing root history."""
        return _Reference(self)


@dataclass(frozen=True)
class Derivatives(av._Derivatives):
    """Total ion and MP2 Hessians, static polar tensors and pole derivatives.

    pole_derivative has (atom, Cartesian) order in inverse bohr. If
    computed, dyson_gram is the matrix of scalar products among the
    central Dyson orbital and its Cartesian derivatives in bohr.
    """
    pole_derivative: np.ndarray
    step: float
    order: int
    samples: tuple
    dyson_gram: np.ndarray | None = None

    def band(self, final=None, *, mass=None, channel=None, operator='constant',
             stationarity_tol=1.e-4):
        """Build a harmonic removal or addition band from the MP2 minimum.

        Omit final for a vertical-gradient model. Supply a second set of
        derivatives at the tracked ion minimum for an adiabatic Hessian
        model. mass gives the common isotope masses in amu. The default
        pole strength includes both partners of an RHF doublet or the
        individual tracked UHF spin. Choose channel='alpha' or 'beta'
        for a specific electron spin. operator='constant' uses the
        Franck-Condon approximation. 'pole' linearizes the scalar square
        root of the pole strength. 'dyson' linearizes the entire Dyson
        function, including the motion of its AO basis. Both expansions
        are taken at the initial minimum.
        """
        p = self.point
        if operator not in ('constant', 'pole', 'dyson'):
            raise ValueError('choose operator constant, pole or dyson')
        if operator == 'dyson' and self.dyson_gram is None:
            raise ValueError('set dyson_response=True for the initial Hessian')
        if channel is None:
            channel = p.channel
        if channel != p.channel and (p.channel != 'both' or channel not in ('alpha', 'beta')):
            raise ValueError('requested spin channel is absent from this tracked state')
        scale = 1. if channel == p.channel else .5
        av._stationary(p.response.reference_gradient, stationarity_tol)
        if final is None:
            model, info = _vibronic.gradient_model(
                p.mol, self.reference_hessian, p.response.omega, p.gradient,
                None, mass, 0., signed=True)
            info['model'] = 'vg'
        else:
            if (not isinstance(final, Derivatives) or final.point._path is not p._path
                    or final.point.sector != p.sector or final.point.channel != p.channel):
                raise ValueError('use two Hessians from the same tracked scanner')
            av._stationary(final.point.gradient, stationarity_tol)
            gap = final.point.energy - p.response.reference_energy
            model, info = _vibronic.adiabatic_model(
                p.mol, self.reference_hessian, final.point.mol, final.hessian, gap,
                None, mass, signed=True)
            info.update(model='ah', excited_hessian_asymmetry=final.asymmetry)
        info.update(operator=operator, hessian_asymmetry=self.reference_asymmetry,
                    vertical_energy_ev=p.response.omega*nist.HARTREE2EV)
        gram = None
        if operator != 'constant':
            dx = normal_displacements(model['frequency'], info['modes'])
            if operator == 'pole':
                # Fixed normalized Dyson shape. The amplitude is sqrt(P).
                pole = float(p.pole_strength)
                if not 0. < scale*pole < np.inf:
                    raise ValueError('linearizing sqrt(P) requires a finite positive pole strength')
                a = np.sqrt(pole)
                dp = np.einsum('max,ax->m', dx, self.pole_derivative)
                with np.errstate(over='ignore', invalid='ignore'):
                    amplitude = np.r_[a, dp/(2*a)]
                    gram = scale*np.outer(amplitude, amplitude)
                if not np.isfinite(gram).all():
                    raise ArithmeticError('nonfinite pole linearization, check the strength and derivatives')
            else:
                t = np.zeros((len(dx)+1, self.dyson_gram.shape[0]))
                t[0, 0] = 1.
                t[1:, 1:] = dx.reshape(len(dx), -1)
                gram = scale*(t @ self.dyson_gram @ t.T)
        return Band(p.sector, model['frequency'], model['displacement'],
                    model['e00']*nist.HARTREE2EV/nist.HARTREE2WAVENUMBER,
                    scale*p.pole_strength, final_frequency=model.get('excited_frequency'),
                    duschinsky=model.get('duschinsky'), dyson_gram=gram,
                    channel=channel, info=info)
