"""Conditional nuclear-spin statistics for an equivalent pair (I13).

The two traces use eigenvalues of the *rotation* that exchanges the pair.
The nuclear-spin labels depend on both the isotope and the specified
electronic and vibrational exchange parities. See docs/M3_ROTOR_SPIN.md.
"""
from dataclasses import dataclass, field, replace
from numbers import Integral, Real

import numpy as np
from pyscf.data import nist
from scipy.special import xlogy

from .anharmonic import _number
from .vibrational_average import _KB, _array, _directions


@dataclass(frozen=True)
class SpinStatistics:
    """Nuclear-spin statistics for one pair of equivalent nuclei.

    Both electronic_parity and vibrational_parity are required. Give +1
    for symmetric and -1 for antisymmetric under exchange of the pair.
    For one antisymmetric normal mode, vibrational_parity='thermal'
    includes both parity ladders with their harmonic weights. The default
    ortho_fraction=None gives spin equilibrium. A fraction in [0,1] holds
    that composition fixed at all temperatures, including 0 K.

    For the H/D model, 'auto' recognizes H2/D2 or bent H2O/D2O and
    verifies the exchange axis on a field with geometry. Given only
    constants specify the isotope and, for a top, exchange_axis (index of
    the principal axis for the exchanging half turn). odd_mode identifies
    the one antisymmetric coordinate in a manual model. Use linear rotors
    only for homonuclear diatomics. Spectator spin factors are omitted.

    For a general homonuclear diatomic specify nuclear_spin=I for each
    nucleus and leave isotope='auto'. Give symmetric_fraction for a fixed
    fraction in the symmetric *pair-spin* subspace. The electronic sign
    is the exchange character, including for I=0. This is a mechanical
    rigid rotor without electronic fine structure. See M3_ROTOR_PAIR.md.
    """

    isotope: str = 'auto'
    electronic_parity: int = field(kw_only=True)
    vibrational_parity: int | str = field(kw_only=True)
    ortho_fraction: float | None = field(default=None, kw_only=True)
    exchange_axis: int | None = field(default=None, kw_only=True)
    odd_mode: int | None = field(default=None, kw_only=True)
    nuclear_spin: float | None = field(default=None, kw_only=True)
    symmetric_fraction: float | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if not isinstance(self.isotope, str) or self.isotope not in ('1H', '2H', 'auto'):
            raise ValueError("isotope must be '1H', '2H' or 'auto'")
        for name in ('electronic_parity', 'vibrational_parity'):
            parity = getattr(self, name)
            if name == 'vibrational_parity' and isinstance(parity, str) and parity == 'thermal':
                continue
            if isinstance(parity, bool) or not isinstance(parity, Integral) or parity not in (-1, 1):
                raise ValueError('give each exchange parity explicitly as +1 or -1')
        if self.ortho_fraction is not None and _number(self.ortho_fraction, 'ortho_fraction') > 1:
            raise ValueError('ortho_fraction must be in [0, 1]')
        if self.nuclear_spin is not None:
            spin = self.nuclear_spin
            # Both pair dimensions must fit signed 64-bit integers.
            if (isinstance(spin, bool) or not isinstance(spin, Real)
                    or not 0 <= spin <= 2**31-1 or not (2.*spin).is_integer()):
                raise ValueError('nuclear_spin must be a nonnegative integer or half-integer '
                                 'with representable pair weights')
            if self.isotope != 'auto' or self.ortho_fraction is not None:
                raise ValueError('use nuclear_spin with symmetric_fraction and no isotope label')
            if (self.exchange_axis is not None or self.odd_mode is not None
                    or self.vibrational_parity != 1):
                raise ValueError('nuclear_spin requires a diatomic stretch with vibrational_parity=+1')
            if self.symmetric_fraction is not None:
                x = _number(self.symmetric_fraction, 'symmetric_fraction')
                if x > 1. or (spin == 0 and x != 1.):
                    raise ValueError('symmetric_fraction must be in [0, 1] and equal 1 for spin zero')
        elif self.symmetric_fraction is not None:
            raise ValueError('symmetric_fraction requires explicit nuclear_spin')
        i = self.exchange_axis
        if i is not None and (isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < 3):
            raise ValueError('exchange_axis must be a principal axis index in 0, 1, 2')
        k = self.odd_mode
        if k is not None and (isinstance(k, bool) or not isinstance(k, Integral) or k < 0):
            raise ValueError('odd_mode must be a nonnegative normal mode index')


def _field_spin(ff, b, spin):
    """Match isotopes, principal-axis order and the half turn at equilibrium."""
    if not isinstance(spin, SpinStatistics):
        raise ValueError('spin must be a SpinStatistics object')
    if not any(key in ff for key in ('mass', 'coords', 'atoms')):
        # A direct spectral model, as in ensemble, requires explicit labels.
        return spin
    n = len(b)
    if not all(key in ff for key in ('mass', 'coords', 'atoms')):
        raise ValueError('supply all of atoms, mass and coords for spin statistics on a force field')
    z = _array(ff['atoms'], 'atoms', (n,))
    if spin.nuclear_spin is not None:
        if n != 2 or z[0] != z[1] or z[0] <= 0 or z[0] != int(z[0]):
            raise ValueError('nuclear_spin requires a homonuclear diatomic molecule')
        i, j = 0, 1
    else:
        if n == 2 and not np.array_equal(z, [1, 1]):
            raise ValueError('use explicit nuclear_spin for other homonuclear diatomics')
        if n == 3 and not np.array_equal(np.sort(z), [1, 1, 8]):
            raise ValueError('spin statistics on nonlinear molecular fields require H2O or D2O')
        i, j = np.flatnonzero(z == 1)
    mass = _array(ff['mass'], 'mass', (n,))
    if mass[i] != mass[j] or np.any(mass <= 0.):
        raise ValueError('spin statistics require an equivalent pair with identical isotope masses')
    isotope = spin.isotope
    if z[i] == 1:
        label = next((key for key, m in [('1H', 1.007825), ('2H', 2.014102)]
                      if abs(mass[i]-m) < 5.e-4), None)
        if spin.nuclear_spin is None:
            if label is None or isotope not in ('auto', label):
                raise ValueError('isotope assignment inconsistent with the H/D mass in amu')
            isotope = label
        elif label is not None and spin.nuclear_spin != {'1H': .5, '2H': 1.}[label]:
            raise ValueError('nuclear_spin inconsistent with the H/D mass in amu')
    x = _array(ff['coords'], 'coords', (n, 3))
    m = mass*nist.AMU2AU
    r = x-m @ x/m.sum()
    rr = (m[:, None]*r).T @ r
    inertia = np.trace(rr)*np.eye(3)-rr
    moments = np.linalg.eigvalsh(inertia)[-n:]
    if np.min(moments) <= 0 or not np.allclose(np.sort(2*b)*moments[::-1], 1., rtol=1.e-8, atol=0.):
        raise ValueError('rotational constants inconsistent with the isotope geometry')
    axis, odd = None, None
    if n == 3:
        # The bisector passes through the oxygen and the midpoint of HH.
        bisector = .5*(x[i]+x[j])-x[z == 8][0]
        length = np.linalg.norm(bisector)
        if length < 1.e-6 or np.linalg.norm(x[i]-x[j]) < 1.e-6:
            raise ValueError('a bent geometry with distinct nuclei is required')
        u = bisector/length
        turned = 2*(r @ u)[:, None]*u-r
        exchanged = r.copy()
        exchanged[[i, j]] = r[[j, i]]
        if abs(turned-exchanged).max() > 1.e-6:
            raise ValueError('a half turn must exchange the equivalent nuclei')
        matches = np.flatnonzero(abs(2*b*(u @ inertia @ u)-1.) < 1.e-6)
        if len(matches) != 1:
            raise ValueError('exchange axis is not a unique principal axis')
        axis = int(matches[0])
        # Transform displacement vectors by the same half turn and
        # exchange their atom labels. Do not assume an ordering by energy.
        d = _directions(ff, x)
        turned = 2*(d @ u)[..., None]*u-d
        turned[:, [i, j]] = turned[:, [j, i]]
        scale = abs(d).max(axis=(1, 2))
        symmetric = abs(d-turned).max(axis=(1, 2)) < 1.e-4*scale
        antisymmetric = abs(d+turned).max(axis=(1, 2)) < 1.e-4*scale
        if symmetric.sum() != 2 or antisymmetric.sum() != 1:
            raise ValueError('water requires two even modes and one well-defined odd mode')
        odd = int(np.flatnonzero(antisymmetric)[0])
    if spin.exchange_axis is not None and spin.exchange_axis != axis:
        raise ValueError('exchange_axis inconsistent with the isotope geometry')
    if spin.odd_mode is not None and spin.odd_mode != odd:
        raise ValueError('odd_mode inconsistent with the displacement symmetries')
    return replace(spin, isotope=isotope, exchange_axis=axis, odd_mode=odd)


def _j1(b, axis):
    """Explicit odd J=1 levels and projections, plus the even level of a top."""
    if len(b) == 2:
        return np.array([b.sum()]), np.ones((1, 2)), np.array([1])
    proj = 1.-np.eye(3)
    return proj @ b, proj, proj[:, axis].astype(int)


def _boltzmann(gap, kt):
    """Boltzmann factors at nonnegative gaps including the zero-T limit."""
    gap, kt = np.broadcast_arrays(gap, kt)
    with np.errstate(over='ignore'):
        exponent = np.divide(gap, kt, out=np.full_like(kt, np.inf), where=kt > 0)
    return np.where(gap == 0., 1., np.exp(-exponent))


def _parity_traces(b, t, axis, rtol, max_j, allowed):
    """Sum allowed rotational parities relative to their own ground energies."""
    from .vibrational_rotor import _bounds, _shell

    # Even and odd under the exchange rotation, before nuclear-spin weights.
    kt = t.reshape(-1)*_KB
    energy, proj, parity = _j1(b, axis)
    ground = np.array([0., energy[parity == 1].min()])
    deg = np.array([1, 3*np.count_nonzero((parity == 1) & (energy == ground[1]))])
    excited = np.zeros((t.size, 2))
    numer = np.zeros((t.size, 2, len(b)))
    tail = np.zeros_like(excited)
    err = np.zeros_like(excited)
    # I=0 diatomics have only one allowed parity. Its first level
    # may be J=1 even in equilibrium and at zero temperature.
    first = max(allowed)
    if max_j < first:
        raise RuntimeError('the odd sector requires J=1, increase max_j')
    step = 2 if len(allowed) == 1 else 1
    last = np.full(t.size, first, int)
    active = np.arange(t.size)
    for j in range(first, int(max_j)+1, step):
        if j > 1:
            energy, proj = _shell(b, j, axis=axis)
            parity = (np.arange(len(energy))-j) % 2
        for p in allowed:
            if j == 0:
                # Ground J=0 has unit degeneracy and zero J².
                continue
            selected = parity == p
            if not np.any(selected):
                continue
            gap = energy[selected]-ground[p]
            weight = (2*j+1)*_boltzmann(gap, kt[active, None])
            # Preserve exponentially small excited populations for log1p.
            excited[active, p] += weight[:, gap > 0.].sum(axis=1)
            numer[active, p] += weight @ proj[selected]
        active = active[kt[active] > 0.]
        if not len(active):
            break
        with np.errstate(over='ignore'):
            a = b.min()/kt[active]
        for p in allowed:
            # The odd sector starts at J=1. Its excitations are bounded
            # below by min(B) * (J(J+1) - 2), including asymmetric tops.
            z, m = _bounds(a, j+step, len(b)-1, offset=2*p)
            partition = deg[p]+excited[active, p]
            tail[active, p], err[active, p] = z/partition, m/partition
        last[active] = j
        # Bound each parity separately in absolute error. A tiny sector
        # in equilibrium can still be the entire fixed-composition sample.
        active = active[(err[active] > rtol).any(axis=1)]
        if not len(active):
            break
    if len(active):
        bad = t.reshape(-1)[active].max()
        raise RuntimeError(f'rotor tail exceeds rtol at {bad:g} K, increase max_j above {max_j}')
    return ground, deg, excited, numer, tail, err, last


def _spin_ensemble(b, t, spin, rtol, max_j, odd_frequency):
    """Assign nuclear spin, vibrational parity and fixed or equilibrium populations."""
    if not isinstance(spin, SpinStatistics):
        raise ValueError('spin must be a SpinStatistics object')
    generic = spin.nuclear_spin is not None
    if not generic and spin.isotope == 'auto':
        raise ValueError('specify the isotope or nuclear_spin when no geometry is supplied')
    if generic and len(b) != 2:
        raise ValueError('nuclear_spin requires a homonuclear diatomic molecule')
    axis = spin.exchange_axis
    if (len(b) == 2) != (axis is None):
        raise ValueError('specify exchange_axis only and always for a nonlinear rotor')
    thermal = spin.vibrational_parity == 'thermal'
    if axis is None and (spin.vibrational_parity != 1 or spin.odd_mode is not None):
        raise ValueError('diatomic stretching has vibrational_parity=+1 and no odd mode')
    if thermal:
        odd_frequency = _number(odd_frequency, 'odd_frequency', np.finfo(float).tiny)
    elif odd_frequency is not None:
        raise ValueError("odd_frequency requires vibrational_parity='thermal'")
    kt = t.reshape(-1)*_KB
    # The symmetric spin subspace has n diagonal product states and
    # one state per unordered pair. Its required rotation character
    # includes the total boson/fermion sign and both supplied signs.
    twice = int(2.*spin.nuclear_spin) if generic else {'1H': 1, '2H': 2}[spin.isotope]
    n = twice+1
    total = (-1)**twice
    parity_sign = 1 if thermal else int(spin.vibrational_parity)
    symmetric = int(total*int(spin.electronic_parity)*parity_sign < 0)
    g = np.empty(2, np.int64)
    g[symmetric], g[1-symmetric] = n*(n+1)//2, n*(n-1)//2
    allowed = (symmetric,) if n == 1 else (0, 1)
    ground, deg, excited, numer, tail, err, last = _parity_traces(b, t, axis, rtol, max_j, allowed)
    reduced = deg+excited
    moments = numer/reduced[..., None]
    log_scaled = np.zeros_like(reduced)
    for p in allowed:
        log_scaled[:, p] = np.log(float(g[p])*deg[p])+np.log1p(excited[:, p]/deg[p])
    odd_vibration = np.full_like(reduced, float(parity_sign < 0))
    even_vibration = 1.-odd_vibration
    if thermal:
        # Joint even/odd sectors of rotation * vibration. For each total
        # parity, a single odd vibrational quantum swaps the rotor parity.
        # Divide out the unrestricted harmonic partition of this oscillator.
        cost = ground[::-1]+odd_frequency
        origin = np.minimum(ground, cost)
        same = reduced*_boltzmann(ground-origin, kt[:, None])
        flipped = reduced[:, ::-1]*_boltzmann(cost-origin, kt[:, None])
        odd_vibration = flipped/(same+flipped)
        even_vibration = same/(same+flipped)
        moments = (even_vibration[..., None]*moments
                   + odd_vibration[..., None]*moments[:, ::-1])
        tail = even_vibration*tail+odd_vibration*tail[:, ::-1]
        err = even_vibration*err+odd_vibration*err[:, ::-1]
        boltz = _boltzmann(odd_frequency, kt)
        reduced = (same+flipped)/(1.+boltz[:, None])
        log_scaled = np.log(g*reduced)
        log_scaled[:, 0] = (np.log(g[0])+np.log1p(excited[:, 0]+flipped[:, 0])
                            - np.log1p(boltz))
        ground = origin
    sectors = ground-kt[:, None]*log_scaled
    scaled = g*reduced
    weights = scaled*_boltzmann(ground, kt[:, None])
    fraction = spin.symmetric_fraction if generic else spin.ortho_fraction
    if n == 1:
        # Never normalize with an absolute partition that can vanish
        # for a sample whose first allowed level lies above J=0.
        fractions = np.zeros_like(weights)
        fractions[:, symmetric] = 1.
        partition = weights[:, symmetric]
        free = sectors[:, symmetric]
    elif fraction is None:
        partition = weights.sum(axis=1)
        fractions = weights/partition[:, None]
        free = -kt*(log_scaled[:, 0]+np.log1p(weights[:, 1]/weights[:, 0]))
    else:
        x = np.empty(2)
        x[symmetric], x[1-symmetric] = fraction, 1.-fraction
        fractions = np.broadcast_to(x, weights.shape)
        # Ideal mixing at fixed composition, including the absolute energy
        # of each sector's ground level. No logarithm of a vanishing weight.
        log_mix = log_scaled @ x-xlogy(x, x).sum()
        free = x @ ground-kt*log_mix
        partition = _boltzmann(x @ ground, kt)*np.exp(log_mix)

    def scalar(x):
        return x.reshape(t.shape)

    def vector(x):
        return x.reshape(t.shape+(len(b),))

    def report(p):
        parity = (-1)**p*parity_sign
        odd_vib = scalar(odd_vibration[:, p])
        return dict(rovibrational_parity=parity, spin_exchange_parity=1 if p == symmetric else -1,
                    spin_weight=int(g[p]), origin=ground[p],
                    fraction=scalar(fractions[:, p]), partition=scalar(weights[:, p]),
                    odd_vibration_fraction=odd_vib,
                    odd_rotation_fraction=odd_vib if parity > 0 else scalar(even_vibration[:, p]),
                    scaled_partition=scalar(scaled[:, p]), free_energy=scalar(sectors[:, p]),
                    mean_j2=vector(moments[:, p]), partition_tail=scalar(tail[:, p]),
                    j2_error=scalar(err[:, p]))

    mean = vector(np.einsum('np,npi->ni', fractions, moments))
    odd = scalar((fractions*odd_vibration).sum(axis=1))
    shift = odd_frequency*(odd-scalar(boltz/(1.+boltz))) if thermal else np.zeros_like(t)
    if generic:
        labels = dict(symmetric=report(symmetric), antisymmetric=report(1-symmetric) if n > 1 else None)
    else:
        labels = dict(ortho=report(symmetric), para=report(1-symmetric))
    return dict(temperature=t, rotational=b.copy(), spin=spin, partition=scalar(partition),
                **labels, mean_j2=mean, energy=mean @ b,
                odd_vibration_fraction=odd, partition_energy=mean @ b+shift,
                free_energy=scalar(free), last_j=scalar(last),
                partition_tail=scalar((fractions*tail).sum(axis=1)),
                j2_error=scalar((fractions*err).sum(axis=1)))
