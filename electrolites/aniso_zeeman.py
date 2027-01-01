"""Partial Zeeman diagonalization and the response of excluded states.

At fixed field, treat the retained block exactly. Evaluate the first variation
of the thermal moment with respect to the remaining Zeeman matrix elements.
See docs/M3_ANISO_ZEEMAN.md for the derivation and ORCA 7 comparison.
"""
from dataclasses import dataclass

import numpy as np

from electrolites import aniso, aniso_data
from electrolites.aniso import KB_CM, MUB_CM

# Same boundary as SpinOrbitModel.truncated.
_GAP_CM = 1.e-4


@dataclass(frozen=True)
class Selection:
    """Selected count before and after completing zero-field multiplets."""
    criterion: str
    requested: int
    states: int
    cutoff_cm: float
    gap_cm: float

    @property
    def expanded(self):
        return self.states > self.requested


@dataclass(frozen=True)
class ZeemanResponse:
    """Magnetic moments and diagnostics at the broadcast T, B points.

    moment_mu_b includes thermal response of the omitted states. projected_mu_b
    drops them entirely. virtual_mu_b uses only the low-to-high correction and
    is NaN if any retained level approaches or passes the first excluded one.
    omitted_population is the orientation-averaged reference high-state weight.
    min_gap_cm is the smallest signed block separation over orientations.
    """
    selection: Selection
    temperature: np.ndarray
    field: np.ndarray
    orientation: str | tuple
    moment_mu_b: np.ndarray
    projected_mu_b: np.ndarray
    virtual_mu_b: np.ndarray
    omitted_population: np.ndarray
    min_gap_cm: np.ndarray


def _integer(n):
    return isinstance(n, (int, np.integer)) and not isinstance(n, bool)


def select(model, temperature, field, *, ncut=None, encu=None, erat=None):
    """Choose a common subspace for the entire scan, including boundary ties.

    NCUT selects a state count. ENCU=(NK,MG) uses NK*kB*Tmax+MG*muB*max|B|.
    ERAT selects a fraction of the energy span, as observed in ORCA 7.0.0.
    Priority is NCUT > ENCU > ERAT. Omitting all three gives full diagonalization.
    """
    if len(model.parts) != 1:
        raise ValueError('a Zeeman cutoff requires a single ensemble without local corrections')
    t, b = aniso_data._grid(temperature, field)
    e = model.energies_cm.astype(float, copy=False)
    if ncut is not None:
        if not _integer(ncut) or ncut < 1:
            raise ValueError('ncut must be a positive integer')
        requested = min(int(ncut), len(e))
        criterion, threshold = 'ncut', e[requested-1]
    elif encu is not None:
        pair = np.asarray(encu, dtype=object)
        if pair.shape != (2,) or not all(_integer(k) and k >= 0 for k in pair):
            raise ValueError('encu must contain two nonnegative integers')
        nk, mg = pair
        threshold = nk*KB_CM*t.max() + mg*MUB_CM*np.max(abs(b))
        criterion = 'encu'
    elif erat is not None:
        r = np.asarray(erat)
        if r.ndim or r.dtype.kind not in 'iuf' or not 0 <= r <= 1:
            raise ValueError('erat must be a real number in [0, 1]')
        criterion, threshold = 'erat', float(r)*e[-1]
    else:
        criterion, threshold = 'full', e[-1]
    if criterion != 'ncut':
        requested = int(np.searchsorted(e, threshold, side='right'))
    n = requested
    while n < len(e) and e[n]-e[n-1] < _GAP_CM:
        n += 1
    gap = e[n]-e[n-1] if n < len(e) else np.inf
    return Selection(criterion, requested, n, float(threshold), float(gap))


def _divided(gap, kt):
    """(1-exp(-gap/kT))/gap for nonnegative gaps, with its continuous limit."""
    return np.divide(-np.expm1(-gap/kt), gap, out=np.full(gap.shape, 1./kt), where=gap != 0)


def _high(energies, op, kt):
    """High block thermal sums, unnormalized relative to its ground energy."""
    p = np.exp((energies[0]-energies)/kt)
    mean = np.einsum('i,aii->a', p, op).real
    w = np.maximum(p[:, None], p) * _divided(abs(energies[:, None]-energies), kt)
    matrix = np.einsum('ij,aij,bij->ab', w, op, op.conj()).real
    return p, mean, matrix


def _block(e, a, n, t, b, directions, weights, high):
    """One field, common orientations and all temperatures in this column."""
    f = MUB_CM*b
    omitted = e[n:]
    # Bound workspace in the number of retained rows times all columns.
    chunk = max(1, 2**18 // (n*len(e)))
    out = np.zeros((4, len(t)))
    separation = np.inf
    for start in range(0, len(weights), chunk):
        u, w = directions[start:start+chunk], weights[start:start+chunk]
        low = np.einsum('da,aij->dij', u, a[:, :n, :n])
        e0, v = np.linalg.eigh(np.diag(e[:n]) + f*low)
        diag = np.einsum('dij,dij->dj', v.conj(), low @ v).real
        off = np.einsum('da,aij->dij', u, a[:, :n, n:])
        modulus = abs(v.conj().swapaxes(1, 2) @ off)**2
        gap = omitted - e0[:, :, None]
        separation = min(separation, float(omitted[0]-e0[:, -1].max()))
        base = np.minimum(e0[:, 0], omitted[0])
        for j, temp in enumerate(t):
            kt = KB_CM*temp
            ph, high_mean, high_response = high[temp]
            # Normalize the projected result separately. For the linear
            # response the reference includes unperturbed omitted levels.
            low_weight = np.exp((e0[:, :1]-e0)/kt)
            projected = -(low_weight*diag).sum(axis=1)/low_weight.sum(axis=1)
            low_weight *= np.exp((base-e0[:, 0])/kt)[:, None]
            high_scale = np.exp((base-omitted[0])/kt)
            z = low_weight.sum(axis=1) + high_scale*ph.sum()
            pl = low_weight/z[:, None]
            factor = high_scale/z
            pop = factor*ph.sum()
            ml = -np.einsum('di,di->d', pl, diag)
            ah = factor*(u @ high_mean)
            moment = ml-ah
            # Duhamel derivative of -<A> for the omitted Zeeman operator.
            divided = np.maximum(pl[:, :, None], (factor[:, None]*ph)[:, None, :])
            divided *= _divided(abs(gap), kt)
            cross = 2*np.einsum('dij,dij->d', modulus, divided)
            hh = factor*np.einsum('da,ab,db->d', u, high_response, u)
            thermal = moment + f*(cross + hh + moment*ah/kt)
            out[0, j] += w @ thermal
            out[1, j] += w @ projected
            out[3, j] += w @ pop
            if separation >= _GAP_CM:
                virtual = 2*np.einsum('di,dij->d', pl, modulus/gap)
                out[2, j] += w @ (ml + f*virtual)
    if separation < _GAP_CM:
        out[2] = np.nan
    return out, separation


def magnetization(model, temperature, field, *, ncut=None, encu=None, erat=None,
                  orientation='powder', order=29):
    """Signed longitudinal magnetization in mu_B at positive T (K) and B (T).

    Applies to one ensemble, at zJ=0. The thermal correction treats all
    omitted matrix elements to first order in the moment. Increase the
    cutoff to assess convergence, especially near crossings or for populated
    excluded states. The default is the full Zeeman calculation.
    """
    t, b = aniso_data._grid(temperature, field)
    directions, weights, label = aniso._orientations(orientation, order)
    choice = select(model, t, b, ncut=ncut, encu=encu, erat=erat)
    e, n = model.energies_cm.astype(float, copy=False), choice.states
    if n == len(e):
        m = aniso_data.magnetization(model, t, b, orientation=label, order=order)
        return ZeemanResponse(choice, t, b, label, m, m.copy(), m.copy(),
                              np.zeros_like(t), np.full_like(t, np.inf))

    a = model.moment
    high = {temp: _high(e[n:], a[:, n:, n:], KB_CM*temp) for temp in np.unique(t)}
    values = np.empty((4, t.size))
    minimum = np.empty(t.size)
    for bias in np.unique(b):
        idx = np.flatnonzero(b == bias)
        temp, inverse = np.unique(t.ravel()[idx], return_inverse=True)
        result, gap = _block(e, a, n, temp, bias, directions, weights, high)
        if bias == 0 and label == 'powder':
            result[:3] = 0.
        values[:, idx] = result[:, inverse]
        minimum[idx] = gap
    return ZeemanResponse(choice, t, b, label, *(v.reshape(t.shape) for v in values),
                          minimum.reshape(t.shape))
