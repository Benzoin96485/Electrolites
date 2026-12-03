"""Nonadiabatic statistical theory: spin-crossing probabilities and the
microcanonical and canonical rate constants of a spin-forbidden reaction.

The theory is the one NAST implements (Dergachev et al., Top. Curr. Chem.
380, 15 (2022); NAST manual v2 §2) and SPINKS reproduces (JCTC 2026,
doi:10.1021/acs.jctc.6c01615, eqs 4-11):

    k(E) = sigma N_X(E) / (h rho_R(E)),
    N_X(E) = int_0^E rho_X(E - e) P(e) de,
    k(T) = sigma / (h Q_R) int N_X(E) exp(-E/kT) dE,  Q_R = int rho_R exp(-E/kT) dE,

with P the double-passage Landau-Zener or the weak-coupling (Airy)
probability along the reaction coordinate, rho the rigid-rotor / harmonic-
oscillator rovibrational density of states of the reactant (R) and of the
crossing point (X).

Everything runs on NAST's discretisation so that a run can be compared with
NAST bin by bin: energies are bins i = 1..nbins of width ``estep`` cm-1
above the reactant's zero-point level, the crossing threshold is bin
binX = ceil(E_X), densities are states per cm-1 per bin, and the physical
constants are NAST's (``source/constants.f90``).

One deliberate difference, the default ``vib='count'``: NAST's vibrational
density of states (``source/vidos.f90``, ``vib_dos``) adds each mode's own
harmonic ladder k*nu_j and never combines quanta of different modes, so it
is not the harmonic density of states of a polyatomic.  For
fac-[Mn(bpy)(CO)3Br] (78 modes) it gives Q_vib(300 K) = 31 where the
harmonic value is 1.34e7, and rho_vib(9746 cm-1) = 1 per cm-1 where the
direct count gives 1.2e20.  ``vib='count'`` is the Beyer-Swinehart direct
count, whose Laplace transform is prod_j 1/(1 - exp(-nu_j/kT)) to the grid's
resolution; ``vib='nast'`` reproduces NAST (and SPINKS, which matches NAST to
1e-6) for cross-checks.  ``parity='nast'`` additionally reproduces NAST's
remaining conventions (see :class:`Options`).
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import airy

# NAST's constants (source/constants.f90): a parity run must use the same.
AUTOCM = 219474.63137172544          # cm-1 per hartree
AMUTOAU = 1822.8884853323708         # electron masses per dalton
PLANCK_HSEC = 1.519829845e-16        # Planck's constant, hartree s
KB_HARTK = 3.16681053e-6             # Boltzmann's constant, hartree / K
PI = 3.1415926535897932
#: h in cm-1 s: k = N / (h rho) with rho in states per cm-1
PLANCK_CM1_S = PLANCK_HSEC * AUTOCM

# NAST writes the exponents -2.0/3.0 and -1.0/3.0 as default-real (single
# precision) literals; parity='nast' evaluates them the same way.
_TWO_THIRDS_F32 = float(np.float32(2.0) / np.float32(3.0))
_ONE_THIRD_F32 = float(np.float32(1.0) / np.float32(3.0))


# ---------------------------------------------------------------------------
# densities of states
# ---------------------------------------------------------------------------

def vib_dos(freqs_cm1, nbins, estep=1.0, method='count', subdiv=100):
    """Vibrational density of states, states per cm-1, on NAST's bins.

    Returns an array of length ``nbins + 1``; element ``i`` (1..nbins) holds
    the levels with energy in ((i-1) estep, i estep] above the zero-point
    level, and the zero-point level itself is put in bin 1 as NAST does.
    Element 0 is unused.

    ``method='count'``: every harmonic level -- all combinations of quanta --
    counted by the Beyer-Swinehart recursion on a grid of ``estep/subdiv``
    cm-1, then binned.  ``method='nast'``: NAST's ``vib_dos``, each mode's
    own ladder only (module docstring).
    """
    freqs = np.asarray(freqs_cm1, dtype=float).ravel()
    if np.any(~np.isfinite(freqs)) or np.any(freqs <= 0):
        raise ValueError('vibrational frequencies must be finite and positive')
    nbins = int(nbins)
    dos = np.zeros(nbins + 1)
    if method == 'nast':
        # source/vidos.f90, vib_dos: the expression order is NAST's, so that
        # ceiling() sees the same rounding
        for nu in freqs / AUTOCM:
            k = 0
            while nu * float(k) * (1.0 / estep) * AUTOCM <= nbins:
                k += 1
                q = math.ceil(nu * float(k) * (1.0 / estep) * AUTOCM)
                if q == 0 or q > nbins:
                    continue
                dos[q] += 1.0
        dos[1] += 1.0
        return dos / estep
    if method != 'count':
        raise ValueError(f'unknown vibrational DOS method {method!r}')
    subdiv = int(subdiv)
    nfine = nbins * subdiv
    grain = estep / subdiv
    count = np.zeros(nfine + 1)
    count[0] = 1.0
    for nu in freqs:
        s = int(round(nu / grain))
        if s < 1:
            raise ValueError(f'frequency {nu} cm-1 is below the grain '
                             f'{grain} cm-1; lower estep or raise subdiv')
        # count[e] += count[e - s] for increasing e, a block of s at a time:
        # every source element is in the previous, already updated, block
        for lo in range(s, nfine + 1, s):
            hi = min(lo + s, nfine + 1)
            count[lo:hi] += count[lo - s:hi - s]
    dos[1:] = count[1:].reshape(nbins, subdiv).sum(axis=1)
    dos[1] += count[0]
    return dos / estep


def rot_dos(inertia_amu_bohr2, nbins, estep=1.0, last=None):
    """Classical asymmetric-top density of states, states per cm-1:
    rho_rot(E) = 4 sqrt(2 E I_A I_B I_C) / hbar^3 (NAST manual eq 2.4),
    evaluated at E = i estep for bins i = 1..``last`` (default nbins).
    The rotational symmetry number is not here: it is in the reaction-path
    degeneracy."""
    inert = np.asarray(inertia_amu_bohr2, dtype=float).ravel() * AMUTOAU
    if inert.size != 3 or np.any(inert <= 0):
        raise ValueError('three positive principal moments of inertia needed '
                         '(linear rotors are not implemented)')
    last = nbins if last is None else int(last)
    rho = np.zeros(int(nbins) + 1)
    i = np.arange(1, last + 1, dtype=float)
    # source/rodos.f90, asym_top, in its evaluation order
    rho[1:last + 1] = 4.0 * np.sqrt(2.0 * i * estep / AUTOCM * inert[0]
                                    * inert[1] * inert[2]) / AUTOCM
    return rho


def rovib_dos(rot, vib, estep=1.0):
    """NAST's rotational-vibrational convolution (``source/rovidos.f90``):
    rho(i) = sum_{j=1..i} rot(j) vib(i-j+1) estep."""
    nbins = len(rot) - 1
    out = np.zeros(nbins + 1)
    out[1:] = np.convolve(rot[1:], vib[1:])[:nbins] * estep
    return out


# ---------------------------------------------------------------------------
# probabilities
# ---------------------------------------------------------------------------

@dataclass
class Crossing:
    """The crossing-point quantities NAST takes (NAST manual §2.3), in its
    units.

    ``barrier_eh`` is E_X - E_R, hartree: electronic, or already
    ZPE-corrected (SPINKS' convention, NAST ``zpe = 0``).  ``zpe_r_cm1`` and
    ``zpe_x_cm1`` add NAST's ``zpe = 1`` correction on top (default none).
    ``kind``: 'sloped' (g_1.g_2 > 0) or 'peaked', for the Zhu-Nakamura
    probability (None: not computed).  ``floor_cm1``: the product's lowest
    level (E + ZPE) above the reactant's, on the reactant's grid; when
    positive (an uphill crossing) the product has no states below it, so
    every probability is zero there (``Options.floor``) -- without this the
    tunnelling models (WC, ZN) put most of an uphill rate into transitions
    to nowhere (NAST: ``rev = .true.``, its manual §3.1).
    """
    barrier_eh: float
    soc_cm1: float
    grad: float               # |Delta g|, hartree/bohr
    gradmean: float           # mean gradient, hartree/bohr
    redmass_amu: float        # reaction-coordinate reduced mass
    zpe_r_cm1: float = 0.0
    zpe_x_cm1: float = 0.0
    kind: str = None
    floor_cm1: float = 0.0

    @property
    def threshold_cm1(self):
        return self.barrier_eh * AUTOCM + self.zpe_x_cm1 - self.zpe_r_cm1

    @property
    def threshold_bin(self):
        """binX = ceil(E_X / estep) for estep = 1 (``source/readinput.f90``)."""
        return math.ceil(self.threshold_cm1)


def _diabatic(cr, nbins, estep):
    """NAST's ``diab_param``: a = |dg| g / (16 mu H^3), b(i) = e(i) |dg| /
    (2 H g), atomic units, e(i) the energy of bin i above the threshold."""
    soc = abs(cr.soc_cm1) / AUTOCM
    mu = cr.redmass_amu * AMUTOAU
    aa = cr.grad * cr.gradmean / (16.0 * mu * soc ** 3.0)
    i = np.arange(1, nbins + 1, dtype=float)
    zr, zx = cr.zpe_r_cm1 / AUTOCM, cr.zpe_x_cm1 / AUTOCM
    bb = ((i * estep / AUTOCM - cr.barrier_eh + zr - zx) * cr.grad) \
        / (2.0 * soc * cr.gradmean)
    return aa, bb


def lz_probability(cr, nbins, estep=1.0):
    """Double-passage Landau-Zener probability per bin (index 0 unused):
    P = 1 - exp(-2 gamma) = 2 p - p^2, p = 1 - exp(-gamma),
    gamma = 2 pi H^2 / (hbar |dg| v), v = sqrt(2 e / mu); zero at and below
    the threshold."""
    p = np.zeros(nbins + 1)
    if cr.soc_cm1 == 0.0:       # e.g. |S1 - S2| > 1: no first-order coupling
        return p
    aa, bb = _diabatic(cr, nbins, estep)
    pos = bb > 0.0
    p[1:][pos] = 1.0 - np.exp(-PI / (2.0 * np.sqrt(bb[pos] * aa)))
    return p


def wc_probability(cr, nbins, estep=1.0, truncate='zero_from_first',
                   nast_exponents=False):
    """Weak-coupling probability per bin (index 0 unused):
    P = 4 pi^2 H^2 (2 mu / (g |dg|))^(2/3) Ai^2(-e (2 mu |dg|^2 / g^4)^(1/3)),
    written as NAST's pi^2 a^(-2/3) Ai^2(-b a^(-1/3)); finite below the
    threshold (tunnelling).

    The formula exceeds 1 where it is no longer valid; ``truncate`` decides
    what then happens: ``'zero_from_first'`` zeroes every bin from the first
    one with P >= 1 (SPINKS step 11), ``'nast'`` keeps that first bin and
    zeroes the ones after (NAST's ``WC``), ``None`` leaves P as computed.
    """
    if cr.soc_cm1 == 0.0:
        return np.zeros(nbins + 1)
    aa, bb = _diabatic(cr, nbins, estep)
    e23 = _TWO_THIRDS_F32 if nast_exponents else 2.0 / 3.0
    e13 = _ONE_THIRD_F32 if nast_exponents else 1.0 / 3.0
    ai = airy(-bb * aa ** (-e13))[0]
    p = np.zeros(nbins + 1)
    p[1:] = PI ** 2.0 * aa ** (-e23) * np.abs(ai) ** 2.0
    p[~np.isfinite(p)] = 0.0
    if truncate is not None:
        over = np.nonzero(p[1:] >= 1.0 if truncate == 'zero_from_first'
                          else p[1:] > 1.0)[0]
        if over.size:
            first = over[0] + 1
            if truncate == 'zero_from_first':
                p[first:] = 0.0
            elif truncate == 'nast':
                p[first + 1:] = 0.0
            else:
                raise ValueError(f'unknown truncation {truncate!r}')
    return p


# ---------------------------------------------------------------------------
# rates
# ---------------------------------------------------------------------------

def number_of_states(p, dos_x, threshold_bin, estep=1.0, above_only=False):
    """N_X(i) = sum_j P(j) rho_X(i-j+1) estep (NAST ``nast_en_rate``), with
    rho_X the crossing point's rovibrational density on its own zero-based
    bins.  ``above_only`` restricts j to bins above the threshold bin, as
    NAST does for Landau-Zener; for the weak coupling every j < i counts
    (the over-the-barrier and the tunnelling parts together)."""
    nbins = len(p) - 1
    pj = p.copy()
    if above_only:
        pj[:threshold_bin + 1] = 0.0
    out = np.zeros(nbins + 1)
    out[1:] = np.convolve(pj[1:], dos_x[1:])[:nbins] * estep
    if above_only:
        out[:threshold_bin + 1] = 0.0
    return out


def microcanonical_rate(nos, dos_r, sigma=1.0):
    """k(E_i) = sigma N_X(i) / (h rho_R(i)), s-1; zero where rho_R is."""
    k = np.zeros_like(nos)
    ok = dos_r != 0.0
    k[ok] = sigma * nos[ok] / (dos_r[ok] * PLANCK_CM1_S)
    return k


def canonical_rate(nos, dos_r, temperatures, estep=1.0, sigma=1.0):
    """k(T) = sigma / (h Q_R) sum_i N_X(i) exp(-E_i/kT) estep, with
    Q_R = sum_i rho_R(i) exp(-E_i/kT) estep (NAST ``nast_can_rate``)."""
    temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
    nbins = len(nos) - 1
    i = np.arange(1, nbins + 1, dtype=float)
    out = np.empty_like(temps)
    for t, temp in enumerate(temps):
        kbt = KB_HARTK * temp
        w = np.exp(-i * estep / (AUTOCM * kbt)) * estep
        q_r = np.dot(dos_r[1:], w)
        out[t] = sigma * np.dot(nos[1:], w) / (PLANCK_CM1_S * q_r)
    return out


@dataclass
class Options:
    """How the rates are evaluated.

    ``vib``: ``'count'`` (Beyer-Swinehart, default) or ``'nast'``;
    ``subdiv``: grain of the direct count, estep / subdiv, to which each
    frequency is rounded (for a 78-mode complex, Q_vib at 300 K from the
    binned count, levels at bin centres, is within 3e-5 of the harmonic
    product with 100, 4e-3 with 10);
    ``wc_truncate``: see :func:`wc_probability`;
    ``solution``: no rotational density of states (NAST ``solution``);
    ``zn``: also the Zhu-Nakamura probability of the crossing's linear
    model (:func:`zhu_nakamura.zn_probability`; needs ``Crossing.kind``),
    counted like the weak coupling's, tunnelling included;
    ``floor``: zero every probability below ``Crossing.floor_cm1`` (not in
    ``parity='nast'``);
    ``parity``: ``'nast'`` reproduces NAST's remaining conventions -- its
    single-precision exponents in the weak-coupling formula, its
    first-bin-kept truncation, the crossing point's rotational density
    stopping one bin short of the grid, and k(T) *without* the reaction-
    path degeneracy (NAST multiplies only k(E) by it).  ``parity=None``
    applies sigma to both."""
    vib: str = 'count'
    subdiv: int = 100
    wc_truncate: str = 'zero_from_first'
    solution: bool = False
    parity: str = None
    zn: bool = True
    floor: bool = True


@dataclass
class Result:
    energies_cm1: np.ndarray          # bin energies i*estep, i = 1..nbins
    threshold_bin: int
    dos_r: np.ndarray                 # rovibrational, states per cm-1
    dos_x: np.ndarray                 # crossing point, own zero
    p_lz: np.ndarray
    p_wc: np.ndarray
    nos_lz: np.ndarray
    nos_wc: np.ndarray
    k_lz: np.ndarray                  # k(E), s-1
    k_wc: np.ndarray
    temperatures: np.ndarray = None
    kt_lz: np.ndarray = None          # k(T), s-1
    kt_wc: np.ndarray = None
    wc_a: float = None                # sqrt(a): WC needs a >> 1
    p_zn: np.ndarray = None           # Zhu-Nakamura (Options.zn, Crossing.kind)
    nos_zn: np.ndarray = None
    k_zn: np.ndarray = None
    kt_zn: np.ndarray = None
    extra: dict = field(default_factory=dict)


class Densities:
    """The reactant and crossing-point rovibrational densities, which do
    not depend on the coupling: built once, reused for every SOC channel."""

    def __init__(self, freq_r, freq_x, inertia_r, inertia_x, nbins,
                 threshold_bin, estep=1.0, options=None):
        opt = options or Options()
        self.nbins, self.estep, self.options = int(nbins), estep, opt
        self.threshold_bin = int(threshold_bin)
        vib_r = vib_dos(freq_r, nbins, estep, opt.vib, opt.subdiv)
        vib_x = vib_dos(freq_x, nbins, estep, opt.vib, opt.subdiv)
        if opt.solution:
            self.dos_r, self.dos_x = vib_r, vib_x
        else:
            rot_r = rot_dos(inertia_r, nbins, estep)
            last = nbins - 1 if opt.parity == 'nast' else nbins
            rot_x = rot_dos(inertia_x, nbins, estep, last=last)
            self.dos_r = rovib_dos(rot_r, vib_r, estep)
            self.dos_x = rovib_dos(rot_x, vib_x, estep)
        self.vib_r, self.vib_x = vib_r, vib_x

    def rates(self, crossing, temperatures=(), sigma=1.0):
        opt, nb, es = self.options, self.nbins, self.estep
        binx = self.threshold_bin
        nast = opt.parity == 'nast'
        p_lz = lz_probability(crossing, nb, es)
        p_wc = wc_probability(crossing, nb, es,
                              truncate='nast' if nast else opt.wc_truncate,
                              nast_exponents=nast)
        cut = _floor_bin(crossing, es) if opt.floor and not nast else 0
        p_lz[:cut] = 0.0
        p_wc[:cut] = 0.0
        nos_lz = number_of_states(p_lz, self.dos_x, binx, es, above_only=True)
        nos_wc = number_of_states(p_wc, self.dos_x, binx, es)
        res = Result(
            energies_cm1=np.arange(nb + 1) * es, threshold_bin=binx,
            dos_r=self.dos_r, dos_x=self.dos_x, p_lz=p_lz, p_wc=p_wc,
            nos_lz=nos_lz, nos_wc=nos_wc,
            k_lz=microcanonical_rate(nos_lz, self.dos_r, sigma),
            k_wc=microcanonical_rate(nos_wc, self.dos_r, sigma))
        res.wc_a = (math.sqrt(_diabatic(crossing, 1, es)[0])
                    if crossing.soc_cm1 != 0.0 else math.inf)
        if opt.zn and crossing.kind is not None and not nast:
            from electrolites.isc import zhu_nakamura
            p_zn, model = zhu_nakamura.zn_probability(crossing, crossing.kind, nb, es)
            p_zn[:cut] = 0.0
            res.p_zn = p_zn
            res.nos_zn = number_of_states(p_zn, self.dos_x, binx, es)
            res.k_zn = microcanonical_rate(res.nos_zn, self.dos_r, sigma)
            if model is not None:
                res.extra['zn'] = model.summary()
        if len(np.atleast_1d(temperatures)):
            sig_t = 1.0 if nast else sigma
            res.temperatures = np.atleast_1d(np.asarray(temperatures, float))
            res.kt_lz = canonical_rate(nos_lz, self.dos_r, res.temperatures,
                                       es, sig_t)
            res.kt_wc = canonical_rate(nos_wc, self.dos_r, res.temperatures,
                                       es, sig_t)
            if res.nos_zn is not None:
                res.kt_zn = canonical_rate(res.nos_zn, self.dos_r, res.temperatures,
                                           es, sig_t)
        return res


def _floor_bin(cr, estep):
    """The first bin at or above the product's lowest level (0: none)."""
    f = float(getattr(cr, 'floor_cm1', 0.0) or 0.0)
    return max(0, math.ceil(f / estep - 1e-9)) if f > 0.0 else 0


def rates(freq_r, freq_x, inertia_r, inertia_x, crossing, nbins,
          temperatures=(), estep=1.0, sigma=1.0, options=None):
    """Densities, probabilities and rates for one coupling; see
    :class:`Densities` to reuse the densities across couplings."""
    dens = Densities(freq_r, freq_x, inertia_r, inertia_x, nbins,
                     math.ceil(crossing.threshold_cm1 / estep), estep, options)
    return dens.rates(crossing, temperatures, sigma)


# ---------------------------------------------------------------------------
# grid size and checks
# ---------------------------------------------------------------------------

def thermal_moments(freqs_cm1, temperature, rot_dof=3):
    """Mean and variance (cm-1, cm-2) of the harmonic-oscillator / classical
    rotor internal energy above the zero-point level at ``temperature``."""
    kt = KB_HARTK * AUTOCM * float(temperature)
    nu = np.asarray(freqs_cm1, dtype=float)
    x = nu / kt
    ex = np.expm1(x)
    mean = float(np.sum(nu / ex)) + 0.5 * rot_dof * kt
    var = float(np.sum(nu ** 2 * (ex + 1.0) / ex ** 2)) + 0.5 * rot_dof * kt ** 2
    return mean, var


def grid_bins(freq_r, freq_x, threshold_cm1, tmax, estep=1.0, nsigma=12.0,
              solution=False):
    """Bins enough for the canonical rates up to ``tmax``: the reactant's
    thermal distribution (Q_R) and the crossing point's above its
    threshold, one extra kT for the cumulative N_X, each to its mean plus
    ``nsigma`` standard deviations."""
    dof = 0 if solution else 3
    m_r, v_r = thermal_moments(freq_r, tmax, dof)
    m_x, v_x = thermal_moments(freq_x, tmax, dof + 2)
    emax = max(m_r + nsigma * math.sqrt(v_r),
               max(threshold_cm1, 0.0) + m_x + nsigma * math.sqrt(v_x))
    return int(math.ceil(emax / estep))


def harmonic_partition(freqs_cm1, inertia_amu_bohr2, temperature,
                       solution=False):
    """Q = prod 1/(1 - exp(-nu/kT)) (zero at the zero-point level) times
    the classical asymmetric-top Q_rot = 2 sqrt(2 pi I_A I_B I_C) (kT)^3/2
    (atomic units, no symmetry number) -- what the binned densities
    integrate to."""
    kt_cm = KB_HARTK * AUTOCM * float(temperature)
    q = float(np.prod(-1.0 / np.expm1(-np.asarray(freqs_cm1, float) / kt_cm)))
    if not solution:
        ia = np.prod(np.asarray(inertia_amu_bohr2, float) * AMUTOAU)
        q *= 2.0 * math.sqrt(2.0 * PI * ia) * (KB_HARTK * temperature) ** 1.5
    return q


def grid_partition(dos, temperature, estep=1.0):
    """sum_i rho(i) exp(-E_i/kT) estep: the Q_R of :func:`canonical_rate`."""
    i = np.arange(1, len(dos), dtype=float)
    w = np.exp(-i * estep / (AUTOCM * KB_HARTK * temperature)) * estep
    return float(np.dot(dos[1:], w))


def arrhenius(temperatures, k):
    """Least-squares ln k = ln A - Ea/RT: (Ea kcal/mol, A s-1), or None."""
    t = np.asarray(temperatures, float)
    k = np.asarray(k, float)
    ok = k > 0
    if ok.sum() < 2:
        return None
    slope, icpt = np.polyfit(1.0 / t[ok], np.log(k[ok]), 1)
    r_kcal = 1.987204259e-3
    return float(-slope * r_kcal), float(math.exp(icpt))


# ---------------------------------------------------------------------------
# spin-orbit coupling representations (SPINKS eqs 1-3; Rooein & Varganov,
# Mol. Phys. 121, e2164654 (2023))
# ---------------------------------------------------------------------------

def soc_representations(h_so, ms_low, ms_high, threshold=1e-10):
    """Condense an M_S-resolved coupling matrix ``h_so[i, j]`` =
    <S_low, ms_low[i]| H_SO |S_high, ms_high[j]> (cm-1, complex) into

    * ``effective``: sqrt(sum_ij |H_ij|^2)                       (eq 1);
    * ``intermediate``: {M: sqrt(sum_j |H_Mj|^2)} for each M >= 0 of the
      low-spin state, +M and -M being equal by symmetry            (eq 2);
    * ``channels``: [(M, M', |H|)] for every |H_ij| > threshold      (eq 3).
    """
    h = np.asarray(h_so)
    ms_low = np.asarray(ms_low, dtype=float)
    ms_high = np.asarray(ms_high, dtype=float)
    if h.shape != (ms_low.size, ms_high.size):
        raise ValueError(f'SOC matrix shape {h.shape} does not match '
                         f'({ms_low.size}, {ms_high.size})')
    mag = np.abs(h)
    inter = {}
    for i, m in enumerate(ms_low):
        if m >= 0:
            inter[float(m)] = float(np.sqrt(np.sum(mag[i] ** 2)))
    chans = [(float(ms_low[i]), float(ms_high[j]), float(mag[i, j]))
             for i in range(ms_low.size) for j in range(ms_high.size)
             if mag[i, j] > threshold]
    return {'effective': float(np.sqrt(np.sum(mag ** 2))),
            'intermediate': inter, 'channels': chans}


# ---------------------------------------------------------------------------
# a magnetic field: Zeeman-split crossings (SI8; NAST's LZM, Rooein &
# Varganov, J. Chem. Phys. 161, 164306 (2024), eqs 9-15, for any S, S')
# ---------------------------------------------------------------------------

MU_B_CM1_T = 0.46686451877418       # Bohr magneton, cm-1 / T (NAST's)
G_ELECTRON = 2.00231930436256


def zeeman_crossings(channels, ms_reactant, field_t, g=G_ELECTRON,
                     reactant='low'):
    """{m_r: [(|H|, shift_cm1)]}: the crossings each reactant component m_r
    meets in a field of ``field_t`` tesla along the quantisation axis.

    ``channels``: [(M_low, M_high, |H| cm-1)] (``soc_representations``);
    ``ms_reactant``: every M_S of the reactant state, coupled or not.  A
    component M moves by g mu_B B M; with the two diabats' slopes taken
    equal and opposite (the paper's eqs 10-12) the crossing of m_r with m_p
    moves by g mu_B B (m_r + m_p)/2, which is g mu_B B (m_p - m_r)/2 above
    the reactant component's own zero.  For a singlet reactant this is
    E_X -/+ g mu_B B/2 for the triplet's -/+1 components, NAST's binX1 and
    binX3."""
    z = g * MU_B_CM1_T * float(field_t)
    out = {float(m): [] for m in ms_reactant}
    for m_lo, m_hi, h in channels:
        m_r, m_p = (m_lo, m_hi) if reactant == 'low' else (m_hi, m_lo)
        out.setdefault(float(m_r), []).append((float(h), 0.5 * z * (m_p - m_r)))
    return out


def zeeman_lz_probability(cr, crossings, nbins, estep=1.0, passage='double'):
    """Landau-Zener probability per bin (index 0 unused) of leaving the
    reactant component through independent crossings [(|H| cm-1, shift
    cm-1)], each at the threshold plus its shift:

        P(E) = 1 - prod_i p_i(E)^n,   p_i = exp(-2 pi H_i^2 / (hbar v_i |dg|)),
        v_i = sqrt(2 (E - E_X - shift_i) / mu),

    n = 1 (``passage='single'``: NAST's LZM, the paper's eq 14) or 2
    (``'double'``, as :func:`lz_probability`).  p_i = 1 at and below its own
    threshold bin, ceil(E_X + shift_i).  Without a field and with one
    reactant component this is :func:`lz_probability` with the effective
    coupling sqrt(sum_i H_i^2)."""
    n = {'single': 1, 'double': 2}[passage]
    mu = cr.redmass_amu * AMUTOAU
    i = np.arange(1, nbins + 1)
    stay = np.ones(nbins)
    for h, shift in crossings:
        if h == 0.0:
            continue
        thr = cr.threshold_cm1 + shift
        on = i > math.ceil(thr / estep)
        de = (i[on] * estep - thr) / AUTOCM
        gam = PI * math.sqrt(2.0 * mu) * (h / AUTOCM) ** 2 / (cr.grad * np.sqrt(de))
        stay[on] *= np.exp(-n * gam)
    p = np.zeros(nbins + 1)
    p[1:] = 1.0 - stay
    return p


def zeeman_weights(ms, field_t, temperature, g=G_ELECTRON):
    """Boltzmann populations of the reactant's Zeeman components."""
    e = g * MU_B_CM1_T * float(field_t) * np.asarray(ms, float) / AUTOCM
    w = np.exp(-(e - e.min()) / (KB_HARTK * temperature))
    return w / w.sum()


def zeeman_rates(dens, cr, by_component, temperatures, field_t, sigma=1.0,
                 g=G_ELECTRON, passage='double'):
    """k(T) in a field: every reactant component through its own crossings
    (:func:`zeeman_lz_probability`), then averaged over the components with
    their Zeeman populations.  ``dens``: :class:`Densities`;
    ``by_component``: :func:`zeeman_crossings`.  Returns
    {'k': k(T), 'components': {m_r: k(T)}, 'k_e': {m_r: k(E)}}."""
    temps = np.atleast_1d(np.asarray(temperatures, float))
    nb, es = dens.nbins, dens.estep
    comps, k_e = {}, {}
    for m_r, crs in by_component.items():
        p = zeeman_lz_probability(cr, crs, nb, es, passage)
        if dens.options.floor and dens.options.parity != 'nast':
            p[:_floor_bin(cr, es)] = 0.0
        live = [h for h, _ in crs if h != 0.0]
        if not live:
            comps[m_r] = np.zeros(temps.size)
            k_e[m_r] = np.zeros(nb + 1)
            continue
        first = min(math.ceil((cr.threshold_cm1 + s) / es) for h, s in crs if h != 0.0)
        nos = number_of_states(p, dens.dos_x, first, es, above_only=True)
        comps[m_r] = canonical_rate(nos, dens.dos_r, temps, es, sigma)
        k_e[m_r] = microcanonical_rate(nos, dens.dos_r, sigma)
    ms = sorted(comps)
    k = np.array([zeeman_weights(ms, field_t, t, g) @ np.array([comps[m][it] for m in ms])
                  for it, t in enumerate(temps)])
    return {'k': k, 'components': comps, 'k_e': k_e}
