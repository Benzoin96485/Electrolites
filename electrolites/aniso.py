"""Magnetic anisotropy from spin-orbit energies and angular momentum matrices.

One magnetic center: pseudospin of a chosen multiplet, g and D tensors,
extended Stevens operators, crystal-field parameters, magnetization,
susceptibility, a mean-field zJ and blocking-barrier matrix elements.
Several centers: exchange and dipolar coupling of local multiplets.

Energies and couplings are in cm^-1, fields in T, temperatures in K,
moments in mu_B, Center positions in bohr. CrystalCell uses angstrom,
degrees and fractional coordinates. The magnetic moment is
mu = -(L + g_e S). Pseudospin rows run from M = +S to -S.
See docs/M3_ANISO.md for definitions, checks and limits.
"""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb, factorial, gcd, prod

import numpy as np
from pyscf.data import nist

from electrolites._aniso_crystal import CrystalAxes, CrystalCell
from electrolites.qdpt import ZeroFieldSplitting as _ZeroFieldSplitting
from electrolites.qdpt import _fit_zfs, _sphere, _spin, _thermal_response

GE = nist.G_ELECTRON
KB_CM = nist.BOLTZMANN / nist.HARTREE2J * nist.HARTREE2WAVENUMBER      # per K
MUB_CM = nist.BOHR_MAGNETON / nist.HARTREE2J * nist.HARTREE2WAVENUMBER  # per T
MOLAR = .1 * nist.AVOGADRO * nist.BOHR_MAGNETON     # mu_B/T to cgs cm^3/mol
DIPOLAR = nist.ALPHA**2 / 4 * nist.HARTREE2WAVENUMBER                  # mu_B^2/bohr^3
OPERATORS = ('moment', 'spin', 'orbital', 'total')


# ---- extended Stevens operators -------------------------------------------

def _length(s):
    """Validate a spin length and return 2S+1."""
    n = round(2*s) + 1
    if n < 1 or abs(2*s + 1 - n) > 1e-12:
        raise ValueError('spin length must be a nonnegative multiple of 1/2')
    return n


@lru_cache(maxsize=None)
def _content(k, q):
    """Content of d^q P_k/dz^q: the factor to a primitive integer polynomial."""
    c = [Fraction((-1)**i * comb(k, i) * comb(2*k - 2*i, k), 2**k)
         * (factorial(k-2*i) // factorial(k-2*i-q))
         for i in range((k-q)//2 + 1)]
    den = 1
    for x in c:
        den = den * x.denominator // gcd(den, x.denominator)
    return Fraction(gcd(*[int(x*den) for x in c]), den)


@lru_cache(maxsize=512)
def _stevens(n, k, q):
    # On the band |M><M-p| the double commutator sum_a [Sa, [Sa, .]] is
    # tridiagonal with eigenvalues k(k+1), which is stable for every rank.
    p, s = abs(q), (n-1) / 2
    m = s - np.arange(n)
    step = np.sqrt((s - m[1:]) * (s + m[1:] + 1))
    side = -step[:n-1-p] * step[p:] if p < n-1 else np.zeros(0)
    casimir = np.diag(2*s*(s+1) - 2*m[:n-p]*m[p:]) + np.diag(side, 1) + np.diag(side, -1)
    v = np.linalg.eigh(casimir)[1][:, k-p]
    # Norm of lead * poly(Sz) S+^p with a monic polynomial of degree k-p.
    norm2 = sum(np.prod(step[i:i+p]**2) for i in range(n-p))
    for j in range(p+1, k+1):
        norm2 *= (j*j-p*p) * (n*n-j*j) / (4*(4*j*j-1))
    lead = Fraction(comb(2*k, k) * factorial(k), 2**k * factorial(k-p)) / _content(k, p)
    t = np.diag(np.sign(v[0]) * v * float(lead) * np.sqrt(norm2), p).astype(complex)
    out = (t + t.conj().T) / 2 if q >= 0 else (t - t.conj().T) / 2j
    out.setflags(write=False)
    return out


def stevens(s, k, q):
    """Hermitian extended Stevens operator O_k^q for spin s, M descending.

    q >= 0 is the cosine and q < 0 the sine component. The classical limit
    is a primitive integer polynomial in z and r^2 times Re or Im (x+iy)^|q|.
    This is the convention of Ryabov (1999), Rudowicz and Chung (2004).
    """
    n = _length(s)
    if (not isinstance(k, (int, np.integer)) or not isinstance(q, (int, np.integer))
            or not 0 <= k < n or abs(q) > k):
        raise ValueError('need integers 0 <= k <= 2S and |q| <= k')
    return _stevens(n, int(k), int(q)).copy()


def ito_ratio(k, q):
    """K_kq with O(ITO) = K O(Stevens) and B(Stevens) = K B(ITO).

    The ITO are those of Chibotaru and Ungur (2012), ((-1)^q Y_kq + Y_k-q)/2
    and the matching sine combination, scaled to O_k^0 (Stevens) for q = 0.
    Within a rank, the components q != 0 have the norm of q = 0 over sqrt(2).
    """
    p = abs(q)
    if k < 0 or p > k:
        raise ValueError('need |q| <= k')
    return float(np.sqrt(factorial(k-p) / factorial(k+p))
                 * float(_content(k, p) / _content(k, 0)))


def expand(matrix, *, normalization='stevens'):
    """Coefficients {(k, q): B} of matrices (..., N, N), all ranks to N-1.

    The spin length is (N-1)/2. Hermitian input gives real coefficients.
    """
    a = np.asarray(matrix)
    if a.ndim < 2 or a.shape[-1] != a.shape[-2] or not np.isfinite(a).all():
        raise ValueError('expected finite square matrices')
    if not np.allclose(a, a.conj().swapaxes(-1, -2), rtol=1e-8, atol=1e-8):
        raise ValueError('expected Hermitian matrices')
    if normalization not in ('stevens', 'ito'):
        raise ValueError("normalization must be 'stevens' or 'ito'")
    n, out = a.shape[-1], {}
    for k in range(n):
        for q in range(-k, k+1):
            o = _stevens(n, k, q)
            b = np.einsum('...ij,ji->...', a, o).real / np.vdot(o, o).real
            if normalization == 'ito':
                b = b / ito_ratio(k, q)
            out[k, q] = b
    return out


def assemble(s, coefficients):
    """Sum of B_kq O_k^q (Stevens normalization) as a matrix for spin s."""
    n = _length(s)
    return sum((b * stevens(s, k, q) for (k, q), b in coefficients.items()),
               np.zeros((n, n), complex))


# ---- states and operators ---------------------------------------------------

def _vector(v, n, name):
    v = np.asarray(v, dtype=complex)
    if v.shape != (3, n, n) or not np.isfinite(v).all():
        raise ValueError(f'{name} must be a finite (3, {n}, {n}) array')
    if not np.allclose(v, v.conj().swapaxes(1, 2), rtol=0, atol=1e-7):
        raise ValueError(f'{name} matrices must be Hermitian')
    return .5 * (v + v.conj().swapaxes(1, 2))


def _rotation(r, improper=False):
    r = np.asarray(r, dtype=float)
    if r.shape != (3, 3) or not np.allclose(r @ r.T, np.eye(3), rtol=0, atol=1e-6):
        raise ValueError('axes must be an orthogonal 3x3 matrix')
    if not improper and np.linalg.det(r) < 0:
        raise ValueError('axes must be right-handed')
    return r


@dataclass
class Response:
    """Static response of one mole. Field derivatives include the mean field."""
    moment_mu_b: np.ndarray
    spin: np.ndarray
    free_energy_cm: float
    susceptibility_cm3_mol: np.ndarray
    field: np.ndarray

    @property
    def isotropic_cm3_mol(self):
        return float(np.trace(self.susceptibility_cm3_mol) / 3)

    @property
    def torque(self):
        """M x B in mu_B T."""
        return np.cross(self.moment_mu_b, self.field)


@dataclass(frozen=True)
class FieldSusceptibility:
    """Longitudinal responses for a fixed direction, three axes or a powder.

    All numerical arrays have the broadcast temperature and field shape.
    ratio_cm3_mol at B=0 is the differential limit for zero remanence and
    NaN when the projected moment is nonzero at zero field.
    """
    temperature: np.ndarray
    field: np.ndarray
    orientation: str | tuple
    moment_mu_b: np.ndarray
    zero_cm3_mol: np.ndarray
    differential_cm3_mol: np.ndarray
    ratio_cm3_mol: np.ndarray

    @property
    def chi_t(self):
        """cm^3 K/mol with last axis ordered as zero field, dM/dB, M/B."""
        x = np.stack((self.zero_cm3_mol, self.differential_cm3_mol, self.ratio_cm3_mol), axis=-1)
        return self.temperature[..., None]*x


def _real_grid(x):
    a = np.asarray(x)
    if not a.size or a.dtype.kind not in 'fiu' or not np.all(np.isfinite(a)):
        raise ValueError('temperatures and fields must be finite real numbers')
    return a.astype(float)


def _orientations(orientation, order):
    if isinstance(orientation, str):
        if orientation == 'powder':
            return *_sphere(order), orientation
        if orientation == 'xyz':
            return np.eye(3), np.full(3, 1/3), orientation
        raise ValueError("give 'powder', 'xyz' or a direction vector")
    n = _real_grid(orientation)
    if n.shape != (3,) or not np.any(n):
        raise ValueError('give a nonzero direction with three components')
    n /= np.max(abs(n))
    n /= np.linalg.norm(n)
    return n[None, :], np.ones(1), tuple(n)


@dataclass
class SpinOrbitModel:
    """Eigenstates with spin and orbital angular momentum (3, n, n) matrices.

    parts lists (sign, energies, moment operator, spin) of the independent
    ensembles in the magnetic response. The default is this manifold only.
    """
    energies_cm: np.ndarray
    spin: np.ndarray
    orbital: np.ndarray
    parts: tuple = ()

    def __post_init__(self):
        e = np.asarray(self.energies_cm)
        if (e.ndim != 1 or not len(e) or np.iscomplexobj(e) or not np.isfinite(e).all()
                or np.any(np.diff(e) < 0)):
            raise ValueError('energies must be finite, real and in ascending order')
        self.energies_cm = e - e[0]
        self.spin = _vector(self.spin, len(e), 'spin')
        self.orbital = _vector(self.orbital, len(e), 'orbital')
        if not self.parts:
            self.parts = ((1, self.energies_cm, self.moment, self.spin),)

    @classmethod
    def from_hamiltonian(cls, h, spin, orbital=None):
        """Diagonalize a Hermitian matrix in cm^-1 and transform the operators."""
        h = np.asarray(h)
        if (h.ndim != 2 or h.shape[0] != h.shape[1] or not np.isfinite(h).all()
                or not np.allclose(h, h.conj().T, rtol=1e-10, atol=1e-10)):
            raise ValueError('expected a finite Hermitian Hamiltonian')
        spin = _vector(spin, len(h), 'spin')
        orbital = np.zeros_like(spin) if orbital is None else _vector(orbital, len(h), 'orbital')
        e, u = np.linalg.eigh(h)
        return cls(e, u.conj().T @ spin @ u, u.conj().T @ orbital @ u)

    @classmethod
    def from_qdpt(cls, interaction, origin=None):
        """All mixed states of a qdpt.Interaction. The origin is in bohr."""
        spin = interaction.transform(interaction.spin)
        orbital = interaction.zeeman(origin) - GE * spin
        return cls(interaction.relative_energies * nist.HARTREE2WAVENUMBER, spin, orbital)

    @classmethod
    def term_from_qdpt(cls, interaction, s, origin=None):
        """Spin-free roots of one spin s with their orbital angular momentum."""
        rows = [i for i, (_, t, m) in enumerate(interaction.labels) if t == s and m == s]
        if not rows:
            raise ValueError(f'no roots with S={s}')
        v = interaction.vectors
        spin = interaction.transform(interaction.spin)
        orbital = v @ (interaction.zeeman(origin) - GE * spin) @ v.conj().T
        e = np.array([interaction.states[interaction.labels[i][0]].energy
                      + interaction.shifts[interaction.labels[i][0]] for i in rows])
        order = np.argsort(e, kind='stable')
        rows = np.array(rows)[order]
        orbital = orbital[np.ix_(range(3), rows, rows)]
        return cls((e[order] - e.min()) * nist.HARTREE2WAVENUMBER,
                   np.zeros_like(orbital), orbital)

    @property
    def moment(self):
        """L + g_e S. The magnetic moment is minus this operator, in mu_B."""
        return self.orbital + GE * self.spin

    def operator(self, name):
        if name not in OPERATORS:
            raise ValueError(f'operator must be one of {OPERATORS}')
        return {'moment': self.moment, 'spin': self.spin, 'orbital': self.orbital,
                'total': self.orbital + self.spin}[name]

    def truncated(self, nstates):
        """The lowest states. The cut must not divide a degenerate level."""
        e = self.energies_cm
        if not isinstance(nstates, (int, np.integer)) or not 1 <= nstates <= len(e):
            raise ValueError('invalid number of states')
        if nstates < len(e) and e[nstates] - e[nstates-1] < 1e-4:
            raise ValueError('the cut divides a degenerate level')
        c = slice(nstates)
        return SpinOrbitModel(e[c], self.spin[:, c, c], self.orbital[:, c, c])

    def rotated(self, r):
        """The symmetry image of this center under the 3x3 matrix r.

        Angular momenta are axial, so an improper r acts as det(r) r.
        """
        r = _rotation(r, improper=True)
        r = r * np.linalg.det(r)
        return SpinOrbitModel(self.energies_cm, np.einsum('ab,bij->aij', r, self.spin),
                              np.einsum('ab,bij->aij', r, self.orbital))

    def levels(self, field):
        """Zeeman levels in cm^-1 relative to the zero-field ground state."""
        field = _field(field)
        h = np.diag(self.energies_cm) + MUB_CM * np.einsum('a,aij->ij', field, self.moment)
        return np.linalg.eigvalsh(h)

    def response(self, temperature, field=(0., 0., 0.), *, zj=0.):
        """Moment, average spin and dM/dB with an intermolecular mean field.

        H = H0 + mu_B B.(L + g_e S) - zJ <S>.S, with self-consistent <S>.
        """
        return _mean_field(self.parts, _temperature(temperature), _field(field), zj)

    def chi_t(self, temperatures, *, zj=0., field=(0., 0., 0.)):
        """Trace of dM/dB at a single bias times T/3 (cm^3 K/mol).

        Use field_susceptibility for finite-field powder or directional scans.
        """
        return np.array([t * self.response(t, field, zj=zj).isotropic_cm3_mol
                         for t in np.atleast_1d(temperatures)])

    def powder(self, temperature, field, *, zj=0., order=17):
        """Lebedev average of n.M(B n) in mu_B and n.(dM/dB).n in cm^3/mol."""
        if not np.isscalar(field) or np.iscomplexobj(field) or not np.isfinite(field):
            raise ValueError('give a scalar field in T')
        return self._longitudinal(temperature, field, zj, *_sphere(order))

    def field_susceptibility(self, temperature, field, *, orientation='powder',
                             order=29, zj=0.):
        """Zero-field, differential and M/B longitudinal susceptibilities.

        Temperatures (K) and signed scalar fields (T) broadcast together.
        orientation is a fixed direction, 'powder' for a Lebedev average,
        or 'xyz' for the average of three separate Cartesian-axis experiments.
        order selects the powder grid. See docs/M3_ANISO_XFIE.md.
        """
        directions, weights, label = _orientations(orientation, order)
        t, b = np.broadcast_arrays(_real_grid(temperature), _real_grid(field))
        if np.any(t <= 0):
            raise ValueError('temperatures must be positive in K')
        m, zero, diff, ratio = (np.empty_like(t) for _ in range(4))
        # A bound on the moment in mu_B sets the scale for numerical zero.
        scale = sum(abs(c) * np.linalg.norm(a) for c, _, a, _ in self.parts)
        at_zero = {}
        for i in np.ndindex(t.shape):
            temp, strength = t[i], b[i]
            if temp not in at_zero:
                r = self.response(temp, zj=zj)
                if label == 'powder':
                    m0, d0 = 0., r.isotropic_cm3_mol
                else:
                    m0 = weights @ (directions @ r.moment_mu_b)
                    d0 = weights @ np.einsum('ia,ab,ib->i', directions,
                                             r.susceptibility_cm3_mol, directions)
                if abs(m0) <= 64*np.finfo(float).eps*scale:
                    m0 = 0.
                at_zero[temp] = m0, d0

            m0, zero[i] = at_zero[temp]
            if strength == 0.:
                m[i], diff[i] = m0, zero[i]
                ratio[i] = diff[i] if m0 == 0. else np.nan
                continue
            m[i], diff[i] = self._longitudinal(temp, strength, zj, directions, weights)
            if (m0 == 0. and abs(strength)*MUB_CM*scale < 1e-5*KB_CM*temp
                    and abs(m[i]) < 1e-5*scale):
                # Avoid dividing a cancellation-prone moment by a tiny field.
                # Integrate the analytic differential along this short segment.
                _, mid = self._longitudinal(temp, .5*strength, zj, directions, weights)
                ratio[i] = (zero[i] + 4*mid + diff[i])/6
                m[i] = strength * ratio[i] / MOLAR
            else:
                ratio[i] = MOLAR*m[i]/strength
        return FieldSusceptibility(t, b, label, m, zero, diff, ratio)

    def _longitudinal(self, temperature, field, zj, directions, weights):
        moment = chi = 0.
        for n, w in zip(directions, weights):
            r = self.response(temperature, field * n, zj=zj)
            moment += w * (n @ r.moment_mu_b)
            chi += w * (n @ r.susceptibility_cm3_mol @ n)
        return float(moment), float(chi)


def _field(field):
    field = np.asarray(field)
    if field.shape != (3,) or np.iscomplexobj(field) or not np.isfinite(field).all():
        raise ValueError('give a finite field vector in T')
    return field.astype(float)


def _temperature(t):
    if not np.isscalar(t) or np.iscomplexobj(t) or not np.isfinite(t) or t <= 0:
        raise ValueError('give a positive temperature in K')
    return float(t)


def _ensemble(parts, kt, b, x):
    """Free energy, (<A>, <S>) and response for H0 + b.A + x.S, summed over parts."""
    free, mean, resp = 0., np.zeros(6), np.zeros((6, 6))
    for sign, e, moment, spin in parts:
        ops = np.concatenate((moment, spin))
        h = np.diag(e) + np.einsum('a,aij->ij', np.r_[b, x], ops)
        _, _, f, m, r = _thermal_response(h, ops, kt)
        free, mean, resp = free + sign*f, mean + sign*m, resp + sign*r
    return free, mean, resp


def _mean_field(parts, temperature, field, zj, tol=1e-11, max_cycle=200):
    """Damped Newton solution of s = <S>(B, s), and its field derivative."""
    if not np.isscalar(zj) or np.iscomplexobj(zj) or not np.isfinite(zj):
        raise ValueError('zJ must be a finite real number in cm^-1')
    kt, b = KB_CM * temperature, MUB_CM * field
    # Rounding of the levels limits the attainable self-consistency.
    tol = max(tol, 1e-14 * max(e[-1] for _, e, *_ in parts) / kt)

    def evaluate(s):
        free, mean, r = _ensemble(parts, kt, b, -zj*s)
        return s - mean[3:], free + .5*zj*(s @ s), mean, r

    s = np.zeros(3)
    res, free, mean, r = evaluate(s)
    for _ in range(max_cycle if zj else 0):
        norm = np.linalg.norm(res)
        if norm < tol:
            break
        jac = np.eye(3) - zj * r[3:, 3:]
        # A negative curvature means that s lies past a ferromagnetic
        # instability. The plain iteration then grows towards a stable root.
        stable = np.linalg.eigvalsh(jac)[0] > 0
        step = -np.linalg.solve(jac, res) if stable else -res
        damp = 1.
        while True:
            new = evaluate(s + damp*step)
            if not stable or np.linalg.norm(new[0]) < (1 - 1e-4*damp) * norm or damp < 1e-8:
                break
            damp *= .5
        s = s + damp*step
        res, free, mean, r = new
    else:
        if zj and np.linalg.norm(res) > tol:
            raise RuntimeError('the intermolecular mean field did not converge')
    raa, ras, rss = r[:3, :3], r[:3, 3:], r[3:, 3:]
    jac = np.eye(3) - zj*rss
    if np.linalg.eigvalsh(jac)[0] <= 0:
        raise RuntimeError('zJ gives a spontaneous ordering at this temperature')
    chi = raa + zj * ras @ np.linalg.solve(jac, ras.T)
    return Response(-mean[:3], mean[3:], float(free), chi * MUB_CM * MOLAR, field)


# ---- pseudospin -------------------------------------------------------------

def _orient(axes):
    """Right-handed columns. The largest component of x and z is positive."""
    axes = axes.copy()
    for i in (0, 2):
        axes[:, i] *= np.sign(axes[np.argmax(abs(axes[:, i]).round(6)), i])
    axes[:, 1] = np.cross(axes[:, 2], axes[:, 0])
    return axes


def main_axes(vector):
    """Main values and axes (columns X, Y, Z) of a (3, N, N) vector operator.

    Eigenvectors of Tr(V_a V_b). Z is the most distinct main value and
    X, Y are the remaining pair, with |g_Y - g_X| <= |g_Z - g_Y|.
    """
    n = vector.shape[1]
    s = (n-1) / 2
    a = np.einsum('aij,bji->ab', vector, vector).real
    val, axes = np.linalg.eigh(a)
    g = np.sqrt(np.maximum(val, 0) * 3 / (s*(s+1)*(2*s+1)))
    if g[1] - g[0] > g[2] - g[1]:
        g, axes = g[::-1], axes[:, ::-1]
    return g, _orient(axes)


@dataclass
class PseudoSpin:
    """A multiplet in the basis |S, M>, M = S...-S, along the columns of axes.

    basis holds these states in the model basis. moment, spin_matrices and
    orbital are along axes X, Y, Z. defined tells which of the 2S relative
    phases follow from the operator and which are arbitrary.
    """
    S: float
    first: int
    operator: str
    axes: np.ndarray
    main_values: np.ndarray
    basis: np.ndarray
    hamiltonian_cm: np.ndarray
    moment: np.ndarray
    spin_matrices: np.ndarray
    orbital: np.ndarray
    vector: np.ndarray
    defined: np.ndarray

    def _linear(self, v):
        s = self.S
        return (3 / (s*(s+1)*(2*s+1))
                * np.einsum('aij,bji->ab', v, _spin(s)).real)

    @property
    def g_matrix(self):
        """Rank-one part: L + g_e S = g . S~, laboratory rows, pseudospin columns."""
        return self.axes @ self._linear(self.moment)

    @property
    def g_sign(self):
        """Sign of Im Tr(A_x [A_y, A_z]), equal to sign(det(g)) for linear A.

        For a nonlinear moment this uses the full operator, including
        higher ranks. Use det(g_matrix) to inspect the linear part alone.
        """
        x, y, z = self.moment
        v = np.trace(x @ (y@z - z@y)).imag
        norms = [np.linalg.norm(a) for a in (x, y, z)]
        if min(norms) < 1e-6 * max(norms) or abs(v) < 1e-9 * np.prod(norms):
            return 0
        return int(np.sign(v))

    @property
    def deviation(self):
        """Relative norm of the defining operator beyond a linear map of S~."""
        fit = np.einsum('ab,bij->aij', self._linear(self.vector), _spin(self.S))
        return float(np.linalg.norm(self.vector - fit) / np.linalg.norm(self.vector))

    def stevens(self, *, normalization='stevens'):
        """B_kq of the zero-field Hamiltonian in cm^-1. (0, 0) is the mean energy."""
        return expand(self.hamiltonian_cm, normalization=normalization)

    def moment_stevens(self, *, normalization='stevens'):
        """{(k, q): 3-vector along X, Y, Z} of L + g_e S. Even k vanish."""
        return expand(self.moment, normalization=normalization)

    def rank_weights(self):
        """Share of each rank k >= 1 in the variance of the energies. Sums to 1."""
        n = len(self.hamiltonian_cm)
        w = np.zeros(n)
        for (k, q), b in self.stevens().items():
            w[k] += b**2 * np.linalg.norm(_stevens(n, k, q))**2
        w[0] = 0
        return w / w.sum() if w.sum() > 0 else w

    def rank_levels(self, ranks):
        """Levels of the selected ranks only, relative to the lowest."""
        b = {kq: v for kq, v in self.stevens().items() if kq[0] in set(ranks)}
        e = np.linalg.eigvalsh(assemble(self.S, b))
        return e - e[0]

    def zfs(self):
        """Rank-two part S.D.S as a qdpt.ZeroFieldSplitting in the lab frame."""
        if self.S < 1:
            raise ValueError('a D tensor needs S >= 1')
        h = self.hamiltonian_cm
        h = h - np.trace(h).real / len(h) * np.eye(len(h))
        d = _fit_zfs(_spin(self.S), h, 1.)
        d.tensor_cm = self.axes @ d.tensor_cm @ self.axes.T
        d.axes = self.axes @ d.axes
        return d


def pseudospin(model, first=0, size=2, *, operator='moment', axes=None, tol=1e-6,
               degenerate_cm=1e-4):
    """Map size = 2S+1 consecutive states to a pseudospin.

    The states diagonalize the Z component of the operator with M = +S for
    the largest eigenvalue. The relative phases make <M|X|M-1> real and
    positive. If this element vanishes, use i<M|Y|M-1>. Both choices agree
    with time reversal T|S,M> = (-1)^(S-M)|S,-M>. In an axial non-Kramers
    doublet both vanish, and the tunnel splitting is made +Delta S~_X.
    axes is None (main axes of this operator in this multiplet) or a proper
    rotation with the X, Y, Z axes in its columns.
    """
    e = model.energies_cm
    if (not all(isinstance(i, (int, np.integer)) for i in (first, size))
            or first < 0 or size < 2 or first+size > len(e)):
        raise ValueError('select at least two consecutive states of the model')
    end = first + size
    if ((first and e[first] - e[first-1] < degenerate_cm)
            or (end < len(e) and e[end] - e[end-1] < degenerate_cm)):
        raise ValueError('the selection divides a degenerate level')
    c = slice(first, end)
    v = model.operator(operator)[:, c, c]
    scale = np.sqrt(np.linalg.norm(v)**2 / (3*size))
    if scale < 1e-10:
        raise ValueError('the operator vanishes in this multiplet')
    if max(abs(np.trace(v, axis1=1, axis2=2))) > 1e-4 * size * scale:
        raise ValueError('the selected states are not closed under time reversal')
    if axes is None:
        g, axes = main_axes(v)
    else:
        axes = _rotation(axes)
        s = (size-1) / 2
        w = np.einsum('ab,aij->bij', axes, v)
        g = np.linalg.norm(w.reshape(3, -1), axis=1) * np.sqrt(3 / (s*(s+1)*(2*s+1)))
    v = np.einsum('ab,aij->bij', axes, v)
    m, u = np.linalg.eigh(v[2])
    m, u = m[::-1], u[:, ::-1]
    if np.min(-np.diff(m)) < tol * scale:
        raise ValueError('the Z component is degenerate, choose other axes or another operator')
    h = u.conj().T * e[c] @ u
    x, y = u.conj().T @ v[0] @ u, u.conj().T @ v[1] @ u
    phase, defined = np.ones(size, complex), np.ones(size-1, bool)
    for i in range(size-1):
        links = [(x[i, i+1], scale), (1j*y[i, i+1], scale)]
        if size == 2:
            links.append((h[0, 1], max(e[end-1] - e[first], degenerate_cm)))
        for link, unit in links:
            if abs(link) > tol * unit:
                break
        else:
            link, defined[i] = 1., False
        phase[i+1] = phase[i] * abs(link) / link
    u = u * phase

    def local(a):
        return u.conj().T @ np.einsum('ab,aij->bij', axes, a[:, c, c]) @ u

    full = np.zeros((len(e), size), complex)
    full[c] = u
    return PseudoSpin((size-1)/2, int(first), operator, axes, g, full, u.conj().T * e[c] @ u,
                      local(model.moment), local(model.spin), local(model.orbital),
                      u.conj().T @ v @ u, defined)


def crystal_axes(tensor, cell, center, *, distance_angstrom=1., atol=1e-8, rtol=1e-7) -> CrystalAxes:
    """Main axes of a PseudoSpin moment or a ZeroFieldSplitting in a cell.

    cell is a CrystalCell or (a,b,c,alpha,beta,gamma) in angstrom and degrees.
    center is fractional. Pass a pseudospin for magnetic axes, its zfs() for
    anisotropy axes. See CrystalCell.axes for ordering and degeneracy handling.
    """
    if not isinstance(cell, CrystalCell):
        cell = CrystalCell(cell)
    if isinstance(tensor, PseudoSpin):
        # The defining operator or the supplied pseudospin frame can differ
        # from the magnetic principal frame. Recover the full lab moment.
        lab = np.einsum('ab,bij->aij', tensor.axes, tensor.moment)
        values, axes = main_axes(lab)
    elif isinstance(tensor, _ZeroFieldSplitting):
        axes = tensor.axes
        values = np.diag(axes.T @ tensor.tensor_cm @ axes)
    else:
        raise TypeError('expected a PseudoSpin or a ZeroFieldSplitting')
    return cell.axes(values, axes, center, distance_angstrom=distance_angstrom,
                     atol=atol, rtol=rtol)


def crystal_field(model, j, *, kind='J', first=0, axes=None):
    """Pseudospin of a J or L multiplet, defined by J = L + S or by L.

    Read B_kq (cm^-1) with .stevens(). They multiply operator equivalents
    in the pseudospin, so the reduced matrix elements (Stevens factors) are
    included. For kind='L' use a spin-free model from term_from_qdpt.
    """
    if kind not in ('J', 'L'):
        raise ValueError("kind must be 'J' or 'L'")
    if kind == 'L' and abs(j - round(j)) > 1e-12:
        raise ValueError('L must be an integer')
    return pseudospin(model, first, _length(j), axes=axes,
                      operator='total' if kind == 'J' else 'orbital')


# ---- blocking barrier ---------------------------------------------------------

@dataclass
class Barrier:
    """Moments and matrix elements of the magnetic moment along one axis frame.

    Row i is state labels[i] = (multiplet, position in descending mu_Z).
    components are <i|mu_a|j> and mean is (|mu_X| + |mu_Y| + |mu_Z|)/3.
    """
    labels: tuple
    energies_cm: np.ndarray
    gaps_cm: np.ndarray
    moments_mu_b: np.ndarray
    components: np.ndarray
    axes: np.ndarray

    @property
    def mean(self):
        return abs(self.components).mean(axis=0)

    def reversal(self):
        """Mean element between the outer +/- pair of each multiplet, 0 for singlets."""
        out = []
        for m in range(len(self.energies_cm)):
            rows = [i for i, x in enumerate(self.labels) if x[0] == m]
            out.append(self.mean[rows[0], rows[-1]] if len(rows) > 1 else 0.)
        return np.array(out)


def blocking_barrier(model, sizes, *, axes=None):
    """Zeeman eigenstates of consecutive multiplets and all moments between them.

    axes defaults to the main magnetic axes of the first multiplet. The
    path is qualitative. For an even electron count compare gaps_cm.
    """
    sizes = list(sizes)
    if (not sizes or any(not isinstance(n, (int, np.integer)) or n < 1 for n in sizes)
            or sum(sizes) > len(model.energies_cm)):
        raise ValueError('sizes must list consecutive multiplets of the model')
    if axes is None:
        if sizes[0] < 2:
            raise ValueError('give axes when the first multiplet is a singlet')
        axes = pseudospin(model, 0, sizes[0]).axes
    axes = _rotation(axes)
    n = sum(sizes)
    mu = -np.einsum('ab,aij->bij', axes, model.moment[:, :n, :n])
    u, labels, e, gaps, start = np.zeros((n, n), complex), [], [], [], 0
    for k, size in enumerate(sizes):
        c = slice(start, start+size)
        u[c, c] = np.linalg.eigh(mu[2][c, c])[1][:, ::-1]
        labels += [(k, i) for i in range(size)]
        level = model.energies_cm[c]
        e.append(level.mean())
        gaps.append(level[-1] - level[0])
        start += size
    mu = u.conj().T @ mu @ u
    return Barrier(tuple(labels), np.array(e), np.array(gaps),
                   np.diagonal(mu[2]).real.copy(), mu, axes)


# ---- several centers ------------------------------------------------------------

@dataclass
class Center:
    """A magnetic center: local model, states in the exchange basis, position (bohr).

    exchange replaces the spin operators in the exchange Hamiltonian by a
    (3, nstates, nstates) array, for example pseudospin operators.
    """
    model: SpinOrbitModel
    nstates: int
    position: np.ndarray | None = None
    exchange: np.ndarray | None = None

    def rotated(self, matrix, *, origin=(0., 0., 0.)):
        """Image under an active orthogonal operation about origin (bohr).

        Position is a polar vector. Spin, orbital and custom exchange
        operators transform as axial vectors. The SOC state basis is kept.
        """
        if np.iscomplexobj(matrix):
            raise ValueError('symmetry matrices must be real')
        r = _rotation(matrix, improper=True)
        origin = _position(origin)
        pos = None if self.position is None else origin + r @ (_position(self.position)-origin)
        q = self.exchange
        if q is not None:
            q = np.einsum('ab,bij->aij', np.linalg.det(r)*r, _vector(q, self.nstates, 'exchange'))
        return Center(self.model.rotated(r), self.nstates, pos, q)


def _position(value):
    v = np.asarray(value)
    if v.shape != (3,) or v.dtype.kind not in 'fiu' or not np.isfinite(v).all():
        raise ValueError('positions must be finite real 3-vectors in bohr')
    return v.astype(float)


def symmetry_centers(representatives, operations, *, origin=(0., 0., 0.), convention='active'):
    """Expand inequivalent centers, in type order then operation order.

    Give one sequence of orthogonal matrices per representative, including
    identity if the original center is wanted. Active matrices apply to
    column coordinates. With convention='poly_aniso', supply the rows
    of each SYMM record as printed (row-vector convention in ORCA 7.0.0).
    See docs/M3_POLY_ANISO_SYMMETRY.md for COOR and pair selection.
    """
    reps, ops = tuple(representatives), tuple(operations)
    if not reps or len(reps) != len(ops):
        raise ValueError('give one operation list per inequivalent center')
    if convention not in ('active', 'poly_aniso'):
        raise ValueError("convention must be 'active' or 'poly_aniso'")
    centers = []
    for center, matrices in zip(reps, ops):
        group = tuple(matrices)
        if not group:
            raise ValueError('each representative needs at least one operation')
        if np.shape(group) == (3, 3):
            group = (group,)
        for matrix in group:
            r = matrix if convention == 'active' else np.asarray(matrix).T
            centers.append(center.rotated(r, origin=origin))
    return tuple(centers)


def exchange_tensor(isotropic=0., *, diagonal=None, dm=None, ising=None):
    """3x3 J of H = -S1.J.S2, in cm^-1.

    diagonal gives (Jx, Jy, Jz). dm is the vector d of +d.(S1 x S2).
    ising = (J, n1, n2) adds -J (n1.S1)(n2.S2) with unit vectors n.
    """
    j = isotropic * np.eye(3)
    if diagonal is not None:
        j = j + np.diag(np.asarray(diagonal, float))
    if dm is not None:
        x, y, z = np.asarray(dm, float)
        j = j - np.array([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    if ising is not None:
        value, a, b = ising
        a, b = (np.asarray(v, float) / np.linalg.norm(v) for v in (a, b))
        j = j + value * np.outer(a, b)
    if j.shape != (3, 3) or not np.isfinite(j).all():
        raise ValueError('invalid exchange parameters')
    return j


def _tensor(j):
    j = np.asarray(j, float)
    if j.shape == ():
        j = j * np.eye(3)
    elif j.shape == (3,):
        j = np.diag(j)
    if j.shape != (3, 3) or not np.isfinite(j).all():
        raise ValueError('J must be a finite number, 3-vector or 3x3 matrix')
    return j


def _embed(matrix, sites, dims):
    """A matrix on ordered sites times the identity on all other sites."""
    rest = [i for i in range(len(dims)) if i not in sites]
    order = list(sites) + rest
    full = np.kron(matrix, np.eye(prod(dims[i] for i in rest)))
    n = len(dims)
    back = np.argsort(order)
    full = full.reshape([dims[i] for i in order]*2)
    return full.transpose(*back, *(back + n)).reshape(prod(dims), prod(dims))


def _dipolar_tensor(left, right):
    """Lab tensor of +A_i.T D A_j in cm^-1, A = L + g_e S."""
    if left.position is None or right.position is None:
        raise ValueError('dipolar coupling needs the center positions in bohr')
    r = _position(left.position) - _position(right.position)
    d = np.linalg.norm(r)
    if not np.isfinite(d) or d < 1e-6:
        raise ValueError('positions must be distinct finite 3-vectors')
    return DIPOLAR / d**3 * (np.eye(3) - 3*np.outer(r, r)/d**2)


def _check_pair(i, j, n, seen, name):
    if (not all(isinstance(k, (int, np.integer)) and not isinstance(k, bool)
                and 0 <= k < n for k in (i, j))
            or i == j or frozenset((i, j)) in seen):
        raise ValueError(f'{name} needs unique pairs of different center indices')
    seen.add(frozenset((i, j)))


def _dipolar_pairs(dipolar, exchange_pairs, n):
    """Materialize the requested pairs once, also for repeated fit calls."""
    if dipolar is None:
        return ()
    if isinstance(dipolar, (bool, np.bool_)):
        return tuple((i, j) for j in range(n) for i in range(j)) if dipolar else ()
    if isinstance(dipolar, str):
        if dipolar != 'exchange':
            raise ValueError("dipolar must be a bool, 'exchange' or a list of pairs")
        dipolar = exchange_pairs
    try:
        pairs = tuple((i, j) for i, j in dipolar)
    except (ValueError, TypeError) as exc:
        raise ValueError('dipolar needs a list of center pairs') from exc
    seen = set()
    for i, j in pairs:
        _check_pair(i, j, n, seen, 'dipolar')
    return pairs


def _product_hamiltonian(centers, exchange, dipolar, max_states):
    """Return the unshifted Hamiltonian and local operators in product order."""
    centers = list(centers)
    if len(centers) < 2:
        raise ValueError('need at least two centers')
    local = [c.model.truncated(c.nstates) for c in centers]
    dims = [c.nstates for c in centers]
    if prod(dims) > max_states:
        raise ValueError(f'{prod(dims)} product states exceed max_states={max_states}')
    ops = [m.spin if c.exchange is None else _vector(c.exchange, c.nstates, 'exchange')
           for c, m in zip(centers, local)]
    h = sum(_embed(np.diag(m.energies_cm).astype(complex), [i], dims)
            for i, m in enumerate(local))

    def pair(i, j, a, tensor, b):
        # sum_xy T_xy a_x (site i) b_y (site j)
        two = np.einsum('xy,xik,yjl->ijkl', tensor, a, b)
        return _embed(two.reshape(dims[i]*dims[j], -1), [i, j], dims)

    seen, edges = set(), []
    for i, j, value in exchange:
        _check_pair(i, j, len(centers), seen, 'exchange')
        edges.append((i, j))
        h -= pair(i, j, ops[i], _tensor(value), ops[j])
    for i, j in _dipolar_pairs(dipolar, edges, len(centers)):
        t = _dipolar_tensor(centers[i], centers[j])
        h += pair(i, j, local[i].moment, t, local[j].moment)
    return centers, local, ops, h


def couple(centers, exchange=(), *, dipolar=False, excited=True, max_states=4096):
    """Exchange-coupled states of several centers as a SpinOrbitModel.

    exchange lists (i, j, J) for H = -S_i.J.S_j with the local spin
    operators (Lines model), J a number, 3-vector or 3x3 tensor in cm^-1.
    dipolar=True couples L + g_e S of all pairs as point dipoles. Select
    'exchange' for listed exchange edges (including J=0) or give explicit
    pairs of zero-based indices. Only selected sites need positions in bohr.
    excited adds, as independent centers, the response of the
    local states above the exchange basis.
    """
    centers, local, _, h = _product_hamiltonian(centers, exchange, dipolar, max_states)
    dims = [c.nstates for c in centers]
    e, u = np.linalg.eigh(h)

    def total(name):
        return np.array([u.conj().T @ sum(_embed(getattr(m, name)[x], [i], dims)
                                          for i, m in enumerate(local)) @ u
                         for x in range(3)])

    out = SpinOrbitModel(e, total('spin'), total('orbital'))
    if excited:
        for c, m in zip(centers, local):
            if c.nstates < len(c.model.energies_cm):
                out.parts += ((1, c.model.energies_cm, c.model.moment, c.model.spin),
                              (-1, m.energies_cm, m.moment, m.spin))
    return out


@dataclass
class LinesFit:
    """Least-squares exchange parameters. rms has the unit of the data."""
    couplings_cm: np.ndarray
    zj_cm: float
    calculated: np.ndarray
    rms: float
    stderr: np.ndarray
    model: SpinOrbitModel


def fit_lines(centers, pairs, temperatures, chi_t, guess, *, zj=None, dipolar=False,
              excited=True, weights=None):
    """Fit J of H = -sum_g J_g sum_(ij in g) S_i.S_j to zero-field chi*T data.

    pairs lists (i, j, group). guess has one J per group, or is a list of
    such starting points. The best local minimum is returned. A number zj
    is the start of an additional mean-field parameter, None keeps zJ = 0.
    stderr are linearized standard errors in the order of the parameters.
    """
    from scipy.optimize import least_squares
    centers, pairs = tuple(centers), tuple(pairs)
    dipolar = _dipolar_pairs(dipolar, ((i, j) for i, j, _ in pairs), len(centers))
    t, y = np.asarray(temperatures, float), np.asarray(chi_t, float)
    ng = max(g for *_, g in pairs) + 1
    if sorted({g for *_, g in pairs}) != list(range(ng)):
        raise ValueError('number the exchange groups from zero without gaps')
    starts = np.atleast_2d(np.asarray(guess, float))
    npar = ng + (zj is not None)
    w = np.ones_like(y) if weights is None else np.asarray(weights, float)
    if (t.ndim != 1 or t.shape != y.shape or w.shape != y.shape or np.any(w < 0)
            or not np.isfinite(np.r_[t, y, w]).all() or len(t) < npar
            or starts.shape[1] != ng):
        raise ValueError('need matching finite data and one guess per exchange group')

    def build(x):
        return couple(centers, [(i, j, x[g]) for i, j, g in pairs],
                      dipolar=dipolar, excited=excited)

    def calculate(x):
        return build(x).chi_t(t, zj=x[ng] if zj is not None else 0.)

    fits = [least_squares(lambda x: np.sqrt(w) * (calculate(x) - y),
                          x0 if zj is None else np.r_[x0, zj], jac='3-point',
                          x_scale='jac', xtol=1e-12, ftol=1e-14, gtol=1e-12)
            for x0 in starts]
    best = min(fits, key=lambda f: f.cost)
    calc = calculate(best.x)
    dof = max(len(t) - npar, 1)
    cov = np.linalg.pinv(best.jac.T @ best.jac) * 2 * best.cost / dof
    return LinesFit(best.x[:ng], float(best.x[ng]) if zj is not None else 0., calc,
                    float(np.sqrt(np.mean((calc - y)**2))), np.sqrt(np.diag(cov)), build(best.x))
