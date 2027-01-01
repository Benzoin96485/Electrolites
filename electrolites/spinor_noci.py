"""Nonorthogonal configuration interaction in a common Dirac electron space.

Project stationary determinants to one time-even no-pair space. Add
optional spin rotations in its two-component frame and all time reverses.
The determinant metric and Hamiltonian are built from complementary
minors, including singular overlaps. Small generalized eigensolves and
returned magnetic observables use NumPy on either backend.
"""
from dataclasses import dataclass, field, replace
from numbers import Integral, Real

import numpy as np

from . import spinor_doublet as sd, x2c_spinor as sp
from ._population import array_module, host
from ._sf_dhf import adjoint, decouple, positive
from ._spinor_magnetic import _minors
from .x2c_coulomb import _vector

__all__ = ['solve', 'Result']


def _index(i, size):
    if not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < size:
        raise ValueError(f'expected an index from 0 through {size-1}')
    return int(i)


def _partner(a):
    """Time reversal in the two-component electronic frame."""
    xp = array_module(a)
    u, v = xp.split(a.conj(), 2, axis=-2)
    return xp.concatenate((-v, u), axis=-2)


def _rotations(rotations):
    out = [np.eye(2, dtype=complex)]
    if rotations is not None:
        for item in rotations:
            v = _vector(item, 'rotation')
            theta = np.linalg.norm(v)
            if not np.isfinite(theta):
                raise ValueError('invalid rotation angle')
            h = np.einsum('i,ijk->jk', v, sd._SIGMA)
            out.append(np.cos(.5*theta)*np.eye(2)-.5j*np.sinc(.5*theta/np.pi)*h)
    return np.stack(out)


def _space(state, projector):
    """Kramers-invariant isometry in orthogonalized RKB coordinates."""
    system = state._system
    f = system.h
    if projector == 'mean_field':
        j, k = system.g.jk(sp._paired(state.rkb_density))
        f = f+system.ao.T@(j-k)@system.ao
    elif projector != 'core':
        raise ValueError("projector must be 'mean_field' or 'core'")
    e, p, _ = positive(sp._hermitian(sp._paired(f))[None], system.c)
    u = decouple(p)[0]
    # Check the polar alignment maps both time reversals to each other.
    xp = system.xp
    j = xp.kron(xp.asarray([[0., -1.], [1., 0.]]), xp.eye(system.n))
    if not float(xp.max(abs(sd._partner(u)-u@j))) < 1.e-10:
        raise ArithmeticError('non-invariant positive-energy projector')
    return u, host(e[0])


def _project(system, embedding, states, rotations, min_projection):
    """Closest orthonormal occupied columns in the common space."""
    xp = system.xp
    back = adjoint(embedding)@sd._metric(system)
    generators, projections = [], []
    for x in states:
        if not isinstance(x, sp.Result):
            raise TypeError('all determinants must be x2c_spinor.Result instances')
        other = x._system
        other._check()
        if (other.c != system.c or other.nelec != system.nelec
                or other._built[2:] != system._built[2:]):
            raise ValueError('incompatible basis, molecule, field or speed of light')
        c = other.xp.vstack((x.large, x.small))@x.mo_coeff[:, :system.nelec]
        if other.xp is not xp:
            c = xp.asarray(host(c))
        a, s, vh = xp.linalg.svd(back@c, full_matrices=False)
        projections.append(host(s))
        if not float(s.min()) >= min_projection-1.e-13:
            raise ValueError('occupied space is poorly represented in the common electron space')
        p = (a@vh).reshape(2, -1)
        rotated = (xp.asarray(rotations)@p).reshape(len(rotations), system.m, system.nelec)
        generators.append(rotated)
    return xp.concatenate(generators), np.stack(projections)


def _time_reverse(z):
    """Action of Theta on CI coefficients, with adjacent Kramers partners."""
    out = np.empty_like(z)
    out[::2], out[1::2] = -z[1::2].conj(), z[::2].conj()
    return out


def _threshold(cutoff):
    if (not isinstance(cutoff, Real) or isinstance(cutoff, bool)
            or not 0. < cutoff < 1.):
        raise ValueError('require 0 < cutoff < 1')
    return float(cutoff)


def _solve(s, h, cutoff):
    """Canonical orthogonalization, followed by Kramers pairing of the roots."""
    values, u = np.linalg.eigh(s)
    if values[0] < -1.e-10*values[-1]:
        raise ArithmeticError('indefinite determinant overlap')
    keep = values > cutoff*values[-1]
    rank = int(keep.sum())
    if not rank or rank % 2:
        raise ValueError('metric cutoff splits or removes all Kramers pairs')
    x = u[:, keep]/np.sqrt(values[keep])
    # Remove a common electronic energy before projecting near-null modes.
    shift = float(h[0, 0].real)
    centered = h-shift*s
    e, v = np.linalg.eigh(sp._hermitian(adjoint(x)@centered@x))
    z = x@v
    # A degenerate Hermitian eigensolver may return arbitrary mixtures.
    # Complete each retained vector with its own time reverse and skip
    # eigenvectors whose contribution is already in the paired space.
    pairs = np.zeros_like(z)
    count = 0
    for w in z.T:
        t = pairs[:, :count]
        a = w-t@(adjoint(t)@(s@w))
        norm2 = float(np.vdot(a, s@a).real)
        if norm2 < .01:
            continue
        a = a/np.sqrt(norm2)
        pairs[:, count] = a
        pairs[:, count+1] = _time_reverse(a)
        count += 2
        if count == rank:
            break
    if count != rank:
        raise ArithmeticError('could not pair the retained determinant space')
    eps = np.repeat(e.reshape(-1, 2).mean(axis=1), 2)
    residual = centered@pairs-(s@pairs)*eps
    orth = float(np.max(abs(adjoint(pairs)@s@pairs-np.eye(rank))))
    defect = float(np.max(abs(adjoint(x)@residual)))
    if not (orth < 1.e-7 and defect < 1.e-6):
        raise ArithmeticError('inaccurate Kramers subspace, raise the overlap cutoff')
    return eps+shift, pairs, values, orth, defect, float(np.max(abs(residual)))



def _plans(s, u, vh, phase):
    """Factor the second complementary minors into a few pairs of matrices.

    m(x) gives the occupied-space coefficients of sum_i x_i b_i a_i^dagger.
    The interaction is 1/2 sum_{ij} p_ij Tr[D_i (J-K)[D_j]]. The i=j terms
    are zero. Share a single contraction across the well-paired rows.
    """
    def m(x):
        return (adjoint(vh)*x)@adjoint(u)

    p, q = _minors(s)
    if len(s) > 1:
        good = s >= .1
        if good.any() and p.any():
            r = np.zeros_like(s)
            r[good] = 1./s[good]
            yield m(r), phase*m(p)
        for i in np.flatnonzero(~good):
            if q[i].any():
                yield np.outer(vh[i].conj(), u[:, i].conj()), phase*m(q[i])


def _interaction(system, raw, entries):
    """Batch the real spatial kernels on Hermitian parts of complex densities."""
    xp = system.xp
    i, j, mx, my = zip(*entries, strict=True)
    a, b = adjoint(raw[xp.asarray(i)]), raw[xp.asarray(j)]
    y = b@xp.asarray(np.stack(my))@a
    herm = xp.concatenate([.5*(y+adjoint(y)), -.5j*(y-adjoint(y))])
    direct, exchange = system.g.jk(herm)
    v, w = xp.split(direct-exchange, 2)
    x = b@xp.asarray(np.stack(mx))@a
    return .5*host(xp.einsum('bij,bji->b', x, v+1j*w))


def _limits(system, k, batch):
    n = system.nelec
    # Occupied-space cofactors, host overlap and core blocks, generator
    # coefficients and small linear algebra. Reserve a full JK batch.
    fixed = (system.g.workspace_mb*1.e6
             + 16*(5*(k*n)**2+32*k*k+6*k*n*system.m))
    unit = 16*32*(2*system.m)**2
    size = int((system.max_memory*1.e6-fixed)//unit)
    if size < 1:
        raise MemoryError(f'spinor NOCI needs at least {(fixed+unit)/1.e6:.2f} MB')
    return min(batch, size)


def _matrix(system, embedding, hcore, coeff, batch):
    """Cofactors and Hamiltonian using one representative of each T pair."""
    xp = system.xp
    k, _, n = coeff.shape
    raw = embedding@coeff
    all_occ = coeff.transpose(1, 0, 2).reshape(system.m, k*n)
    overlap = host(adjoint(all_occ)@all_occ).reshape(k, n, k, n)
    core = host(adjoint(all_occ)@hcore@all_occ).reshape(k, n, k, n)
    gamma = np.empty_like(overlap)
    h = np.zeros((k, k), dtype=complex)
    metric = np.zeros_like(h)
    entries = []

    def flush():
        if entries:
            terms = _interaction(system, raw, entries)
            for (i, j, _, _), value in zip(entries, terms, strict=True):
                h[i, j] += value
            entries.clear()

    for i in range(0, k, 2):
        for j in range(i, k):
            w = overlap[i, :, j, :]
            if i == j:
                u, s, vh = np.eye(n), np.ones(n), np.eye(n)
            else:
                u, s, vh = np.linalg.svd(w)
            phase = np.linalg.det(u@vh)
            p, _ = _minors(s)
            a = phase*(adjoint(vh)*p)@adjoint(u)
            if j == i+1:
                # An odd skew overlap has symmetric adjugate. Time-even
                # Hamiltonian and overlap vanish between Kramers partners.
                a = .5*(a+a.T)
            else:
                metric[i, j] = phase*s.prod()
                h[i, j] = np.einsum('ij,ji->', core[i, :, j, :], a)
                for x, y in _plans(s, u, vh, phase):
                    entries.append((i, j, x, y))
                    if len(entries) == batch:
                        flush()
            gamma[j, :, i, :] = a
            gamma[i, :, j, :] = adjoint(a)
            # All first cofactors have even degree, including the cross
            # block with W(Theta A,B) = -W(A,Theta B)*.
            gamma[j ^ 1, :, i+1, :] = a.conj()
            gamma[i+1, :, j ^ 1, :] = a.T
    flush()
    if np.max(abs(np.diag(h).imag)) > 1.e-8:
        raise ArithmeticError('complex determinant energy')
    for m in (metric, h):
        for i in range(0, k, 2):
            m[i, i] = m[i, i].real
            for j in range(i, k):
                m[j, i] = m[i, j].conj()
                m[i+1, j ^ 1] = (-1 if j % 2 else 1)*m[i, j].conj()
                m[j ^ 1, i+1] = m[i+1, j ^ 1].conj()
    return metric, h, raw, xp.asarray(gamma.reshape(k*n, k*n))



@dataclass(frozen=True, repr=False)
class Result:
    """Paired NOCI roots. Matrices and energies use the supplied nuclear geometry."""

    energies: np.ndarray
    coefficients: np.ndarray
    overlap: np.ndarray
    hamiltonian: np.ndarray
    overlap_eigenvalues: np.ndarray
    projection_singular_values: np.ndarray | None
    cutoff: float
    projector: str
    orbital_energies: np.ndarray
    orthogonality_error: float
    projected_residual: float
    full_residual: float
    generators: object = field(repr=False)
    embedding: object = field(repr=False)
    _cofactors: object = field(repr=False)
    _system: object = field(repr=False)

    @property
    def rank(self):
        return len(self.energies)

    @property
    def backend(self):
        return 'cpu' if self._system.xp is np else 'gpu'

    def rediagonalize(self, cutoff):
        """Change the relative metric cutoff without recomputing the integrals."""
        self._system._check()
        cutoff = _threshold(cutoff)
        h = self.hamiltonian-self._system.nuclear*self.overlap
        e, c, _, orth, defect, residual = _solve(self.overlap, h, cutoff)
        return replace(self, energies=e+self._system.nuclear, coefficients=c, cutoff=cutoff,
                       orthogonality_error=orth, projected_residual=defect, full_residual=residual)

    def _weighted(self, roots):
        xp = self._system.xp
        weights = xp.asarray(self.coefficients[:, roots].T)
        k, n, m = self.generators.shape
        data = self.generators.transpose(1, 0, 2)
        return (data[None]*weights[:, None, :, None]).reshape(len(roots), n, k*m)

    def density(self, bra=0, ket=0):
        """Raw four-component one-particle transition density on the working backend."""
        self._system._check()
        a, b = self._weighted([_index(x, self.rank) for x in (bra, ket)])
        return b@self._cofactors@adjoint(a)

    def operator(self, raw):
        """Represent a raw one-electron operator in all retained NOCI states."""
        self._system._check()
        xp = self._system.xp
        x = xp.asarray(raw)
        k, n, m = self.generators.shape
        if x.shape[-2:] != (n, n) or not bool(xp.all(xp.isfinite(x))):
            raise ValueError('give a finite operator in the raw RKB basis')
        u = self.generators.transpose(1, 0, 2).reshape(n, k*m)
        y = (adjoint(u)@x@u).reshape(*x.shape[:-2], k, m, k, m)
        a = xp.einsum('...iajb,jbia->...ij', y, self._cofactors.reshape(k, m, k, m))
        c = self.coefficients
        return adjoint(c)@host(a)@c

    def doublet(self, pair=0, atoms=None, *, origin=None, frame='g',
                magnetization='charge', g_factors=None, min_gap=1.e-8,
                gauge='common', balance='rkb'):
        """Kramers observables in an isolated pair. See zeeman for field options.

        pair is zero-based. Its gap from other retained roots must exceed
        min_gap in Eh. The returned overlap_singular_values is None since
        a general CI pair has no single occupied overlap matrix.
        """
        self._system._check()
        if (not isinstance(min_gap, Real) or isinstance(min_gap, bool)
                or not np.isfinite(min_gap) or min_gap < 0):
            raise ValueError('min_gap must be nonnegative in hartree')
        i = 2*_index(pair, self.rank//2)
        if np.count_nonzero(abs(self.energies-self.energies[i]) <= min_gap) != 2:
            raise ValueError('doublet is not isolated in the retained space')
        a = self._weighted([i, i+1])
        d = (a@self._cofactors)[None]@adjoint(a)[:, None]
        z = None
        if gauge != 'common' or balance != 'rkb':
            z = self.zeeman(origin, gauge=gauge, balance=balance)[:, i:i+2, i:i+2]
        return sd._observables(self._system, d, None, self.energies[i], atoms, origin,
                               magnetization, g_factors, frame, gauge, balance, zeeman=z)

    def zeeman(self, origin=None, *, gauge='common', balance='rkb'):
        """Zeeman matrices on all retained states in units of the Bohr magneton.

        The default fixed basis uses a common gauge origin in bohr.
        London orbitals and restricted magnetic balance ('rmb') include
        the explicit AO derivatives of all integral and overlap terms.
        Use the symmetric metric connection within the retained space.
        """
        self._system._check()
        o = sd._origin(self._system.mol, origin, gauge, balance)
        if gauge == 'common' and balance == 'rkb':
            return self.operator(sd._zeeman(self._system, o))
        from ._noci_magnetic import zeeman
        return zeeman(self, o, balance)

    def magnetic_response(self, temperature, field=(0., 0., 0.), *, origin=None,
                          gauge='common', balance='rkb'):
        """Thermal response of all retained roots for temperature in K and field in T."""
        from .qdpt import _magnetic_response
        z = self.zeeman(origin, gauge=gauge, balance=balance)
        return _magnetic_response(self.energies, z, temperature, field)


def _assemble(system, u, levels, projector, generators, projection, cutoff, batch_size):
    xp = system.xp
    batch = _limits(system, 2*len(generators), batch_size)
    p = xp.stack([generators, _partner(generators)], axis=1)
    p = p.reshape(-1, system.m, system.nelec)
    embedding = system.ao@u
    hcore = adjoint(u)@system.h@u
    s, h, raw, cof = _matrix(system, embedding, hcore, p, batch)
    e, z, values, orth, defect, residual = _solve(s, h, cutoff)
    return Result(e+system.nuclear, z, s, h+system.nuclear*s, values, projection, cutoff,
                  projector, levels, orth, defect, residual, raw, embedding, cof, system)


def solve(reference, states=(), *, rotations=None, projector='mean_field', cutoff=1.e-8,
          min_projection=.9, batch_size=8):
    """Solve an odd-electron NOCI in a common time-even positive-energy space.

    reference and optional additional states are x2c_spinor solutions at
    the same geometry. Each supplies one seed, plus a time-reversed partner.
    rotations adds spin rotations of every seed in the orthogonal positive
    frame. Give axis times angle in radians, for example [(0, np.pi/2, 0)].
    Identity is always included. No constrained SCF is performed.

    'mean_field' decouples the Fock operator built with the time-even part
    of the reference density. 'core' decouples the one-body Hamiltonian.
    Reject projection below min_projection in any occupied direction.
    Discard overlap eigenvalues <= cutoff times the largest. batch_size
    bounds the number of simultaneous transition potentials.
    """
    if not isinstance(reference, sp.Result):
        raise TypeError('reference must be an x2c_spinor.Result')
    sys = reference._system
    sys._check()
    if sys.nelec % 2 == 0:
        raise ValueError('Kramers-paired NOCI requires an odd electron count')
    cutoff = _threshold(cutoff)
    if (not isinstance(min_projection, Real) or isinstance(min_projection, bool)
            or not 0. < min_projection <= 1.):
        raise ValueError('require 0 < min_projection <= 1')
    if not isinstance(batch_size, Integral) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    rotations = _rotations(rotations)
    inputs = (reference, *states)
    _limits(sys, 2*len(inputs)*len(rotations), batch_size)
    u, levels = _space(reference, projector)
    generators, projection = _project(sys, sys.ao@u, inputs, rotations, min_projection)
    return _assemble(sys, u, levels, projector, generators, projection, cutoff, batch_size)
