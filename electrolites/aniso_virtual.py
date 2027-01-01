"""Exchange and local magnetic operators including virtual local excitations.

Dense second-order Schrieffer-Wolff reduction. See M3_POLY_ANISO_VIRTUAL.md.
"""
from dataclasses import dataclass
from math import prod

import numpy as np

from . import aniso, aniso_exchange
from .aniso_zeem import _check_real


@dataclass(frozen=True)
class EffectiveCluster:
    """Operators in retained product order, last site varying fastest.

    Energies are relative to the sum of isolated site ground energies.
    Local spin and orbital arrays have shape (sites, 3, retained, retained).
    """
    dims: tuple
    retained: tuple
    field_t: np.ndarray
    projected_cm: np.ndarray
    hamiltonian_cm: np.ndarray
    spin: np.ndarray
    orbital: np.ndarray
    gap_cm: float
    perturbation_bound_cm: float
    first_mixing: float
    second_mixing: float

    @property
    def moment_mu_b(self):
        """Physical site moments in mu_B. Zeeman coupling has opposite sign."""
        return -(aniso.GE*self.spin+self.orbital)

    @property
    def guaranteed_gap_cm(self):
        """Lower bound on the gap to the omitted product states at this field."""
        return self.gap_cm - 2*self.perturbation_bound_cm

    @property
    def levels_cm(self):
        return np.linalg.eigvalsh(self.hamiltonian_cm)

    def pair_tensor(self, i, j, *, bases=(None, None), correction_only=False):
        """Extract the bilinear part -S_i.K.S_j after tracing spectators.

        bases supplies local pseudospin columns in each retained site basis.
        Omit it to use the original local order as descending pseudospin.
        correction_only selects just the change due to virtual processes.
        """
        dims = self.retained
        n = len(dims)
        aniso._check_pair(i, j, n, set(), 'pair tensor')
        if min(dims[i], dims[j]) < 2 or not isinstance(bases, (tuple, list)) or len(bases) != 2:
            raise ValueError('each pseudospin needs at least two states and a basis')
        h = self.hamiltonian_cm
        if correction_only:
            h = h-self.projected_cm
        order = [i, j]+[k for k in range(n) if k not in (i, j)]
        h = h.reshape(dims+dims).transpose(*order, *(k+n for k in order))
        ni, nj = dims[i], dims[j]
        size = ni*nj
        rest = prod(dims)//size
        pair = h.reshape(size, rest, size, rest).trace(axis1=1, axis2=3)/rest

        def dual(count, basis):
            s = (count-1)/2
            op = 3*aniso._spin(s)/(count*s*(s+1))
            if basis is None:
                return op
            u = np.asarray(basis)
            if (u.shape != (count, count) or u.dtype.kind not in 'fcui'
                    or not np.allclose(u.conj().T @ u, np.eye(count), atol=1.e-9, rtol=0.)):
                raise ValueError('expected a unitary basis in the retained states')
            return u @ op @ u.conj().T

        matrix = -np.einsum('ipjq,aji,bqp->ab', pair.reshape(ni, nj, ni, nj),
                            dual(ni, bases[0]), dual(nj, bases[1]), optimize=True)
        return aniso_exchange.decompose(matrix.real)

    def model(self):
        """Coupled eigenstates for probes about field_t.

        Further fields are increments. For spectra at a different static
        field, reduce again at that field to include its quadratic terms.
        """
        return aniso.SpinOrbitModel.from_hamiltonian(
            self.hamiltonian_cm, self.spin.sum(axis=0), self.orbital.sum(axis=0))


def _vector_norm(vector):
    """Norm of the column map psi -> (A_x psi, A_y psi, A_z psi)."""
    return np.linalg.norm(vector.reshape(-1, vector.shape[-1]), 2)


def _adjoint(a):
    return a.conj().swapaxes(-2, -1)


def _local_action(matrix, waves, site, dims):
    """Apply three site operators to columns of product-state amplitudes."""
    tensor = waves.reshape(*dims, -1)
    leading = np.moveaxis(tensor, site, 0)
    result = matrix @ leading.reshape(dims[site], -1)
    return np.moveaxis(result.reshape(3, *leading.shape), 1, site+1).reshape(3, *waves.shape)


def _observables(local, dims, retained, p, q, t, t2):
    first = np.zeros((prod(dims), len(p)), complex)
    second = np.zeros_like(first)
    first[q], second[q] = t, t2
    second[p] = -.5*t.conj().T @ t

    def transformed(site, op):
        r = retained[site]
        pp = np.array([aniso._embed(a[:r, :r], [site], retained) for a in op])
        if not len(q):
            return pp
        change = _local_action(op, first, site, dims)
        cross = change[:, p] + _local_action(op, second, site, dims)[:, p]
        return pp+cross+_adjoint(cross)+first.conj().T @ change

    def vector(name):
        return np.array([transformed(i, getattr(m, name)) for i, m in enumerate(local)])
    return vector('spin'), vector('orbital')


def _positive_integer(n):
    return isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n > 0


def downfold(centers, retained, exchange=(), *, dipolar=False, field=(0., 0., 0.),
             max_states=1024, degeneracy_cm=1.e-4):
    """Eliminate virtual products through second order in interactions and B.

    Each Center.nstates is the *expanded* local basis. Give the number
    of its lowest states retained per site. Cuts through degenerate levels,
    intruders and lack of a guaranteed gap raise ValueError. The result
    includes no independent thermal correction from eliminated states.

    The exchange sign, dipolar pair selection and units match aniso.couple.
    The static field (T) contributes to both the perturbation and the
    transformed local operators. Use the same lab axes for every site.
    """
    centers = tuple(centers)
    dims = tuple(c.nstates for c in centers)
    try:
        retained = tuple(retained)
    except TypeError as exc:
        raise ValueError('expected one retained count per site') from exc
    _check_real(degeneracy_cm)
    if degeneracy_cm < 0:
        raise ValueError('degeneracy_cm must be nonnegative')
    if (not _positive_integer(max_states) or len(retained) != len(dims)
            or not all(_positive_integer(i) for i in (*dims, *retained))
            or any(i > n for i, n in zip(retained, dims))):
        raise ValueError('expected one positive count per site within the expanded basis')
    dims = tuple(map(int, dims))
    retained = tuple(map(int, retained))
    if prod(dims) > max_states:
        raise ValueError(f'{prod(dims)} product states exceed max_states={max_states}')
    b = aniso._field(aniso._real_grid(field))
    exchange = tuple(exchange)
    if any(np.iscomplexobj(j) for _, _, j in exchange):
        raise ValueError('expected real exchange tensors')
    pairs = aniso._dipolar_pairs(dipolar, [(i, j) for i, j, _ in exchange], len(dims))
    _, local, ops, h = aniso._product_hamiltonian(centers, exchange, pairs, max_states)
    # P need not be contiguous in the expanded product order.
    indices = np.arange(prod(dims))
    p = indices.reshape(dims)[tuple(slice(r) for r in retained)].ravel()
    q = np.delete(indices, p)
    e = sum(m.energies_cm[idx] for m, idx in zip(local, np.unravel_index(indices, dims)))
    ep, eq = e[p], e[q]
    gap = float(eq.min()-ep.max()) if len(q) else np.inf
    if gap <= degeneracy_cm:
        raise ValueError(f'degenerate boundary or intruding product states, gap {gap:.8g} cm^-1')

    bound = 0.
    for i, j, coupling in exchange:
        bound += (_vector_norm(ops[i])*np.linalg.norm(aniso._tensor(coupling), 2)
                  *_vector_norm(ops[j]))
    for i, j in pairs:
        bound += (_vector_norm(local[i].moment)*np.linalg.norm(
            aniso._dipolar_tensor(centers[i], centers[j]), 2)*_vector_norm(local[j].moment))
    if np.any(b):
        for i, m in enumerate(local):
            zeeman = aniso.MUB_CM*np.einsum('a,aij->ij', b, m.moment)
            h += aniso._embed(zeeman, [i], dims)
            bound += np.linalg.norm(zeeman, 2)
    if gap-2*bound <= degeneracy_cm:
        raise ValueError(f'no guaranteed separation, gap {gap:.8g} cm^-1, '
                         f'twice the perturbation bound {2*bound:.8g} cm^-1')

    hp = h[np.ix_(p, p)]
    if len(q):
        v = h[np.ix_(q, p)]
        denominator = ep[None, :]-eq[:, None]
        t = v/denominator
        h2 = v.conj().T @ t
        h[np.diag_indices(len(e))] -= e
        t2 = (h[np.ix_(q, q)] @ t - t @ h[np.ix_(p, p)])/denominator
        n1, n2 = np.linalg.norm(t, 2), np.linalg.norm(t2, 2)
    else:
        h2 = np.zeros_like(hp)
        t = t2 = np.empty((0, len(p)), complex)
        n1 = n2 = 0.
    spin, orbital = _observables(local, dims, retained, p, q, t, t2)
    return EffectiveCluster(dims, retained, b, hp, hp+.5*(h2+_adjoint(h2)), spin, orbital,
                            gap, float(bound), float(n1), float(n2))
