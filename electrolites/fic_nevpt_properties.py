"""One-electron properties for a single higher-order FIC-NEVPT root.

The normalized truncated-state expectation, frozen-reference energy
derivatives with the Dyall blocks updated, and derivatives at fixed
Dyall gaps are different quantities. See docs/M5_FIC_NEVPT_PROPERTIES.md.
"""
from functools import cached_property
from itertools import combinations_with_replacement, product

import numpy as np

from electrolites import fic_mrci as F
from electrolites._population import host, real_array

__all__ = ['Properties']


def _amplitudes(r):
    """x[1:m] at intermediate normalization. The energy alone needs fewer."""
    space = r._space
    d = space.diag
    xp = space.data.xp
    if not bool(xp.all(xp.isfinite(d) & (d != 0.))):
        raise ArithmeticError('the retained Dyall gaps must be finite and nonzero')
    x = xp.zeros((r.order, space.size))
    x[1] = -space.coupling() / d
    for i in range(2, r.order):
        rhs = space.sigma(x[i-1]) - (r._projected_ref + d) * x[i-1]
        if r.renormalize:
            for j in range(2, i):
                rhs -= r.energies[j] * x[i-j]
        x[i] = -rhs / d
    if not bool(xp.isfinite(x).all()):
        raise ArithmeticError('nonfinite higher-order FIC-NEVPT amplitude')
    return x


def _density_coefficients(r):
    """Compute the centered density numerator, then divide series if needed.

    The two extra free indices in the symbolic contractions are the bra
    and ket perturbation orders. Their anti-diagonals give the coefficients
    of the polynomial. Only the block-diagonal part is needed at order m.
    """
    space, m = r._space, r.order
    data, free = space.data, space.C._free
    xp = data.xp
    n = len(r._dm0)
    out = xp.zeros((m + 1, n, n))
    if not space.size:
        return host(out)

    x = _amplitudes(r)
    gram = x @ x.T
    coeff = {p: xp.zeros((m,) + space.shapes[p]) for p in space.patterns}
    coeff['0'] = xp.zeros(m)
    coeff['0'][0] = 1.
    for i in range(1, m):
        for p, raw in space.expand(x[i]).items():
            coeff[p][i] = raw
    del x
    bra, ket = ('bra', 'order'), ('ket', 'order')
    b = {p: ([bra] + (list(free(p, 'b')) if p != '0' else []), c) for p, c in coeff.items()}
    k = {p: ([ket] + (list(free(p, 'k')) if p != '0' else []), c) for p, c in coeff.items()}
    indices = []
    for degree in range(m + 1):
        i = xp.arange(max(0, degree-m+1), min(m, degree+1))
        indices.append((i, degree-i))

    for s, t in combinations_with_replacement('cav', 2):
        ns, nt = data.dims[s], data.dims[t]
        if not ns or not nt:
            continue
        blk = xp.zeros((m, m, ns, nt))
        axes = [bra, ket, ('x', s), ('y', t)]
        for p, q in product(coeff, repeat=2):
            if p == q == '0':
                continue
            terms = F._density_terms(p, q, s, t)
            if terms:
                F.M.contract_terms(terms, axes, data, [b[p], k[q]], blk)
        rows = slice(data.off[s], data.off[s] + ns)
        cols = slice(data.off[t], data.off[t] + nt)
        for degree in range(1, m+1 if s == t else m):
            block = blk[indices[degree]].sum(axis=0)
            if s == t:
                out[degree, rows, cols] = .5 * (block + block.T)
            else:
                out[degree, rows, cols] = block
                out[degree, cols, rows] = block.T
        del blk

    # Q(t) = <0+x|E|0+x> - (1+x.T x) gamma_0.  The coefficient
    # x[m] is absent above. It connects to |0> only between spaces.
    norms = xp.stack([gram[ix].sum() for ix in indices])
    out -= norms[:, None, None] * xp.asarray(r._dm0)
    if r.renormalize:
        # Divide Q by 1+x.T x as a power series. This includes the
        # implicit derivative of the reference-connected energy shift.
        for degree in range(3, m+1):
            for i in range(2, degree):
                out[degree] -= norms[i] * out[degree-i]
    if not bool(xp.isfinite(out).all()):
        raise ArithmeticError('nonfinite higher-order FIC-NEVPT density')
    return host(out)


class Properties:
    """Properties of a solved FIC-NEVPT3, NEVPT4(SD) or NEVPTX(SD) root.

    Access with result.properties(). Kinds 'dyall' (default) and 'fixed'
    differentiate the energy with the Dyall blocks updated or the Dyall
    gaps held fixed. 'expectation' uses result.make_rdm1(). These are all
    spin-summed, at fixed orbitals, reference CI and contracted space.
    """

    def __init__(self, result):
        if result.order < 3:
            raise ValueError('these properties require FIC-NEVPT order >= 3')
        self._result = result

    def relaxed(self, reference='casci', *, mc=None, gap_tol=1e-7,
                metric_tol=1e-10, max_memory=2000):
        """Analytic reference response for small systems.

        'casci' holds the orbital subspaces fixed. 'rhf' follows canonical
        RHF subspaces. 'casscf' follows a stationary, single-state CASSCF.
        'sa-casscf' follows shared CASSCF orbitals at fixed weights,
        returning the response of the selected state at each order.
        For external_fock='shared-diagonal' choose 'sa-casscf' or
        'sa-casci' (all CI roots respond at fixed orbital subspaces).
        Both require mc, as do 'rhf' and 'casscf'. A partial freeze in
        CASSCF-based PT follows the corresponding canonical core split.
        All include changes to the contracted basis and Dyall blocks.
        Memory is in MB.
        See docs/M5_FIC_NEVPT_RELAX.md for limits and gap/rank checks.
        """
        from electrolites.fic_nevpt_relax import RelaxedProperties
        return RelaxedProperties(self._result, gap_tol, metric_tol, max_memory, reference, mc)

    @cached_property
    def _coefficients(self):
        return _density_coefficients(self._result)

    @cached_property
    def _expectation(self):
        return self._result.make_rdm1()

    def make_rdm1(self, ao_repr=False, *, kind='dyall', by_order=False):
        """Density in result MO order or AO basis, including frozen orbitals.

        by_order=True puts the energy order first. Entry 0 is the
        reference, entry 1 is zero and the others are increments.
        """
        if kind not in ('dyall', 'fixed', 'expectation'):
            raise ValueError("kind must be 'dyall', 'fixed' or 'expectation'")
        r = self._result
        c = r.mo_coeff
        if kind == 'expectation':
            if by_order:
                raise ValueError('the normalized expectation has no energy-order decomposition')
            dm = self._expectation.copy()
        else:
            # D' acts on the three intraspace blocks at power t^0.
            # The remaining Hamiltonian derivative carries one power of t.
            n, f = c.shape[1], r.nfrozen
            dm = np.zeros((r.order+1, n, n))
            dm[0, :f, :f] = 2. * np.eye(f)
            dm[0, f:, f:] = r._dm0
            q = self._coefficients
            dm[2:, f:, f:] = q[1:-1]
            if kind == 'dyall':
                data = r._space.data
                for s in 'cav':
                    j = f + data.off[s]
                    part = slice(j, j + data.dims[s])
                    local = slice(j-f, j-f + data.dims[s])
                    if r._shared is not None and s != 'a':
                        label = 'core' if s == 'c' else 'virtual'
                        x = q[2:, local, local]-q[1:-1, local, local]
                        dm[2:, part, part] += r._shared.fixed(label, x)
                    else:
                        dm[2:, part, part] = q[2:, local, local]
            if not by_order:
                dm = dm.sum(axis=0)
        return c @ dm @ c.T if ao_repr else dm

    def one_body(self, integrals, *, ao_repr=False, kind='dyall', by_order=False):
        """Contract a real symmetric one-body operator or batch (..., n, n).

        Integrals use the result MO order by default. Returns the
        electronic part only. With by_order=True the order axis comes first.
        """
        op = real_array(np, host(integrals), 'operator')
        c = self._result.mo_coeff
        n = c.shape[0 if ao_repr else 1]
        if op.shape[-2:] != (n, n) or not np.allclose(
                op, op.swapaxes(-1, -2), atol=1.e-11, rtol=1.e-12):
            raise ValueError(f'expected symmetric operator(s) of shape (..., {n}, {n})')
        dm = self.make_rdm1(ao_repr, kind=kind, by_order=by_order)
        return np.tensordot(dm, op, axes=((-2, -1), (-1, -2)))

    def dipole(self, origin=(0., 0., 0.), *, kind='dyall', by_order=False):
        """Total dipole in e bohr, including nuclei. Origin is in bohr."""
        origin = real_array(np, host(origin), 'origin')
        if origin.shape != (3,):
            raise ValueError('origin must be a three-vector in bohr')
        mol = self._result._mol
        with mol.with_common_origin(origin):
            position = mol.intor_symmetric('int1e_r', comp=3)
        answer = -self.one_body(position, ao_repr=True, kind=kind, by_order=by_order)
        nuclear = mol.atom_charges() @ (mol.atom_coords()-origin)
        if by_order:
            answer[0] += nuclear
        else:
            answer += nuclear
        return answer
