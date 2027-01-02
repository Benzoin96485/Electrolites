"""First hyperpolarizability beta(-u-v; u, v) of CC3 with fixed orbitals.

    from electrolites.cc3_response import CC3
    from electrolites.cc3_quadratic import hyperpolarizability
    cc = CC3(mf, frozen=1)                     # RHF or UHF, CPU or GPU
    b = hyperpolarizability(cc, [(0., 0.), (.0656, .0656)])
    print(b['beta'].shape)                     # (2, 3, 3, 3)

Only first-order amplitudes and multipliers are solved for. Equations,
limits and checks: docs/M6_CC3_QUADRATIC.md.
"""
from itertools import product

import numpy as np

from ._cc_spectrum import _lookup, _pairs
from ._population import host
from .cc3_response import CC3

__all__ = ['hyperpolarizability']

POLE = 1e-4         # refused distance to a pole (hartree)


class _Quadratic:
    """First-order responses by frequency and their contraction to beta."""

    def __init__(self, cc):
        self.cc, self.left = cc, cc.solve_lambda()
        self.right, self.multipliers = {}, {}
        self.error = self.adjoint_error = 0.

    def _check(self, x, b, z):
        """Refuse shifts where a solution is dominated by one eigenvector.

        For such x the quotient x.b/x.x is the distance to the eigenvalue.
        """
        xp = self.cc.xp
        nx, nb = (host(xp.linalg.norm(v, axis=1)) for v in (x, b))
        for k in np.nonzero(nb < 1e-2*nx)[0]:
            distance = abs(complex(xp.vdot(x[k], b[k])))/nx[k]**2
            if distance < POLE or nb[k] < 1e-6*nx[k]:
                raise ValueError(f'the frequency {abs(z.real):.6f} is closer than {POLE} '
                                 'hartree to an excitation energy')

    def _run(self, action, b, shift, z):
        try:
            x, error = self.cc._solve(action, b, shift)
        except (RuntimeError, np.linalg.LinAlgError) as exc:
            raise RuntimeError(f'{exc}, at the frequency {z}: check the distance to '
                               'excitation energies') from exc
        self._check(x, b, z)
        return x, error

    def amplitudes(self, z):
        """(J - z) x = -xi."""
        if z not in self.right:
            cc, w = self.cc, z if z.imag else z.real
            rows = [cc.space.pack(cc.eq.first(w, None, f)[1:]) for f in cc.fields]
            self.right[z], e = self._run(cc._right(w), -cc.xp.stack(rows), w, z)
            self.error = max(self.error, e)
        return self.right[z]

    def legs(self, z):
        """Three fields with their amplitudes, and the multipliers with triples."""
        cc, s, eq = self.cc, self.cc.space, self.cc.eq
        w = z if z.imag else z.real
        legs = [eq.leg(w, s.unpack(x), f) for x, f in zip(self.amplitudes(z), cc.fields)]
        if z not in self.multipliers:
            # l (J(-z) + z) = -d2(E + lambda R), where J depends on -z.
            b = -cc.xp.stack([s.pack(eq.gradient(self.left, g)) for g in legs])
            action = cc._left(-w)
            self.multipliers[z], e = self._run(lambda v: action(v)+w*v, b, -w, z)
            self.adjoint_error = max(self.adjoint_error, e)
        lefts = []
        for v, g in zip(self.multipliers[z], legs):
            change = s.unpack(v)
            lefts.append((*change, eq.triples_multipliers(self.left, g, change)))
        return legs, lefts

    def tensor(self, shifts):
        """Third derivative of the Lagrangian along (operator, frequency) pairs."""
        eq = self.cc.eq
        data = {z: self.legs(z) for z in dict.fromkeys(shifts)}
        order = list(data)
        out = np.zeros((3, 3, 3), complex)
        # Multiplier of one pair with the second derivative along the others.
        pairs = {}
        for third, (a, b) in ((2, (0, 1)), (1, (0, 2)), (0, (1, 2))):
            lefts = data[shifts[third]][1]
            for i, j in product(range(3), repeat=2):
                first, second = sorted(((order.index(shifts[a]), i), (order.index(shifts[b]), j)))
                key = first, second, shifts[third]
                if key not in pairs:
                    eq.attach(x=data[order[first[0]]][0][first[1]],
                              y=data[order[second[0]]][0][second[1]])
                    pairs[key] = np.array(eq.pair(lefts))
                index = [0, 0, 0]
                index[a], index[b], index[third] = i, j, slice(None)
                out[tuple(index)] += pairs[key]
        # Third derivative at the ground-state multipliers.
        terms, now = {}, {}
        for index in product(range(3), repeat=3):
            key = tuple(sorted((order.index(z), i) for z, i in zip(shifts, index)))
            if key not in terms:
                new = {p: k for p, k in zip('xyz', key) if now.get(p) != k}
                eq.attach(**{p: data[order[n]][0][i] for p, (n, i) in new.items()})
                now.update(new)
                terms[key] = eq.third(self.left)
            out[index] += terms[key]
        eq.release()
        return out

    def beta(self, shifts):
        """-(1 + C)/2 of the tensor. C reverses all frequencies."""
        a = self.tensor(shifts)
        if not any(shifts):
            b = a
        elif any(z.real for z in shifts):
            b = self.tensor(tuple(-z for z in shifts))
        else:
            b = a.conj()
        out = -.5*(a+b)
        if not np.isfinite(out).all():
            raise RuntimeError('nonfinite CC3 quadratic response')
        return out


def hyperpolarizability(cc, freq=(0., 0.), *, method='cc3', **options):
    """First electric hyperpolarizability in atomic units, all 27 components.

    cc       a CC3 object of cc3_response, or an RHF or UHF object. Then
             ``method`` and ``options`` are those of CC3.
    freq     two input frequencies (u, v) in hartree, or a list of pairs.

    ``beta[i, j, k]`` belongs to (-u-v, u, v), with a leading axis for a list.
    The static tensor is the negative third derivative of the energy for a
    field that adds +F.r to the electronic Hamiltonian. Complex frequencies
    continue the same function analytically.
    """
    if isinstance(cc, CC3):
        if options or method not in ('cc3', cc.method):
            raise ValueError('options belong to the CC3 object')
    else:
        cc = CC3(cc, method, **options)
    raw, triples = _pairs(freq)
    damped = any(z.real and z.imag for zs in triples for z in zs)
    # Perturbed T3 and multipliers of up to three legs, and temporary copies.
    legs = max(len(set(zs)) for zs in triples)
    cc._room((6*legs+2)*cc.triples_bytes*(2 if any(z.imag for zs in triples for z in zs) else 1),
             'The stored triples response')
    work, store, out = _Quadratic(cc), {}, []
    for zs in triples:
        # Equal tensors up to permutation, sign reversal and conjugation.
        item = _lookup(store, zs)
        if item is None:
            item = store[zs] = work.beta(zs), None
        out.append(item[0])
    beta = np.array(out)
    if not damped:
        beta = beta.real
    return dict(beta=beta[0] if raw.ndim == 1 else beta, frequency=raw.copy(),
                output_frequency=raw.sum(axis=-1, dtype=complex if np.iscomplexobj(raw) else float),
                residual=max(work.error, work.adjoint_error), first_residual=work.error,
                multiplier_residual=work.adjoint_error, adjoint_residual=cc.adjoint_residual,
                amplitude_residual=cc.amplitude_residual, unique_triples=len(store),
                method=cc.method, backend=cc.backend,
                definition='fixed-orbital CC quadratic response')
