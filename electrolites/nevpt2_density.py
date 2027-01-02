"""Unrelaxed one-particle density of NEVPT2 and its natural orbitals
(roadmap H16, ``docs/M4_NEVPT2_DENSITY.md``).

    from electrolites import fic_nevpt2_gpu, nevpt2_density
    pt = fic_nevpt2_gpu.FICNEVPT2(mc)
    d = nevpt2_density.density(pt)              # kind='sc' for SC-NEVPT2
    d.occupations, d.natural_orbitals, d.dipole()

The first-order function |1> = sum_P c_P E_p1q1 E_p2q2 |0> is not reduced to
density matrices of the reference.  It is written as

    |1> = sum a^+_A a^+_B a_J a_I |phi^{AB}_{IJ}>

with core holes I, J, virtual particles A, B and vectors phi of the active
space with the remaining electrons.  They span at most as many dimensions as
there are strings of active operators in the class, so that every element of
<1|E_pq|1> is a contraction of amplitudes with one-electron matrix elements
between a few active vectors.  The result is exact: no cumulants and no
four- or five-particle density matrices.
"""
import dataclasses
import functools

import numpy as np

from pyscf import lib

from electrolites._population import host
from electrolites.ormas import _Strings

# the operators E_p1q1 E_p2q2 of each class and the axes of its amplitudes
# (``mrpt2_sym.class_pattern``): i, j core; t, u, v active; a, b virtual
CLASSES = {'A': ('ti', 'uv', 'tuvi'), 'B': ('ti', 'uj', 'tuij'),
           'C': ('at', 'uv', 'atuv'), 'D1': ('ai', 'tu', 'aitu'),
           'D2': ('ti', 'au', 'tiau'), 'E': ('ti', 'aj', 'tiaj'),
           'F': ('at', 'bu', 'atbu'), 'G': ('ai', 'bt', 'aibt'),
           'H': ('ai', 'bj', 'aibj')}


# -- active space -----------------------------------------------------------

@functools.lru_cache(maxsize=64)
def _annihilators(norb, ne):
    """[<K|a_q|J>] over the strings J of ne and K of ne - 1 electrons."""
    a = _Strings((norb,), [(ne,)]).ann1((ne - 1,), 0)[0]
    return [a[q::norb] for q in range(norb)]


def _ladder(vecs, norb, nelec, spin, create):
    """a_q (or a_q^+) on vectors (m, na, nb): (norb, m, na', nb'), and the
    new electron numbers; None if there is no such state."""
    ne = list(nelec)
    ne[spin] += 1 if create else -1
    if ne[spin] < 0 or ne[spin] > norb:
        return None, tuple(ne)
    ops = _annihilators(norb, max(nelec[spin], ne[spin]))
    m, na, nb = vecs.shape
    out = []
    for a in ops:
        a = a.T if create else a
        if spin == 0:
            x = a @ vecs.transpose(1, 0, 2).reshape(na, -1)
            out.append(x.reshape(-1, m, nb).transpose(1, 0, 2))
        else:
            x = a @ vecs.transpose(2, 0, 1).reshape(nb, -1)
            out.append(x.reshape(-1, m, na).transpose(1, 2, 0))
    out = np.array(out)
    return (-out if spin and nelec[0] % 2 else out), tuple(ne)


def _strings(ci, norb, nelec, ops):
    """The vectors op_1 op_2 ... |0> for all orbitals, (norb,)*k + (na, nb);
    ``ops``: (create, spin) of each operator."""
    v, ne = ci[None], nelec
    for create, spin in reversed(ops):
        v, ne = _ladder(v, norb, ne, spin, create)
        if v is None:
            return None
        v = v.reshape((-1,) + v.shape[2:])
    return v                     # the last operator's orbital runs fastest


# -- the wavefunction -------------------------------------------------------

@dataclasses.dataclass
class _Part:
    """T[holes, particles, m] with the active vectors basis[m]; same-spin
    pairs are antisymmetric and counted twice (weight 1/2)."""
    t: np.ndarray
    basis: np.ndarray
    nelec: tuple


def _parity(perm):
    return (-1) ** sum(a > b for i, a in enumerate(perm) for b in perm[i + 1:])


def _canonical(ops):
    """(sign, holes, particles, active) of a product of operators (label,
    create, spin), reordered to a^+_A a^+_B a_J a_I (active operators) with
    alpha before beta in (A, B) and (I, J)."""
    part = sorted((k for k, o in enumerate(ops) if o[0] in 'ab'),
                  key=lambda k: ops[k][2])
    hole = sorted((k for k, o in enumerate(ops) if o[0] in 'ij'),
                  key=lambda k: ops[k][2])
    act = [k for k, o in enumerate(ops) if o[0] in 'tuv']
    sign = _parity(part + hole[::-1] + act)
    return sign, [ops[k] for k in hole], [ops[k] for k in part], \
        [ops[k] for k in act]


def first_order(ci, norb, nelec, amplitudes, thresh=1e-13):
    """|1> as {(hole spins, particle spins): _Part} from the amplitudes
    {pattern: tensor} of ``CLASSES``."""
    ci = np.asarray(ci, dtype=float)
    terms = {}
    for name, c in amplitudes.items():
        c = np.asarray(c)
        if c.size == 0:
            continue
        e1, e2, axes = CLASSES[name]
        for s1 in (0, 1):
            for s2 in (0, 1):
                sign, holes, parts, act = _canonical(
                    [(e1[0], True, s1), (e1[1], False, s1),
                     (e2[0], True, s2), (e2[1], False, s2)])
                v = _strings(ci, norb, nelec, [o[1:] for o in act])
                if v is None:
                    continue
                order = [axes.index(o[0]) for o in holes + parts + act]
                x = sign * c.transpose(order)
                x = x.reshape(x.shape[:len(holes) + len(parts)] + (-1,))
                key = tuple(o[2] for o in holes), tuple(o[2] for o in parts)
                terms.setdefault(key, []).append((x, v))
    psi = {}
    for key, xs in terms.items():
        v = np.concatenate([y for _, y in xs])
        shape = v.shape[1:]
        u, s, w = np.linalg.svd(v.reshape(len(v), -1), full_matrices=False)
        keep = s > thresh * max(s.max(initial=0), 1e-300)
        if not keep.any():
            continue
        u = u[:, keep] * s[keep]
        t, k = 0., 0
        for x, y in xs:
            t = t + lib.dot(x.reshape(-1, len(y)), np.ascontiguousarray(
                u[k:k + len(y)])).reshape(x.shape[:-1] + (-1,))
            k += len(y)
        nh, npart = len(key[0]), len(key[1])
        if nh == 2 and key[0][0] == key[0][1]:
            t = t - t.swapaxes(0, 1)
        if npart == 2 and key[1][0] == key[1][1]:
            t = t - t.swapaxes(nh, nh + 1)
        ne = tuple(nelec[s] + key[0].count(s) - key[1].count(s)
                   for s in (0, 1))
        psi[key] = _Part(t, w[keep].reshape((-1,) + shape), ne)
    return psi


def _weight(spins):
    return .5 if len(spins) == 2 and spins[0] == spins[1] else 1.


def norm(psi):
    """<psi|psi>."""
    return sum(_weight(h) * _weight(p) * float(np.vdot(x.t, x.t))
               for (h, p), x in psi.items())


def _removals(spins, spin):
    """(axis, sign, remaining spins) for the removal of one of ``spins``
    from the product op_0 op_1 (only once for an equivalent pair)."""
    out = []
    for k, s in enumerate(spins):
        if s == spin and not (k == 1 and spins[0] == spins[1]):
            out.append((k, (-1) ** k, spins[:k] + spins[k + 1:]))
    return out


def rdm1s(psi, nc, norb, nv):
    """<psi| a^+_ps a_qs |psi>, (2, n, n) over core, active, virtual."""
    n = nc + norb + nv
    act, vir = slice(nc, nc + norb), slice(nc + norb, n)
    dm = np.zeros((2, n, n))
    dm[:, range(nc), range(nc)] = norm(psi)
    for (h, p), x in psi.items():
        nh, w = len(h), _weight(h) * _weight(p)
        t = x.t
        flat = np.ascontiguousarray(t.reshape(-1, t.shape[-1]))
        d = w * lib.dot(flat.T, flat)
        for s in (0, 1):
            # holes and particles: same configuration otherwise
            for k, _, _ in _removals(h, s):
                y = np.moveaxis(t, k, 0).reshape(nc, -1)
                dm[s, :nc, :nc] -= w * (2 if _weight(h) < 1 else 1) \
                    * lib.dot(y, y.T)
            for k, _, _ in _removals(p, s):
                y = np.moveaxis(t, nh + k, 0).reshape(nv, -1)
                dm[s, vir, vir] += w * (2 if _weight(p) < 1 else 1) \
                    * lib.dot(y, y.T)
            v, _ = _ladder(x.basis, norb, x.nelec, s, False)
            if v is not None:
                v = v.reshape(norb, len(d), -1)
                dv = np.einsum('mn,tnx->tmx', d, v, optimize=True)
                dm[s, act, act] += lib.dot(v.reshape(norb, -1),
                                           dv.reshape(norb, -1).T)
            for k, sp, p1 in _removals(p, s):
                # <y| a^+_t a_a |x>
                y = psi.get((h, p1))
                if y is not None:
                    v, _ = _ladder(x.basis, norb, x.nelec, s, True)
                    f = sp * (-1) ** (len(p1) + nh) * _weight(h)
                    g = _overlap(y.t, np.moveaxis(t, nh + k, 0))
                    m = np.einsum('kxy,tmxy->tkm', y.basis, v, optimize=True)
                    z = f * np.einsum('akm,tkm->ta', g, m, optimize=True)
                    dm[s, act, vir] += z
                    dm[s, vir, act] += z.T
                # <y| a^+_i a_a |x>
                for q, sh, h1 in _removals(h, s):
                    y = psi.get((h1, p1))
                    if y is None:
                        continue
                    # a^+_i on a_J a_I: + for I alone, - for I, + for J
                    sh = sh if nh == 1 else -sh
                    f = sp * (-1) ** len(p1) * sh
                    z = np.moveaxis(t, (q, nh + k), (0, 1))
                    m = lib.dot(y.basis.reshape(len(y.basis), -1),
                                x.basis.reshape(len(x.basis), -1).T)
                    z = z.reshape(nc * nv, -1) @ (y.t @ m).ravel()
                    z = f * z.reshape(nc, nv)
                    dm[s, :nc, vir] += z
                    dm[s, vir, :nc] += z.T
            for q, sh, h1 in _removals(h, s):
                # <y| a^+_i a_t |x> = -<y| a_t a^+_i |x>
                y = psi.get((h1, p))
                if y is not None:
                    v, _ = _ladder(x.basis, norb, x.nelec, s, False)
                    sh = sh if nh == 1 else -sh
                    f = -sh * (-1) ** len(p) * (-1) ** (len(p) + len(h1)) \
                        * _weight(p)
                    g = _overlap(y.t, np.moveaxis(t, q, 0))
                    m = np.einsum('kxy,tmxy->tkm', y.basis, v, optimize=True)
                    z = f * np.einsum('ikm,tkm->it', g, m, optimize=True)
                    dm[s, :nc, act] += z
                    dm[s, act, :nc] += z.T
    return dm


def _overlap(y, t):
    """sum_ext y[ext, k] t[o, ext, m] as (o, k, m)."""
    y = np.ascontiguousarray(y.reshape(-1, y.shape[-1]))
    t = t.reshape(t.shape[0], -1, t.shape[-1])
    return np.einsum('xk,oxm->okm', y, t, optimize=True)


def _reference(ci, nelec):
    return {((), ()): _Part(np.ones(1), np.asarray(ci, float)[None],
                            tuple(nelec))}


def unrelaxed_rdm1s(ci, norb, nelec, amplitudes, nc, nv, order='full',
                    normalization='exact'):
    """(dm, <1|1>) of |0> + |1>, spin-resolved, correlated orbitals only."""
    if order not in ('full', 'first'):
        raise ValueError("order: 'full' or 'first'")
    if normalization not in ('exact', 'expanded'):
        raise ValueError("normalization: 'exact' or 'expanded'")
    ref = _reference(ci, nelec)
    one = first_order(ci, norb, nelec, amplitudes)
    nn = norm(one)
    d0 = rdm1s(ref, nc, norb, nv)
    total = rdm1s({**ref, **one}, nc, norb, nv)
    if order == 'first':
        return total - rdm1s(one, nc, norb, nv), nn
    if normalization == 'exact':
        return total / (1 + nn), nn
    return total - nn * d0, nn


# -- driver -----------------------------------------------------------------

class _Observables:
    """Properties common to determinant and spin-traced MPS densities."""

    @functools.cached_property
    def _natural(self):
        w, u = np.linalg.eigh(self.dm1)
        return w[::-1], self.mo_coeff @ u[:, ::-1]

    @property
    def occupations(self):
        """Natural occupation numbers, descending."""
        return self._natural[0]

    @property
    def natural_orbitals(self):
        return self._natural[1]

    @property
    def reference_weight(self):
        return 1 / (1 + self.norm)

    def dipole(self, origin=(0., 0., 0.)):
        """Dipole moment (e bohr) as the expectation value; not the
        derivative of the energy with respect to a field."""
        mol = self.mol
        with mol.with_common_origin(origin):
            r = mol.intor_symmetric('int1e_r')
        q, x = mol.atom_charges(), mol.atom_coords() - np.asarray(origin)
        return q @ x - np.einsum('xpq,qp->x', r, self.dm1_ao)


@dataclasses.dataclass
class Density(_Observables):
    """``dm1s``: spin-resolved, in the orbitals ``mo_coeff``; ``norm``:
    <1|1>."""
    mol: object
    mo_coeff: np.ndarray
    dm1s: np.ndarray
    norm: float
    e_tot: float

    @property
    def dm1(self):
        return self.dm1s.sum(axis=0)

    @property
    def dm1s_ao(self):
        c = self.mo_coeff
        return c @ self.dm1s @ c.T

    @property
    def dm1_ao(self):
        return self.dm1s_ao.sum(axis=0)


def _sc_amplitudes(pt):
    """One projection along H|0> per set of external orbitals."""
    xp = pt.xp
    for s, v in zip(pt._subs_sc, pt._vt_sc):
        nrm, den = xp.sum(v * v, axis=0), xp.sum(s.D * v * v, axis=0)
        ok = nrm > 1e-30
        factor = xp.where(ok, -nrm / xp.where(ok, den, 1.), 0.)
        yield s, v * factor


def _raw_amplitudes(pt, kind='fic'):
    """First-order amplitudes and squared norm on the solver backend."""
    if kind not in ('fic', 'sc'):
        raise ValueError("kind: 'fic' or 'sc'")
    if pt._h_ranges is not None:
        raise ValueError("the i, j, a, b amplitudes were not stored: set "
                         "pt.h_class = 'store' and run the kernel again")
    xp = pt.xp
    from electrolites import caspt2_gpu
    raw = pt._raw_zero(skip_h=False)
    if kind == 'fic':
        norm = pt.norm
        for s, x in zip(pt._subs, pt.amplitudes):
            pt._scatter(raw, s, s.W @ x)
    else:
        norm = 0.
        for s, x in _sc_amplitudes(pt):
            norm += xp.sum(x * x)
            pt._scatter(raw, s, s.W @ x)
    return {k: x.reshape(caspt2_gpu._shape(k, pt._data.dims))
            for k, x in raw.items()}, float(norm)


def amplitudes(pt, kind='fic'):
    """The raw amplitudes {pattern: host tensor} of a solved FICNEVPT2."""
    raw, _ = _raw_amplitudes(pt, kind)
    return {k: host(x) for k, x in raw.items()}


def density(pt, kind='fic', order='full', normalization='exact'):
    """The unrelaxed density of a ``fic_nevpt2_gpu.FICNEVPT2`` object (run
    if necessary).

    kind           'fic' or 'sc' (fully or strongly contracted |1>)
    order          'full': with <1|E_pq|1>; 'first': <0|E|0> + 2 <0|E|1>
    normalization  'exact': divided by 1 + <1|1>; 'expanded': through second
                   order, <0+1|E|0+1> - <1|1> <0|E|0>
    """
    if pt.e_corr is None:
        pt.h_class = 'store'
        pt.kernel()
    if not pt.converged or (hasattr(pt, '_transition_input')
                            and pt._transition_input != pt._transition_settings()):
        raise ValueError('run and converge kernel() with the current settings first')
    amp = amplitudes(pt, kind)
    mc, nf = pt.mc, pt.nfrozen
    nmo = pt.mo_coeff.shape[1]
    d, nn = unrelaxed_rdm1s(pt.ci, mc.ncas, pt.nelecas, amp, mc.ncore - nf,
                            nmo - mc.ncore - mc.ncas, order, normalization)
    dm = np.zeros((2, nmo, nmo))
    dm[:, range(nf), range(nf)] = 1.
    dm[:, nf:, nf:] = d
    return Density(pt.mol, pt.mo_coeff, dm, nn,
                   pt.e_tot if kind == 'fic' else pt.e_tot_sc)
