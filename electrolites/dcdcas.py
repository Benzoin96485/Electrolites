"""DCD-CAS(2), the second-order dynamic-correlation-dressed CASCI.

For each total spin S the whole CASCI space is dressed with the
uncontracted first-order interacting space, whose zeroth-order energies
come from the Dyall Hamiltonian (ORCA 7 manual, section 3.24). A
first-order bias correction is applied to the roots by default. The
active space is taken as given and is never changed. Energies are in
hartree. See docs/M5_DCDCAS.md for the equations and the tests.
"""
from dataclasses import dataclass, field

import numpy as np
from pyscf import ao2mo, lib, scf
from pyscf.fci import cistring, direct_spin1
from pyscf.lib import logger
from scipy.sparse import csr_matrix

from electrolites.frozen_core import check_frozen
from electrolites.isc.soc import SpinState

__all__ = ['dcdcas2', 'DCDCASResult', 'SpinBlock']


class _Ladder:
    """a_p and a+_p of either spin on arrays (na, nb, ...)."""

    def __init__(self, norb):
        self.norb = norb
        self._maps = {}

    def _des(self, p, ne):
        if ne not in self._maps:
            n = self.norb
            table = cistring.gen_des_str_index(range(n), ne)
            shape = (cistring.num_strings(n, ne - 1), cistring.num_strings(n, ne))
            src = np.repeat(np.arange(shape[1]), table.shape[1])
            orb, dst, sign = (table[..., k].ravel() for k in (1, 2, 3))
            self._maps[ne] = [
                csr_matrix((sign[orb == q].astype(float), (dst[orb == q], src[orb == q])),
                           shape=shape) for q in range(n)]
        return self._maps[ne][p]

    def apply(self, op, spin, p, v, nelec):
        """op = -1 annihilates, +1 creates; v belongs to nelec."""
        ne = nelec[spin]
        m = self._des(p, ne) if op < 0 else self._des(p, ne + 1).T
        if spin == 0:
            return (m @ v.reshape(v.shape[0], -1)).reshape((m.shape[0],) + v.shape[1:])
        w = np.moveaxis(v, 1, 0)
        w = (m @ w.reshape(w.shape[0], -1)).reshape((m.shape[0],) + w.shape[1:])
        # beta strings stand to the right of the alpha string
        return np.moveaxis(w, 0, 1) * (-1) ** nelec[0]

    def dim(self, nelec):
        return np.prod([cistring.num_strings(self.norb, k) for k in nelec], dtype=int)

    def valid(self, nelec):
        return all(0 <= k <= self.norb for k in nelec)


class _Active:
    """The active Hamiltonian, diagonalized once in each needed sector."""

    def __init__(self, h, g):
        self.h, self.g = h, g
        self.norb = len(h)
        self.ladder = _Ladder(self.norb)
        self._eig = {}

    def dense(self, nelec):
        dim = self.ladder.dim(nelec)
        if sum(nelec) == 0:
            return np.zeros((1, 1))
        addr, mat = direct_spin1.pspace(self.h, self.g, self.norb, nelec, np=dim)
        out = np.zeros((dim, dim))
        out[np.ix_(addr, addr)] = mat
        return out

    def eigh(self, nelec):
        if nelec not in self._eig:
            self._eig[nelec] = np.linalg.eigh(self.dense(nelec))
        return self._eig[nelec]

    def spin_states(self, nelec):
        """All states with S = M_S: the null space of S+, diagonalized."""
        na, nb = nelec
        dim = self.ladder.dim(nelec)
        basis = np.eye(dim)
        if nb > 0 and na < self.norb:
            eye = basis.reshape([cistring.num_strings(self.norb, k) for k in nelec] + [dim])
            sp = 0.
            for p in range(self.norb):
                w = self.ladder.apply(-1, 1, p, eye, nelec)
                sp = sp + self.ladder.apply(1, 0, p, w, (na, nb - 1))
            sp = sp.reshape(-1, dim)
            w, v = np.linalg.eigh(sp.T @ sp)
            basis = v[:, w < 1e-6]
        if basis.shape[1] == 0:
            raise ValueError('no state of this spin in the active space')
        e, u = np.linalg.eigh(basis.T @ self.dense(nelec) @ basis)
        return e, basis @ u


def _sum_poles(out, amp, left, right, gap):
    """out[k] += sum_Ke <I|K,e><K,e|J> / gap^(k+1).

    amp (nx, K, J), left and right (nx, ne) with the external part of the
    coupling, gap (K, ne). left is None for amp already labelled by e.
    """
    nstate = amp.shape[-1]
    if left is None:
        a = amp.transpose(1, 0, 2).reshape(-1, nstate)
        w = 1. / gap.ravel()
        for k in range(len(out)):
            out[k] += (a.T * w ** (k + 1)) @ a
        return
    nx, nk = amp.shape[:2]
    pair = (left[:, None] * right[None]).reshape(nx * nx, -1)
    a = amp.transpose(1, 0, 2)
    for k in range(len(out)):
        w = (pair @ (gap.T ** -(k + 1.))).T.reshape(nk, nx, nx)
        out[k] += np.tensordot(a, w @ a, axes=((0, 1), (0, 1)))


class _Dresser:
    """The sums over the first-order space for one spin block."""

    def __init__(self, act, ints, ec, ev, order):
        self.act, self.ints, self.order = act, ints, order
        self.ec, self.ev = ec, ev
        self.min_gap = np.inf

    def _add(self, out, vecs, nelec, delta, e0, left=None, right=None):
        """vecs (na, nb, x, J) in the active sector nelec."""
        e, u = self.act.eigh(nelec)
        na, nb, nx, ns = vecs.shape
        amp = (u.T @ vecs.reshape(na * nb, -1)).reshape(-1, nx, ns).transpose(1, 0, 2)
        for a in range(0, len(delta), 4096):
            d = delta[a:a+4096]
            gap = (e - e0)[:, None] + d
            self.min_gap = min(self.min_gap, float(gap.min()))
            if left is None:
                _sum_poles(out, amp[a:a+4096], None, None, gap)
            else:
                _sum_poles(out, amp, left[:, a:a+4096], right[:, a:a+4096], gap)

    def run(self, c, nelec, e0):
        """{class: array (order + 1, J, J)} for the CI states c (na, nb, J)."""
        x, n, lad = self.ints, self.act.norb, self.act.ladder
        ec, ev = self.ec, self.ev
        nc, nv, ns = len(ec), len(ev), c.shape[-1]
        out = {k: np.zeros((self.order + 1, ns, ns)) for k in 'ABCDEFG'}

        def sector(*steps):
            ne = list(nelec)
            for op, s in steps:
                ne[s] += op
            return tuple(ne)

        # E_uv^sigma|J>, the building block of classes A, C and D
        single = np.zeros((2, n, n) + c.shape)
        for s in (0, 1):
            low = sector((-1, s))
            if not lad.valid(low):
                continue
            for v in range(n):
                w = lad.apply(-1, s, v, c, nelec)
                for u in range(n):
                    single[s, u, v] = lad.apply(1, s, u, w, low)
        euv = single.sum(0)

        if nc:
            # A: i -> t, with one more active electron
            seed = np.einsum('ti,abJ->tabiJ', x['fai'], c)
            seed += np.einsum('tiuv,uvabJ->tabiJ', x['aiaa'], euv, optimize=True)
            for s in (0, 1):
                up = sector((1, s))
                if lad.valid(up):
                    vec = sum(lad.apply(1, s, t, seed[t], nelec) for t in range(n))
                    self._add(out['A'], vec, up, -ec, e0)
            # E: i j -> t a
            for s in (0, 1):
                up = sector((1, s))
                if not lad.valid(up) or not nv:
                    continue
                vec = np.stack([lad.apply(1, s, t, c, nelec) for t in range(n)], 2)
                for i in range(nc):
                    direct = x['viac'][:, i].transpose(1, 2, 0).reshape(n, -1)
                    swap = x['viac'].transpose(2, 1, 3, 0)[:, :, i].reshape(n, -1)
                    d = (ev[None, :] - ec[i] - ec[:, None]).ravel()
                    self._add(out['E'], vec, up, d, e0, direct, 2 * direct - swap)
            # B: i j -> t u; the sum over ordered hole pairs counts twice
            pairs = x['aiai'].transpose(0, 2, 1, 3).reshape(n * n, -1)
            d = -(ec[:, None] + ec).ravel()
            self._pairs(out['B'], c, nelec, 1, pairs, d, e0)
        if nv:
            # C: t -> a, with one less active electron
            for s in (0, 1):
                dn = sector((-1, s))
                if not lad.valid(dn):
                    continue
                vec = 0.
                for t in range(n):
                    w = lad.apply(-1, s, t, c, nelec)
                    vec = vec + np.einsum('v,abJ->abvJ', x['fva'][:, t], w)
                    for s2 in (0, 1):
                        low = list(dn)
                        low[s2] -= 1
                        if not lad.valid(low):
                            continue
                        for v in range(n):
                            y = lad.apply(-1, s2, v, w, dn)
                            # sum_u (at|uv) u+
                            for u in range(n):
                                z = lad.apply(1, s2, u, y, tuple(low))
                                vec += np.einsum('v,abJ->abvJ', x['vaaa'][:, t, u, v], z)
                self._add(out['C'], vec, dn, ev, e0)
            # F: t u -> a b
            pairs = x['vava'].transpose(1, 3, 0, 2).reshape(n * n, -1)
            d = (ev[:, None] + ev).ravel()
            self._pairs(out['F'], c, nelec, -1, pairs, d, e0)
        if nc and nv:
            # G: i t -> a b
            for s in (0, 1):
                dn = sector((-1, s))
                if not lad.valid(dn):
                    continue
                vec = np.stack([lad.apply(-1, s, t, c, nelec) for t in range(n)], 2)
                for i in range(nc):
                    blk = x['viva'][:, i]                       # (a, b, t)
                    d = (ev[:, None] + ev - ec[i]).ravel()
                    direct = blk.reshape(-1, n).T
                    swap = blk.transpose(1, 0, 2).reshape(-1, n).T
                    self._add(out['G'], vec, dn, d, e0, direct, 2 * direct - swap)
            self._class_d(out['D'], c, nelec, single, e0)
        return out

    def _pairs(self, out, c, nelec, op, pairs, d, e0):
        """Two electrons enter (op = 1) or leave (op = -1) the active space."""
        lad, n = self.act.ladder, self.act.norb
        for s, s2 in ((0, 0), (0, 1), (1, 0), (1, 1)):
            mid = list(nelec)
            mid[s2] += op
            end = list(mid)
            end[s] += op
            if not (lad.valid(mid) and lad.valid(end)):
                continue
            vec = []
            inner = [lad.apply(op, s2, u, c, nelec) for u in range(n)]
            for t in range(n):
                vec += [lad.apply(op, s, t, inner[u], tuple(mid)) for u in range(n)]
            self._add(out, np.stack(vec, 2), tuple(end), d, e0, .5 * pairs, pairs)

    def _class_d(self, out, c, nelec, single, e0):
        """i -> a with any rearrangement of the active electrons."""
        x, n, lad = self.ints, self.act.norb, self.act.ladder
        nc, nv = len(self.ec), len(self.ev)
        d = (self.ev[:, None] - self.ec).ravel()
        one = x['fvi'].reshape(1, -1)
        coul = x['viaa'].transpose(2, 3, 0, 1).reshape(n * n, -1)     # (ai|tu)
        exch = x['vaai'].transpose(1, 2, 0, 3)                        # (au|ti), [u,t,a,i]
        exch = exch.transpose(1, 0, 2, 3).reshape(n * n, nv * nc)
        same = np.concatenate([c[:, :, None]] + [
            single[s].reshape((n * n,) + c.shape).transpose(1, 2, 0, 3) for s in (0, 1)], 2)
        for s in (0, 1):
            w = [coul, coul]
            w[s] = coul - exch
            w = np.concatenate([one] + w)
            self._add(out, same, nelec, d, e0, w, w)
            # particle spin s, hole spin 1 - s: -(au|ti) t+_{1-s} u_s
            low, end = list(nelec), list(nelec)
            low[s] -= 1
            end[s] -= 1
            end[1 - s] += 1
            if not (lad.valid(low) and lad.valid(end)):
                continue
            inner = [lad.apply(-1, s, u, c, nelec) for u in range(n)]
            vec = np.stack([lad.apply(1, 1 - s, t, inner[u], tuple(low))
                            for t in range(n) for u in range(n)], 2)
            self._add(out, vec, tuple(end), d, e0, exch, exch)


def _mp2(ovov, ec, ev):
    """(gaps, weights) of i j -> a b, one chunk per i."""
    for i in range(len(ec)):
        g = ovov[:, i]                                               # (a, b, j)
        yield (ev[:, None, None] + ev[:, None] - ec - ec[i],
               2 * g * g - g * g.transpose(1, 0, 2))


@dataclass
class SpinBlock:
    """All roots of one spin. CI arrays belong to M_S = S.

    e_dressed are the eigenvalues of the dressed Hamiltonian, e_tot
    includes the bias correction. coeff are the columns of the DCD states
    in the CASCI states of ci_cas.
    """
    spin: float
    nelec: tuple
    e_cas: np.ndarray
    ci_cas: np.ndarray
    hamiltonian: np.ndarray
    e_dressed: np.ndarray
    e_tot: np.ndarray
    coeff: np.ndarray
    bias: np.ndarray
    classes: dict = field(repr=False)
    min_gap: float = 0.
    # B_k u_r for one dressed-root adjoint, keeping O(order * nroot) data.
    _moments: np.ndarray = field(default=None, repr=False)
    _moment_root: int = field(default=0, repr=False)

    @property
    def ci(self):
        return self.ci_cas @ self.coeff

    @property
    def corrected_hamiltonian(self):
        """C E C^T with the corrected energies, in the CASCI states."""
        return (self.coeff * self.e_tot) @ self.coeff.T


@dataclass
class DCDCASResult:
    """Spin blocks of dcdcas2 and the canonical orbitals they refer to."""
    mol: object
    mo_coeff: np.ndarray
    ncore: int
    ncas: int
    orbital_energies: tuple
    e_mp2: float
    blocks: dict
    density: np.ndarray = field(default=None, repr=False)

    def _state(self, spin, root):
        if spin not in self.blocks:
            raise ValueError(f'spin {spin} was not calculated')
        b = self.blocks[spin]
        if not 0 <= root < len(b.e_tot):
            raise ValueError('root is outside the CASCI space')
        return b, b.ci[..., root]

    def active_rdm1s(self, spin, root=0):
        """Alpha and beta one-particle density of the remixed CAS state."""
        b, ci = self._state(spin, root)
        return direct_spin1.make_rdm1s(np.ascontiguousarray(ci), self.ncas, b.nelec)

    def make_rdm1(self, spin, root=0):
        """AO density of the zeroth-order DCD state (no first-order part)."""
        core = self.mo_coeff[:, :self.ncore]
        act = self.mo_coeff[:, self.ncore:self.ncore + self.ncas]
        return 2 * core @ core.T + act @ sum(self.active_rdm1s(spin, root)) @ act.T

    def natural_orbitals(self, spin, root=0):
        """(occupations, active natural orbitals), fixed active space."""
        n, u = np.linalg.eigh(-sum(self.active_rdm1s(spin, root)))
        return -n, self.mo_coeff[:, self.ncore:self.ncore + self.ncas] @ u

    def spin_states(self, roots=None, corrected=None):
        """isc.SpinState objects for qdpt, {S: number of roots}.

        corrected {S: count} limits the bias correction to the lowest
        roots; the others keep the eigenvalues of the dressed matrix.
        """
        roots = {s: len(b.e_tot) for s, b in self.blocks.items()} if roots is None else roots
        out = []
        for s, count in roots.items():
            for k in range(count):
                b, ci = self._state(s, k)
                full = corrected is None or k < corrected.get(s, 0)
                e = float((b.e_tot if full else b.e_dressed)[k])
                out.append(SpinState(s, ci, b.nelec, self.ncas, e,
                                     f'DCD-CAS(2) S={s} root {k}'))
        return out

    def spin_orbit(self, z_act=None, roots=None, corrected=None, *, method='exact',
                   somf_device='cpu'):
        """Diagonalize the corrected Hamiltonian plus spin-orbit coupling.

        Returns a qdpt.Interaction with its spin-spin, zero-field-splitting
        and magnetic methods, see also kramers.kramers_tensors. The default
        uses all CASCI roots, which is the spin-dependent DCD-CAS(2)
        Hamiltonian. See spin_states for corrected. The SOMF operator is
        built from the density of the reference with somf_integrals
        (method), or given as z_act over the active part of self.mo_coeff.
        """
        from electrolites import qdpt, somf
        core = self.mo_coeff[:, :self.ncore]
        act = self.mo_coeff[:, self.ncore:self.ncore + self.ncas]
        if z_act is None:
            z = somf.somf_integrals(self.mol, self.density, method,
                                    device=somf.resolve_device(self.mol, somf_device))
            z_act = act.T @ z @ act
        out = qdpt.state_interaction(self.spin_states(roots, corrected), z_act)
        out.core, out.active, out.mol, out.density = core, act, self.mol, self.density
        return out


def _integrals(mc, mo, ncore, ncas, density_fit):
    """MO integral blocks, v virtual, i core, a active, (pq|rs)."""
    mol = mc.mol
    o = {'i': mo[:, :ncore], 'a': mo[:, ncore:ncore+ncas], 'v': mo[:, ncore+ncas:]}
    if density_fit:
        obj = density_fit
        chol = {}

        def left(p, q):
            if p + q not in chol:
                k = o[p].shape[1]
                part = [lib.einsum('Pmn,mp,nq->Ppq', lib.unpack_tril(np.asarray(x)), o[p], o[q])
                        for x in obj.loop()]
                chol[p + q] = np.concatenate(part).reshape(-1, k, o[q].shape[1])
            return chol[p + q]

        def eri(p, q, r, s):
            shape = tuple(o[k].shape[1] for k in (p, q, r, s))
            if min(shape) == 0:
                return np.zeros(shape)
            return lib.einsum('Ppq,Prs->pqrs', left(p, q), left(r, s))
    else:
        source = mc._scf._eri if mc._scf._eri is not None else mol

        def eri(p, q, r, s):
            c = [o[k] for k in (p, q, r, s)]
            shape = [k.shape[1] for k in c]
            if min(shape) == 0:
                return np.zeros(shape)
            return ao2mo.general(source, c, compact=False).reshape(shape)
    return eri


def _reference_density(mc, dm_active, ncas):
    if dm_active is None:
        if mc.ci is None:
            raise ValueError('run the CASSCF or CASCI first')
        if isinstance(mc.ci, (list, tuple)) and not hasattr(mc.fcisolver, 'weights'):
            raise ValueError('several CASCI roots: give dm_active for the Fock operator')
        dm_active = mc.fcisolver.make_rdm1(mc.ci, ncas, mc.nelecas)
    dm = np.asarray(dm_active, float)
    if dm.shape != (ncas, ncas) or abs(dm - dm.T).max() > 1e-8:
        raise ValueError('dm_active must be a symmetric (ncas, ncas) matrix')
    if abs(np.trace(dm) - sum(mc.nelecas)) > 1e-6:
        raise ValueError('dm_active has the wrong number of electrons')
    return dm


def dcdcas2(mc, spins=None, *, order=1, difference_dedicated=True, dm_active=None,
            nfrozen=0, density_fit=None, max_det=2000, response_root=0):
    """DCD-CAS(2) for all CASCI roots of the given total spins.

    mc: a finished PySCF CASSCF or CASCI. The active orbitals are kept;
    core and virtual orbitals are made canonical with the Fock matrix of
    dm_active (default: the, possibly state-averaged, density of mc).
    order is the order of the bias correction, 0 to switch it off.
    difference_dedicated uses the common MP2 energy for i j -> a b.
    nfrozen core orbitals are not correlated. density_fit is a pyscf DF
    object for the two-electron integrals; by default they are exact.
    max_det bounds the determinants in one active sector, since time and
    memory grow steeply with it.

    response_root selects the zero-based dressed column retained for a
    subsequent adjoint. It does not change the all-root energies or ordering.
    For derivatives after stationary CASSCF, use electrolites.dcdcas_grad.
    """
    if not isinstance(mc.mo_coeff, np.ndarray) or mc.mo_coeff.ndim != 2:
        raise ValueError('restricted real orbitals on the host are required')
    if np.iscomplexobj(mc.mo_coeff):
        raise ValueError('real orbitals are required')
    if getattr(mc.mol, 'nelec', None) is None or hasattr(mc.mol, 'lattice_vectors'):
        raise ValueError('molecules only')
    if not isinstance(order, (int, np.integer)) or order < 0:
        raise ValueError('order must be a non-negative integer')
    if (not isinstance(response_root, (int, np.integer)) or isinstance(response_root, bool)
            or response_root < 0):
        raise ValueError('response_root must be a non-negative integer')
    ncore, ncas = int(mc.ncore), int(mc.ncas)
    if not 0 <= nfrozen <= ncore:
        raise ValueError('nfrozen must lie between 0 and ncore')
    log = logger.new_logger(mc)
    nact = int(sum(mc.nelecas))
    spins = [.5 * (mc.nelecas[0] - mc.nelecas[1])] if spins is None else list(spins)
    sectors = {}
    for s in spins:
        two = round(2 * s)
        if abs(two - 2 * s) > 1e-10 or two < 0 or (nact - two) % 2 or two > nact \
                or (nact + two) // 2 > ncas:
            raise ValueError(f'spin {s} is not possible for this active space')
        sectors[two / 2] = ((nact + two) // 2, (nact - two) // 2)
    # determinants of the widest sector that the perturbers can reach
    act_dim = max(cistring.num_strings(ncas, a) * cistring.num_strings(ncas, b)
                  for ne in range(max(nact - 2, 0), min(nact + 2, 2 * ncas) + 1)
                  for a in [(ne + 1) // 2] for b in [ne // 2])
    if act_dim > max_det:
        raise ValueError(f'an active sector has {act_dim} determinants, more than max_det')

    # one-electron operators and canonical core / virtual orbitals
    mo = mc.mo_coeff.copy()
    act = mo[:, ncore:ncore + ncas]
    dm = _reference_density(mc, dm_active, ncas)
    hcore = mc.get_hcore()
    dmc = 2 * mo[:, :ncore] @ mo[:, :ncore].T
    dma = act @ dm @ act.T
    if density_fit:
        vj, vk = density_fit.get_jk(np.array([dmc, dma]))
    else:
        vj, vk = scf.hf.get_jk(mc.mol, np.array([dmc, dma]))
    fcore = hcore + vj[0] - .5 * vk[0]
    fock = fcore + vj[1] - .5 * vk[1]
    if nfrozen:
        occupied = mo[:, :ncore + ncas]
        check_frozen(occupied.T @ fock @ occupied, nfrozen, ncore, ncas, dm)
    e_core = mc.energy_nuc() + .5 * np.einsum('ij,ji', hcore + fcore, dmc)
    energies = []
    for part in (slice(0, nfrozen), slice(nfrozen, ncore), slice(ncore + ncas, None)):
        e, u = np.linalg.eigh(mo[:, part].T @ fock @ mo[:, part])
        mo[:, part] = mo[:, part] @ u
        energies.append(e)
    ec, ev = energies[1:]
    eri = _integrals(mc, mo[:, nfrozen:], ncore - nfrozen, ncas, density_fit)
    co, vi = mo[:, nfrozen:ncore], mo[:, ncore + ncas:]
    active = _Active(act.T @ fcore @ act, eri('a', 'a', 'a', 'a'))
    ints = dict(fai=act.T @ fcore @ co, fva=vi.T @ fcore @ act, fvi=vi.T @ fcore @ co,
                aiaa=eri('a', 'i', 'a', 'a'), vaaa=eri('v', 'a', 'a', 'a'),
                viaa=eri('v', 'i', 'a', 'a'), vaai=eri('v', 'a', 'a', 'i'),
                viac=eri('v', 'i', 'a', 'i'), viva=eri('v', 'i', 'v', 'a'),
                aiai=eri('a', 'i', 'a', 'i'), vava=eri('v', 'a', 'v', 'a'))
    vivi = eri('v', 'i', 'v', 'i') if len(ec) and len(ev) else None
    e_mp2 = 0. if vivi is None else float(sum((w / d).sum() for d, w in _mp2(vivi, ec, ev)))

    blocks = {}
    for spin, nelec in sectors.items():
        e, c = active.spin_states(nelec)
        if response_root >= len(e):
            raise ValueError(f'response_root outside the {len(e)} roots at spin {spin}')
        shape = [cistring.num_strings(ncas, k) for k in nelec]
        c = c.reshape(shape + [-1])
        work = _Dresser(active, ints, ec, ev, order)
        parts = work.run(c, nelec, e[0])
        if difference_dedicated:
            parts['H'] = np.zeros_like(parts['A'])
            parts['H'][0] = np.eye(len(e)) * e_mp2
        elif vivi is not None:
            diag = np.zeros((order + 1, len(e)))
            for d, w in _mp2(vivi, ec, ev):
                for j, ex in enumerate(e - e[0]):
                    diag[:, j] += [(w / (d + ex) ** (k + 1)).sum() for k in range(order + 1)]
            parts['H'] = np.array([np.diag(x) for x in diag])
        if not work.min_gap > 1e-3:
            raise ValueError(f'intruder state for S={spin}: smallest energy denominator '
                             f'{work.min_gap:.2e} Eh')
        if work.min_gap < .1:
            log.warn('DCD-CAS(2) S=%s: small energy denominator %.4f Eh', spin, work.min_gap)
        total = sum(parts.values())
        ham = np.diag(e + e_core) - .5 * (total[0] + total[0].T)
        levels, u = np.linalg.eigh(ham)
        # expansion of -sum V^2 / (E_K - E0 - Delta) in Delta
        delta = np.einsum('ij,i,ij->j', u, e - e[0], u)
        bias = -sum((delta ** k * np.einsum('ij,ik,kj->j', u, total[k], u)
                     for k in range(1, order + 1)), np.zeros(len(e)))
        selected = u[:, response_root]
        moments = .5 * (total[1:] @ selected + selected @ total[1:])
        blocks[spin] = SpinBlock(spin, nelec, e + e_core, c, ham, levels, levels + bias, u,
                                 bias, {k: -v[0] for k, v in parts.items()}, work.min_gap,
                                 moments, int(response_root))
        log.note('DCD-CAS(2) S = %s, %d roots, lowest E = %.10f', spin, len(e),
                 blocks[spin].e_tot[0])
    return DCDCASResult(mc.mol, mo, ncore, ncas, (ec, ev), e_mp2, blocks, dmc + dma)
