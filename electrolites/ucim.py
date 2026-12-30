"""Spin-resolved cluster-in-molecule energies of a molecular UHF reference.

    from electrolites.ucim import UCIM
    r = UCIM(mf, 'ump2', distance=5.5).kernel()
    print(r.e_corr, r.by_spin, r.e_occ)

Alpha and beta have independent localized occupied and virtual spaces.
Each central spin orbital owns its ordered shares.
See docs/M5_UCIM.md for definitions, controls and the scope of the model.
"""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf.lib import param

from . import cim
from ._population import array_module, host, real_array

__all__ = ['METHODS', 'UCIM', 'Job', 'Result', 'solve']
_LOCAL = ('dlpno-ump2', 'pno-uccsd', 'pno-uccsd(t)')
METHODS = ('ump2', 'uccsd', 'uccsd(t)', *_LOCAL)


@dataclass
class Result(cim.Result):
    """Energies in Eh. The first index of ``pairs`` labels the central spin
    orbital. Each unordered outside energy is divided equally between its
    endpoints. Indices run over active alpha, then active beta orbitals.
    """
    spin: np.ndarray = None
    pairs: np.ndarray = None
    triples: np.ndarray = None
    pair_components: dict = None
    local_clusters: list = None

    @property
    def by_spin(self):
        """Pair energies including both orderings and the outside corrections."""
        s = self.spin
        return {k: float(self.pairs[s[:, None]+s == n].sum())
                for n, k in enumerate(('aa', 'ab', 'bb'))}

    @property
    def e_ss(self):
        return float(self.pairs[self.spin[:, None] == self.spin].sum())

    @property
    def e_os(self):
        return float(self.pairs[self.spin[:, None] != self.spin].sum())

    @property
    def e_occ(self):
        return self.pairs.sum(axis=1)+self.triples.sum(axis=1)

    @property
    def t_by_spin(self):
        """Triples shares are separate from the pair ledger."""
        return dict(zip(('aaa', 'aab', 'abb', 'bbb'), map(float, self.triples.sum(axis=0))))


@dataclass
class Job:
    """Independent spin-resolved cluster in quasi-canonical orbitals."""
    method: str
    mol: object
    gpu: bool
    integrals: str
    auxbasis: object
    ao_atoms: np.ndarray
    aux_atoms: np.ndarray
    c: tuple
    eps: tuple
    rotation: tuple
    central: np.ndarray
    environment: tuple
    max_memory: float
    conv_tol: float
    conv_tol_normt: float
    max_cycle: int
    local: object = None

    @property
    def nocc(self):
        return tuple(map(len, self.rotation))

    @property
    def cost(self):
        no, nv = sum(self.nocc), sum(map(len, self.eps))-sum(self.nocc)
        if self.method in ('uccsd(t)', 'pno-uccsd(t)'):
            return float(no**3*nv**3*(no+nv))
        if self.method in ('uccsd', 'pno-uccsd'):
            return float(no**2*nv**4)
        return float(no**2*nv**2*(no+nv))

    def solve(self):
        return solve(self)


def _pair_block(xp, ov, eo, ev, rot, s, u, t1, t2):
    """One ordered share per LMO pair. Stream slabs of the first virtual.

    Like spins use 1/4 <ij||ab> tau_ij^ab. For unlike spins the swapped
    virtual order contributes equally, giving 1/2 (ia|jb) tau_ij^ab.
    """
    left, right = ov[s], ov[u]
    ni, nj, na, nb = len(eo[s]), len(eo[u]), len(ev[s]), len(ev[u])
    pairs = xp.zeros((ni, nj))
    if not ni*nj*na*nb or (s == u and (ni < 2 or na < 2)):
        return host(pairs)
    block = max(1, (64 << 20)//(8*ni*nj*nb))

    def rotate(z):
        # Rotate p -> i, then q -> j with a batched GEMM for each i.
        return rot[u] @ (rot[s] @ z.reshape(ni, -1)).reshape(ni, nj, -1)

    right = right.reshape(nj*nb, -1)
    for start in range(0, na, block):
        a = slice(start, start+block)
        g = left[:, a].reshape(-1, left.shape[-1]) @ right.T
        g = g.reshape(ni, -1, nj, nb).transpose(0, 2, 1, 3)
        if s == u:
            g = g-g.swapaxes(0, 1)       # (ib|ja) = (ja|ib) within this slab
        if t2 is None:
            t = g/(eo[s][:, None, None, None]+eo[u][:, None, None]-ev[s][a, None]-ev[u])
        else:
            t = t2[s, u][:, :, a]+t1[s][:, None, a, None]*t1[u][None, :, None, :]
            if s == u:
                t -= t1[s][None, :, a, None]*t1[u][:, None, None, :]
        pairs += (rotate(g)*rotate(t)).sum(axis=-1)
    p = host(pairs)*(.25 if s == u else .5)
    if s == u:
        np.fill_diagonal(p, 0.)
    return p


def _pairs(xp, job, ov, t1=None, t2=None):
    eps, u = ([xp.asarray(x) for x in z] for z in (job.eps, job.rotation))
    eo = [e[:n] for e, n in zip(eps, job.nocc)]
    ev = [e[n:] for e, n in zip(eps, job.nocc)]

    def block(s, v):
        return _pair_block(xp, ov, eo, ev, u, s, v, t1, t2)

    ab = block(0, 1)
    return np.block([[block(0, 0), ab], [ab.T, block(1, 1)]])


def _has_doubles(job):
    na, nb = job.nocc
    va, vb = (len(e)-n for e, n in zip(job.eps, job.nocc))
    return bool(na*nb*va*vb or min(na, va) >= 2 or min(nb, vb) >= 2)


def _integrals(job, xp):
    if job.integrals == 'exact':
        from .cc_triples import _three_index
        b = _three_index(job, job.c, None, xp, cim._CD_TOL, job.max_memory)
    else:
        # Omit empty transformations. A domain can contain just one spin.
        mp2 = job.method == 'ump2'
        blocks = [(x[:, :n], x[:, n:]) if mp2 else (x, x) for x, n in zip(job.c, job.nocc)]
        fitted = cim._fit_blocks(job, [(a, b) for a, b in blocks if a.size*b.size])
        rank, it = fitted[0].shape[-1], iter(fitted)
        b = [next(it) if a.size*b.size else xp.empty((a.shape[1], b.shape[1], rank))
             for a, b in blocks]
        if mp2:
            return b, None
    return [x[:n, n:] for x, n in zip(b, job.nocc)], b


def _solve(job, xp):
    if job.method not in METHODS or (job.method in _LOCAL) != (job.local is not None):
        raise ValueError('UCIM job method and local reference are inconsistent')
    if job.local is not None:
        from ._ucim_dlpno import solve
        return solve(job, xp)
    cc = job.method != 'ump2'
    do_t = job.method == 'uccsd(t)'
    out, pick = {}, job.central
    trip = np.zeros((len(pick), 4))
    if not _has_doubles(job):
        p = mp2 = np.zeros((len(pick),)*2)
    else:
        ov, b = _integrals(job, xp)
        if job.integrals == 'exact':
            out['eri_rank'] = b[0].shape[2]
        p = mp2 = _pairs(xp, job, ov)
        if cc:
            from . import _ucim_cc
            e, t1, t2 = _ucim_cc.amplitudes(job, xp, b)
            p = _pairs(xp, job, ov, t1, t2)
            if not np.isclose(e, p.sum(), rtol=1e-10, atol=1e-11):
                raise RuntimeError('UCCSD pairs do not reconstruct the cluster energy')
            if do_t:
                trip = _ucim_cc.triples(job, xp, b, t1, t2)
    if not np.isfinite(p).all():
        raise FloatingPointError('nonfinite UCIM cluster energy')
    out.update(mp2=mp2[pick].sum(axis=1), pairs=p[pick])
    if cc:
        out['ccsd'] = out['pairs'].sum(axis=1)
    if do_t:
        out.update(t=trip[pick].sum(axis=1), triples=trip[pick])
    if job.environment is not None:
        i, j = job.environment
        out['environment'] = p[i, j]+p[j, i]
    return out


def solve(job):
    """Calculate the ordered central shares and any environmental samples."""
    if not job.gpu:
        return _solve(job, np)
    import cupy
    import gpu4pyscf  # noqa: F401 (allocator)
    from .dlpno.devmem import pooled
    with pooled():
        return _solve(job, cupy)


@dataclass
class _Space:
    lmo: np.ndarray
    fock: np.ndarray
    vir: np.ndarray
    ev: np.ndarray
    pao: np.ndarray

    def virtual(self, cols, cut=cim._S_CUT):
        """Project into the actual virtual MO span of this spin. Zero PAOs
        are absent even for an exactly occupied minimal-basis shell."""
        from .dlpno.setup import orthocanonicalize
        if len(cols) == self.vir.shape[0]:
            return self.vir, self.ev
        p = self.pao[:, cols]
        p = p[:, np.any(p != 0., axis=0)]
        if not p.shape[1]:
            return self.vir[:, :0], self.ev[:0]
        u, ev = orthocanonicalize(p.T @ p, (p.T*self.ev) @ p, cut)
        return self.vir @ (p @ u), ev


def _space(s, r, c, e, n, core, localized):
    from ._localize import _joint_diagonalize
    c, e = host(c), host(e)
    if not np.isfinite(e).all() or (0 < n < len(e) and e[n:].min() <= e[:n].max()):
        raise ValueError('UCIM requires finite energies and a positive gap for each spin')
    if np.max(abs(c.T @ s @ c-np.eye(len(e))), initial=0.) > 1e-7:
        raise ValueError('nonorthonormal UHF orbitals')
    occ, vir = c[:, core:n], c[:, n:]
    if localized is None:
        u = _joint_diagonalize(occ.T @ r @ occ, 1e-14, 500, 'Foster-Boys')
        lmo = occ @ u
    else:
        lmo = host(localized)
        if np.iscomplexobj(lmo) or not np.isfinite(lmo).all() or lmo.shape != occ.shape:
            raise ValueError('c_lmo must contain two finite real active occupied blocks')
        u = occ.T @ s @ lmo
        if (np.max(abs(u.T @ u-np.eye(n-core)), initial=0.) > 1e-8
                or np.max(abs(occ @ u-lmo), initial=0.) > 1e-7):
            raise ValueError('c_lmo must span the orthonormal active occupied space per spin')
    # PAOs are represented in the orthonormal virtual frame.
    p = vir.T @ s
    norm = np.linalg.norm(p, axis=0)
    p = np.divide(p, norm, where=norm > 1e-10, out=np.zeros_like(p))
    return _Space(lmo, (u.T*e[core:n]) @ u, vir, e[n:], p)


def _reference(mf):
    """Semicanonical UHF data for a stationary determinant. In particular
    a PySCF one-electron HF may store the core eigenvectors for both spins,
    even when its virtual Fock blocks are not diagonal."""
    if (not mf.istype('UHF') or mf.istype('KohnShamDFT')
            or hasattr(mf.mol, 'lattice_vectors') or getattr(mf, 'with_solvent', None) is not None):
        raise NotImplementedError('UCIM requires a molecular UHF reference in vacuum')
    if not mf.converged or not np.isfinite(float(mf.e_tot)):
        raise ValueError('converge the UHF reference first')
    xp = array_module(mf.mo_coeff[0])
    occ = host(mf.mo_occ)
    if occ.ndim != 2 or len(occ) != 2 or not np.isin(occ, (0., 1.)).all():
        raise ValueError('UCIM requires two blocks of integer occupations')
    no = tuple(map(int, occ.sum(axis=1)))
    if sum(no) != mf.mol.nelectron:
        raise ValueError('UHF occupations do not conserve electron count')
    fock = mf.get_fock(dm=mf.make_rdm1())
    c, eps = [], []
    for z, n in enumerate(no):
        y = real_array(xp, mf.mo_coeff[z], 'UHF orbitals')
        f = real_array(xp, fock[z], 'UHF Fock matrix')
        order = np.argsort(-occ[z], kind='stable')
        y = y[:, xp.asarray(order)]
        h = host(y.T @ f @ y)
        if (np.max(abs(h[:n, n:]), initial=0.) > 1e-5
                or np.max(abs(h-h.T), initial=0.) > 1e-7):
            raise ValueError('nonstationary UHF determinant, converge the SCF further')
        y = host(y)
        diag = []
        for sl in (slice(None, n), slice(n, None)):
            block = h[sl, sl]
            e = block.diagonal()
            if np.max(abs(block-np.diag(e)), initial=0.) > 1e-9:
                e, u = np.linalg.eigh(block)
                y[:, sl] = y[:, sl] @ u
            else:
                idx = np.argsort(np.round(e, 7), kind='stable')
                e, y[:, sl] = e[idx], y[:, sl][:, idx]
            diag.append(e)
        c.append(y)
        eps.append(np.concatenate(diag))
    return xp, c, eps, no


def _dipole_pairs(xp, centers, near, data, slab_bytes=16 << 20):
    """Direct spin-pair tails. Batch the second orbital, padding only
    virtual transitions. Return the symmetric energy and forced inclusions.
    A GPU sends back at most one vector per first orbital.
    """
    n = len(centers)
    count = np.zeros(n, dtype=int)
    out, force = np.zeros((n, n)), np.zeros((n, n), dtype=bool)
    for i, (dipole, gap) in data.items():
        if np.isfinite(gap).all() and np.isfinite(dipole).all():
            count[i] = len(gap)
    width = int(count.max(initial=0))
    d = np.zeros((n, 3, width))
    e = np.full((n, width), np.inf)
    for i in np.flatnonzero(count):
        d[i, :, :count[i]], e[i, :count[i]] = data[i]
    d, e = xp.asarray(d), xp.asarray(e)
    for i in range(n-1):
        j = np.flatnonzero(~near[i, i+1:])+i+1
        if not len(j):
            continue
        r = centers[i]-centers[j]
        r2 = (r*r).sum(axis=1)
        valid = (r2 >= 1.e-24) & (count[j] > 0) & (count[i] > 0)
        force[i, j[~valid]] = force[j[~valid], i] = True
        j = j[valid]
        if not len(j):
            continue
        r, r2 = xp.asarray(r[valid]), xp.asarray(r2[valid])
        a = count[i]
        block = max(1, slab_bytes//(8*a*int(count[j].max())))
        val = xp.empty(len(j))
        di = d[i, :, :a]
        for first in range(0, len(j), block):
            s = slice(first, first+block)
            k, b = xp.asarray(j[s]), count[j[s]].max()
            dj = d[k, :, :b]
            # I-3 R R^T/R^2 acting on the three components of d_i.
            projected = di-3*(r[s]/r2[s, None])[:, :, None]*(r[s] @ di)[:, None, :]
            dot = projected.swapaxes(1, 2) @ dj
            den = e[i, :a, None]+e[k, None, :b]
            # A padded transition has zero dipole and infinite gap.
            bad = den.min(axis=(1, 2)) <= 0.
            den = xp.where(bad[:, None, None], 1., den)
            val[s] = xp.where(bad, xp.nan, -(dot*dot/den).sum(axis=(1, 2))/r2[s]**3)
        v = host(val)
        bad = ~np.isfinite(v)
        force[i, j[bad]] = force[j[bad], i] = True
        out[i, j[~bad]] = out[j[~bad], i] = v[~bad]
    return out, force


def _dipoles(x, r):
    """Direct spin-pair dipole energies for the non-neighbours only."""
    from .dlpno.options import make_options
    xp = np
    if x.gpu:
        import cupy as xp
    opts = make_options()
    centers = x.centroids/param.BOHR
    data = {}
    for i in np.flatnonzero((~x.near).any(axis=1)):
        spin, k = x.spin[i], i-x.spin[i]*x.nactive[0]
        space = x.orb[spin]
        atoms = np.unique(x.ao_atom[x.doi_virtual[i] > opts['T_CUT_DO_PRE']])
        v, e = space.virtual(np.flatnonzero(np.isin(x.ao_atom, atoms)), opts['S_CUT'])
        d = space.lmo[:, k] @ r @ v
        data[i] = d, e-space.fock[k, k]
    x.dipole, force = _dipole_pairs(xp, centers, x.near, data)
    x.near |= force


class UCIM(cim.CIM):
    """Spin-orbital CIM on a converged molecular UHF in vacuum.

    Choose ``ump2``, ``uccsd``, ``uccsd(t)``, ``dlpno-ump2``, ``pno-uccsd``
    or ``pno-uccsd(t)``.
    PNO-UCCSD projects the dense UHF doubles residual into spin pair
    spaces. Singles and the RI fitting basis remain complete. Its (T)
    uses all quasi-canonical cluster orbitals and no triples truncation.
    ``distance`` (angstrom),
    ``doi_threshold``, ``distant``, ``virtual_threshold``,
    ``ao_cut``, ``merge`` and ``integrals`` follow CIM. ``frozen`` is a common
    count per spin or a pair of counts. ``c_lmo`` can supply a basis for
    each active occupied spin space. ``domains`` accepts an explicit symmetric
    boolean neighbourhood matrix with a true diagonal, in active alpha then
    active beta order. ``dipole_min_distance`` (angstrom) can force close
    pairs into the explicit space. A GPU4PySCF UHF selects GPU execution.
    The local RI solver takes ``pno``, a ``dlpno_options`` mapping and an
    optional DLPNO-UMP2 GPU workspace budget ``gpu_memory`` in MiB.
    """

    def __init__(self, mf, method='ump2', *, distance=None, doi_threshold=None, threshold=None,
                 distant=None, virtual_threshold=None, frozen=None, auxbasis=None, c_lmo=None,
                 ao_cut=0., merge=True, integrals='ri', domains=None, dipole_min_distance=0.,
                 pno=None, dlpno_options=None, gpu_memory=None):
        method = str(method).lower().replace(' ', '')
        if method == 'dlpno-mp2':
            method = 'dlpno-ump2'
        if method not in _LOCAL and not method.startswith('u'):
            method = 'u'+method
        if method not in METHODS:
            raise ValueError(f'method must be one of {METHODS}')
        if domains is not None:
            if any(x is not None for x in (distance, doi_threshold, threshold)):
                raise ValueError('domains replaces the distance or DOI criterion')
            if distant is None:
                distant = 'none'
        local = method in _LOCAL
        super().__init__(mf, 'mp2' if local else method[1:], distance=distance, doi_threshold=doi_threshold,
                         threshold=threshold, distant=distant, virtual_threshold=virtual_threshold,
                         frozen=frozen, auxbasis=auxbasis, c_lmo=c_lmo, ao_cut=ao_cut,
                         merge=merge, integrals=integrals)
        self.method, self.domains = method, domains
        if local:
            from ._ucim_dlpno import options
            if self.integrals != 'ri' or self.ao_cut or self.virtual_threshold:
                raise ValueError('UCIM local solvers require RI and select their own PAO and AO domains')
            self.dlpno = True
            self.dlpno_options = options(method, pno, dlpno_options, gpu_memory)
        elif any(x is not None for x in (pno, dlpno_options, gpu_memory)):
            raise ValueError('PNO options require a UCIM local solver')
        self.dipole_min_distance = cim._positive(dipole_min_distance, 'dipole_min_distance')
        if self.dipole_min_distance and self.distant != 'dipole':
            raise ValueError("dipole_min_distance requires distant='dipole'")
        if self.domains is not None:
            self.distance = None

    def build(self):
        """Localize separately by spin and construct the spin-orbital graph."""
        from pyscf import df
        from .dlpno import setup as su
        self.clusters = None
        mf, mol = self.mf, self.mf.mol
        xp, c, eps, nocc = _reference(mf)
        self.gpu = xp is not np
        self.mo_coeff, self.mo_energy = c, eps
        if self.dlpno and self.dlpno_options['gpu_memory'] is not None and not self.gpu:
            raise ValueError('gpu_memory requires a GPU reference')
        if self.dlpno and any(y.shape != (mol.nao, mol.nao) for y in c):
            raise NotImplementedError('UCIM local solvers require full-rank UHF orbital spaces')
        core = su.count_frozen_core(mol) if self.frozen is None else self.frozen
        if not isinstance(core, (list, tuple)):
            core = (core, core)
        if len(core) != 2 or any(isinstance(k, bool) or not isinstance(k, Integral)
                                 or not 0 <= k <= n for k, n in zip(core, nocc)):
            raise ValueError('frozen must be an occupied orbital count or two spin counts')
        self.nocc, self.ncore = nocc, tuple(map(int, core))
        self.nactive = tuple(n-k for n, k in zip(nocc, self.ncore))
        if not sum(self.nactive):
            raise ValueError('no correlated electrons left')
        self.spin = np.repeat([0, 1], self.nactive)
        self.aux = (None if self.integrals == 'exact' else
                    self.auxbasis or df.make_auxbasis(mol, mp2fit=True))
        if self.c_lmo is not None and (np.isscalar(self.c_lmo) or len(self.c_lmo) != 2
                                       or any(z is None for z in self.c_lmo)):
            raise ValueError('c_lmo must contain both spin blocks')
        s = host(mf.get_ovlp())
        with mol.with_common_orig(mol.atom_coords().mean(axis=0)):
            r = mol.intor_symmetric('int1e_r', comp=3)
        self.orb = [_space(s, r, c[z], eps[z], nocc[z], self.ncore[z],
                           None if self.c_lmo is None else self.c_lmo[z]) for z in (0, 1)]
        lmo = np.hstack([space.lmo for space in self.orb])
        self.centroids = np.einsum('mi,xmn,ni->ix', lmo, r, lmo, optimize=True)*param.BOHR
        ao = mol.aoslice_by_atom()[:, 2:]
        self.ao_atom = np.repeat(np.arange(mol.natm), ao[:, 1]-ao[:, 0])
        self.doi = self.doi_virtual = None
        outer = self.doi_threshold is not None or self.virtual_threshold or self.distant == 'dipole'
        if self.dlpno or outer:
            if self.gpu:
                from .dlpno.setup import compute_doi
            else:
                from .dlpno.reference_cpu import compute_doi
            pao = np.hstack([space.vir @ space.pao for space in self.orb])
            local_grid = self.dlpno_options['DOI_GRID'] if self.dlpno else None
            if self.dlpno:
                self._local_overlaps = compute_doi(mol, lmo, pao, local_grid, need_uv=False)[:2]
        if outer:
            if self.dlpno and np.array_equal(local_grid, self.doi_grid):
                self.doi, all_uv = self._local_overlaps
            else:
                self.doi, all_uv, _ = compute_doi(mol, lmo, pao, self.doi_grid, need_uv=False)
            self.doi = .5*(self.doi+self.doi.T)
            self.doi_virtual = np.vstack((all_uv[:self.nactive[0], :mol.nao],
                                          all_uv[self.nactive[0]:, mol.nao:]))
        if self.domains is not None:
            m = host(self.domains)
            if (m.shape != (len(self.spin),)*2 or m.dtype.kind != 'b'
                    or not np.array_equal(m, m.T) or not m.diagonal().all()):
                raise ValueError('domains must be symmetric boolean with a true diagonal')
            self.near = m.copy()
        elif self.distance is not None:
            from scipy.spatial.distance import cdist
            self.near = cdist(self.centroids, self.centroids) <= self.distance
        else:
            self.near = (self.doi > self.doi_threshold) | (self.doi_threshold == 0)
            np.fill_diagonal(self.near, True)
        self.dipole = np.zeros(self.near.shape)
        if self.dipole_min_distance:
            from scipy.spatial.distance import cdist
            self.near |= cdist(self.centroids, self.centroids) < self.dipole_min_distance
        if self.distant == 'dipole' and not self.near.all():
            _dipoles(self, r)
        self.clusters = self._clusters()
        return self

    def _job(self, x):
        c, eps, u = [], [], []
        cols = np.flatnonzero(np.isin(self.ao_atom, x.atoms))
        if not len(cols):
            raise ValueError('UCIM: empty virtual domain, lower virtual_threshold')
        for z, space in enumerate(self.orb):
            nodes = x.orbitals[self.spin[x.orbitals] == z]-z*self.nactive[0]
            eo, rot = np.linalg.eigh(space.fock[np.ix_(nodes, nodes)])
            v, ev = space.virtual(cols)
            if len(eo) and len(space.ev) and (not len(ev) or not np.isfinite(ev).all()
                                               or ev.min() <= eo.max()):
                raise ValueError('UCIM: invalid virtual domain, lower virtual_threshold')
            c.append(np.hstack((space.lmo[:, nodes] @ rot, v)))
            eps.append(np.concatenate((eo, ev)))
            u.append(rot)
        atoms = np.unique(self.ao_atom[np.max(abs(np.hstack(c)), axis=1) >= self.ao_cut])
        if not len(atoms):
            raise ValueError('UCIM: ao_cut removed all atoms')
        local = None
        if self.dlpno:
            from ._ucim_dlpno import Reference
            ij, iu = self._local_overlaps
            nodes = x.orbitals
            local = Reference(self.mo_coeff, self.mo_energy, self.nocc, float(self.mf.e_tot),
                              self.dlpno_options, (ij[np.ix_(nodes, nodes)], iu[nodes]))
        return Job(self.method, self.mf.mol, self.gpu, self.integrals, self.aux, atoms, x.atoms,
                   tuple(y[np.isin(self.ao_atom, atoms)] for y in c), tuple(eps), tuple(u),
                   np.isin(x.orbitals, x.central), self._environment(x), self.mf.max_memory,
                   self.conv_tol, self.conv_tol_normt, self.max_cycle, local)

    def _result(self, energies, timings):
        pairs = np.zeros_like(self.dipole)
        local = [e.pop('local') for e in energies] if self.dlpno else None
        triples = np.zeros((len(self.spin), 4))
        for x, e in zip(self.clusters, energies, strict=True):
            pairs[np.ix_(x.central, x.orbitals)] = e.pop('pairs')
            if 'triples' in e:
                triples[x.central] = e.pop('triples')
        r = super()._result(energies, timings)
        for (i, j), (val, _) in r.outside_pairs.items():
            pairs[i, j] = pairs[j, i] = .5*val
        pairs += .5*self.dipole
        result = Result(**vars(r), spin=self.spin.copy(), pairs=pairs, triples=triples)
        if local is not None:
            from ._ucim_dlpno import components
            result.local_clusters = local
            result.pair_components = components(self, result)
        if not np.isclose(result.e_occ.sum(), r.e_corr, atol=1e-11, rtol=1e-11):
            raise RuntimeError('UCIM orbital shares do not reconstruct the correlation energy')
        return result
