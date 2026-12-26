"""Cluster-in-molecule (CIM) correlation energies for RHF references
(roadmap E06; `docs/M5_CIM.md`).

The correlation energy is a sum over localized occupied orbitals i. Each E_i
comes from a calculation on a cluster: i, the occupied orbitals that overlap
with it, and the projected atomic orbitals of the atoms around them.

    from electrolites.cim import CIM
    r = CIM(mf, 'ccsd(t)', threshold=1e-3).kernel()
    r.e_corr, r.e_tot, r.parts
    CIM(mf_gpu, 'dlpno-ccsd(t)').kernel(workers=[0, 1])      # two GPUs

Clusters are independent. ``solve`` runs one ``Job``, and
``python -m electrolites.cim jobs.pkl energies.pkl`` a list of them.
"""
from dataclasses import dataclass, field
from numbers import Integral, Real
import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np
from pyscf.lib import logger

from ._population import host

__all__ = ['METHODS', 'CIM', 'Cluster', 'Job', 'Result', 'solve']

METHODS = ('mp2', 'ccsd', 'ccsd(t)', 'dlpno-mp2', 'dlpno-ccsd', 'dlpno-ccsd(t)')
_S_CUT = 1e-8               # linear dependence of the projected atomic orbitals


@dataclass
class Cluster:
    """Occupied orbitals ``orbitals``, those whose energy is taken from this
    cluster ``central``, and the atoms of the virtual and fitting functions."""
    central: np.ndarray
    orbitals: np.ndarray
    atoms: np.ndarray


@dataclass
class Job:
    """One cluster calculation, without references to other clusters.

    Canonical solvers: ``c`` holds the quasi-canonical occupied, then virtual
    orbitals with energies ``eps``, and u[i, p] expands the central orbitals.
    DLPNO: ``c`` holds the localized orbitals, ``central`` marks the central
    ones, and ``reference`` is (C, e, occupations, E_HF, options)."""
    method: str
    mol: object
    auxbasis: object
    gpu: bool
    c: np.ndarray
    nocc: int
    eps: np.ndarray = None
    u: np.ndarray = None
    ao_atoms: np.ndarray = None
    aux_atoms: np.ndarray = None
    central: np.ndarray = None
    reference: tuple = None
    conv_tol: float = 1e-8
    conv_tol_normt: float = 1e-6
    max_cycle: int = 60
    max_memory: float = 4000

    @property
    def cost(self):
        """Relative cost, used only to distribute the clusters."""
        if self.reference is not None:
            return float(self.nocc)
        o, v = self.nocc, self.c.shape[1]-self.nocc
        return float({'mp2': o*o*v*v*(o+v), 'ccsd': 10*o*o*v**4}.get(self.method, 3*o**3*v**4))


@dataclass
class Result:
    """Energies in hartree. ``parts``: mp2, ccsd and t of the clusters and
    the dipole energy of the pairs outside. ``cluster_energies`` lists the
    first three for each cluster, ``timings`` seconds."""
    method: str
    e_hf: float
    e_corr: float
    parts: dict
    clusters: list
    cluster_energies: list
    timings: dict = field(default_factory=dict)

    @property
    def e_tot(self):
        return self.e_hf+self.e_corr


# ------------------------------------------------------------ cluster solvers
def _restrict(mol, atoms):
    """The molecule with the basis functions of ``atoms`` only."""
    out = mol.copy()
    out._bas = mol._bas[np.isin(mol._bas[:, 0], atoms)]
    return out


def _fit(job, left, right):
    """(p, q, P) fitted factors of two orbital blocks."""
    from pyscf import df, lib
    aux = _restrict(df.make_auxmol(job.mol, job.auxbasis), job.aux_atoms)
    mol = _restrict(job.mol, job.ao_atoms)
    if job.gpu:
        from .dfmp2_grad import _RI
        ri = _RI(mol, aux)
        return ri.fit(ri.raw(left, right))[0]
    eri = df.incore.cholesky_eri(mol, auxmol=aux, max_memory=job.max_memory)
    b = np.empty((left.shape[1], right.shape[1], len(eri)))
    for p0, p1 in lib.prange(0, len(eri), max(1, int(2e8/max(1, 8*mol.nao**2)))):
        b[:, :, p0:p1] = (left.T @ lib.unpack_tril(eri[p0:p1]) @ right).transpose(1, 2, 0)
    return b


def _doubles_share(xp, ov, eps, u, t1=None, t2=None):
    """sum_jab t_ij^ab [2(ia|jb)-(ib|ja)] for the orbitals i = u. First-order
    doubles without ``t2``, otherwise t2 + t1 t1."""
    no, nv = ov.shape[:2]
    m, eo, ev = xp.zeros((no, no)), eps[:no], eps[no:]
    for j in range(no):
        k = (ov.reshape(no*nv, -1) @ ov[j].T).reshape(no, nv, nv)
        if t2 is None:
            t = k/(eo[:, None, None]+eo[j]-ev[:, None]-ev)
        else:
            t = t2[:, j]+t1[:, :, None]*t1[j]
        m += t.reshape(no, -1) @ (2*k-k.transpose(0, 2, 1)).reshape(no, -1).T
    return host(((u @ m)*u).sum(1))


def _ccsd(job, f):
    """Closed-shell CCSD amplitudes of the cluster."""
    from . import cc_triples as ct
    from .cc_family import _solve
    xp, no, gap = f.xp, f.nocc[0], f.gap(0)
    d2 = gap[:, None, :, None]+gap[None, :, None, :]

    class Amplitudes:
        """The vector layout for the shared DIIS driver."""
        def pack(self, t1, t2):
            return self.xp.concatenate((t1.ravel(), t2.ravel()))

        def unpack(self, x, t1, t2):
            return x[:t1.size].reshape(t1.shape), x[t1.size:].reshape(t2.shape)

    def step(t1, t2):
        r1, r2 = ct._ccsd_residual(f, ct._blocks(f, [t1]), t2, job.max_memory)
        return t1+r1/gap, t2+(r2+r2.transpose(1, 0, 3, 2))/d2

    def energy(t1, t2):
        return ct._singles_energy(f, [t1])+float((ov*ct._y(ov, t2)).sum())

    Amplitudes.xp = xp
    ov = f.B[0][:no, no:]
    nv = ov.shape[1]
    ct._need(xp, job.max_memory, 8.*(20*(no*nv)**2+2*no*nv**3), 'CCSD of a cluster')
    t2 = ct._outer(ov, ov).transpose(0, 2, 1, 3)/d2
    log = logger.new_logger(job.mol)
    _, conv, _, norm, t1, t2 = _solve(Amplitudes(), step, energy, xp.zeros((no, nv)), t2, job.conv_tol,
                                      job.conv_tol_normt, job.max_cycle, 8, log, 'CIM-CCSD')
    if not conv:
        raise RuntimeError(f'CCSD of a cluster did not converge (|dt| = {norm:.1e})')
    return t1, t2


def _permuted_sum(xp, w):
    """w[0][abc] + w[1][acb] + w[2][bac] + w[3][bca] + w[4][cab] + w[5][cba]
    for arrays [p, x, y, z]."""
    if xp is np:
        return sum(x.transpose(0, *(i+1 for i in order)) for x, order in zip(w, _GATHER))
    from .ccsd_t import _kernels
    n, nv = w[0].shape[:2]
    out = xp.empty_like(w[0])
    _kernels()[0](((out.size+255)//256,), (256,), (*w, out, np.int32(n), np.int32(nv)))
    return out


# transpose() orders that turn [acb], [bac], ... into [abc]
_GATHER = (0, 1, 2), (0, 2, 1), (1, 0, 2), (2, 0, 1), (1, 2, 0), (2, 1, 0)
_SPIN = (8, -4, -4, 2, 2, -4)


_KERNELS = {
    'spin': ('raw float64 v, int64 n', 'float64 z', """
            long long c = i % n, b = (i/n) % n, a = (i/(n*n)) % n, p = i/(n*n*n)*n*n*n;
            z = 8*v[p+(a*n+b)*n+c] - 4*(v[p+(a*n+c)*n+b] + v[p+(b*n+a)*n+c] + v[p+(c*n+b)*n+a])
                + 2*(v[p+(b*n+c)*n+a] + v[p+(c*n+a)*n+b]);"""),
    'divide': ('raw float64 e, raw float64 ev, int64 n', 'float64 w', """
            w /= e[i/(n*n*n)] - ev[(i/(n*n)) % n] - ev[(i/n) % n] - ev[i % n];""")}
_compiled = {}


def _kernel(xp, name):
    if name not in _compiled:
        _compiled[name] = xp.ElementwiseKernel(*_KERNELS[name], 'electrolites_cim_'+name)
    return _compiled[name]


def _spin_adapted(xp, v):
    """8 v[abc] - 4 (v[acb] + v[bac] + v[cba]) + 2 (v[bca] + v[cab])."""
    if xp is np:
        return sum(k*v.transpose(0, *(i+1 for i in order)) for k, order in zip(_SPIN, _GATHER))
    return _kernel(xp, 'spin')(v, v.shape[1], xp.empty_like(v))


def _divide(xp, w, e, ev):
    """w[p, a, b, c] /= e[p] - ev[a] - ev[b] - ev[c]."""
    if xp is np:
        w /= e[:, None, None, None]-(ev[:, None, None]+ev[:, None]+ev)
    else:
        _kernel(xp, 'divide')(e, ev, len(ev), w)


def _triples_share(job, f, t1, t2, u):
    """The (T) energy with one of the three occupied indices in u.

    For each j >= k, W and V hold all p: M[p, q] = sum W_pjk Z_qjk/D_pjk and
    E_i = sum_pq u_ip u_iq M[p, q], where sum_p M[p, p] is the usual energy."""
    from .cc_triples import _need, _outer
    xp, b, no = f.xp, f.B[0], f.nocc[0]
    ov, nv = b[:no, no:], b.shape[0]-no
    _need(xp, job.max_memory, 8.*(11*no*nv**3+2*(no*nv)**2), 'Triples of a cluster')
    ovvv, ovov = _outer(ov, b[no:, no:]), _outer(ov, ov)
    ovoo = xp.ascontiguousarray(_outer(ov, b[:no, :no]).transpose(0, 2, 1, 3))  # [i, j, a, l]
    t2s = xp.ascontiguousarray(t2.transpose(1, 0, 2, 3)).reshape(no, no, nv*nv)
    eo, ev = f.eps[0][:no], f.eps[0][no:]
    m, shape = xp.zeros((no, no)), (no, nv, nv, nv)

    def terms(j, k):
        """sum_d (qa|bd) t_rs^cd - sum_l (qa|sl) t_lr^bc for the orders
        (p, j, k), (j, p, k) and (j, k, p) of the occupied indices."""
        x = (ovvv.reshape(-1, nv) @ t2[k, j].T).reshape(shape)
        x -= (ovoo[:, j].reshape(no*nv, no) @ t2s[k]).reshape(shape)
        y = xp.matmul(ovvv[j].reshape(nv*nv, nv), t2[k].transpose(0, 2, 1)).reshape(shape)
        y -= xp.matmul(ovoo[j], t2s[k]).reshape(shape)
        z = xp.matmul(ovvv[j].reshape(nv*nv, nv), t2[:, k].transpose(0, 2, 1)).reshape(shape)
        z -= xp.matmul(ovoo[j, k], t2s).reshape(shape)
        return x, y, z

    for j in range(no):
        for k in range(j+1):
            one = terms(j, k)
            two = one if j == k else terms(k, j)
            w = _permuted_sum(xp, (one[0], two[0], one[1], one[2], two[1], two[2]))
            one = two = None
            v = w+t1[:, :, None, None]*ovov[j, :, k]
            v += t1[j][:, None]*ovov[:, :, k][:, :, None, :]
            v += t1[k]*ovov[:, :, j][:, :, :, None]
            _divide(xp, w, eo+eo[j]+eo[k], ev)
            z = _spin_adapted(xp, v)
            m += (1 if j == k else 2)/6*(w.reshape(no, -1) @ z.reshape(no, -1).T)
    return host(((u @ m)*u).sum(1))


def _solve_canonical(job):
    xp = np
    if job.gpu:
        import cupy as xp
    c, eps, u = (xp.asarray(x) for x in (job.c, job.eps, job.u))
    no = job.nocc
    if job.method == 'mp2':
        return {'mp2': _doubles_share(xp, _fit(job, c[:, :no], c[:, no:]), eps, u)}
    from .cc_triples import Factors
    f = Factors([eps], [xp.ascontiguousarray(_fit(job, c, c))], [no])
    ov = f.B[0][:no, no:]
    t1, t2 = _ccsd(job, f)
    out = {'mp2': _doubles_share(xp, ov, eps, u), 'ccsd': _doubles_share(xp, ov, eps, u, t1, t2)}
    if job.method == 'ccsd(t)':
        out['t'] = _triples_share(job, f, t1, t2, u)
    return out


def _solve_dlpno(job):
    """DLPNO on the localized orbitals of the cluster. Pairs count half per
    central orbital and triples one third."""
    from pyscf import scf
    from .dlpno.fragments import OrbitalPlan
    coeff, e, occ, e_hf, options = job.reference
    mf = scf.RHF(job.mol)
    mf.mo_coeff, mf.mo_energy, mf.mo_occ, mf.e_tot, mf.converged = coeff, e, occ, e_hf, True
    s = mf.get_ovlp()
    sc = s @ coeff
    fock = (sc*e) @ sc.T
    mf.get_fock = lambda *args, **kwargs: fock
    if job.gpu:
        from .dlpno.rhf import DLPNO as Solver
    else:
        from .dlpno.reference_cpu import CPUDLPNO as Solver
    options = dict(options)
    if job.method != 'dlpno-ccsd(t)':
        options['triples'] = None
    solver = Solver(mf, auxbasis=job.auxbasis, c_lmo=job.c, verbose=0, **options)
    solver.fragment_plan = plan = OrbitalPlan(job.mol.natm, solver.opt, job.central)
    if job.method == 'dlpno-mp2':
        solver.stop_after = 'mp2'
    solver.kernel()
    out = {job.method.split('-')[1].replace('(t)', ''):
           np.array([sum(x[1, 1]+.5*x[0, 1] for x in plan.pair_terms.values())])}
    if job.method == 'dlpno-ccsd(t)':
        out['t'] = np.array([sum(sum(k)*x/3 for d in plan.triple_terms.values()
                                 for k, x in d.items())])
    return out


def solve(job):
    """Energies {'mp2', 'ccsd', 't'} of the central orbitals of one cluster,
    one number per orbital, or one in total for DLPNO."""
    if job.reference is not None:
        return _solve_dlpno(job)
    if not job.gpu:
        return _solve_canonical(job)
    import gpu4pyscf  # noqa: F401 (its import sets the allocator)
    from .dlpno.devmem import pooled
    with pooled():          # GPU4PySCF returns large arrays to the driver at once
        return _solve_canonical(job)


# ------------------------------------------------------------------ parallel
def _distribute(costs, n):
    """Longest job first, to the least loaded worker."""
    load, out = np.zeros(n), [[] for _ in range(n)]
    for k in np.argsort(-np.asarray(costs), kind='stable'):
        w = int(load.argmin())
        load[w] += costs[k]
        out[w].append(int(k))
    return [x for x in out if x]


def _run_workers(jobs, workers, gpu):
    """One Python process per worker. A GPU worker sees one device."""
    lists = _distribute([j.cost for j in jobs], len(workers))
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    visible = visible.split(',') if visible else None
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out, procs = [None]*len(jobs), []
    with tempfile.TemporaryDirectory(prefix='cim-') as tmp:
        try:
            for w, (device, index) in enumerate(zip(workers, lists)):
                env = dict(os.environ)
                env['PYTHONPATH'] = os.pathsep.join(filter(None, (root, env.get('PYTHONPATH'))))
                if gpu:
                    env['CUDA_VISIBLE_DEVICES'] = visible[device] if visible else str(device)
                name = [os.path.join(tmp, f'{x}{w}.pkl') for x in ('jobs', 'energies')]
                with open(name[0], 'wb') as f:
                    pickle.dump([jobs[k] for k in index], f)
                p = subprocess.Popen([sys.executable, '-m', 'electrolites.cim', *name], env=env)
                procs.append((p, index, name[1]))
            for p, index, name in procs:
                if p.wait():
                    raise RuntimeError(f'a CIM worker failed with exit code {p.returncode}')
                with open(name, 'rb') as f:
                    for k, x in zip(index, pickle.load(f)):
                        out[k] = x
        finally:
            for p, *_ in procs:
                if p.poll() is None:
                    p.terminate()
                    p.wait()
    return out


def _main(source, target):
    # Run the importable module, which owns the pickled classes.
    from electrolites.cim import solve as run
    with open(source, 'rb') as f:
        jobs = pickle.load(f)
    with open(target, 'wb') as f:
        pickle.dump([run(j) for j in jobs], f)


# -------------------------------------------------------------------- driver
def _positive(x, name):
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x < 0:
        raise ValueError(f'{name} must be a finite number that is not negative')
    return float(x)


class CIM:
    """CIM energies on a converged RHF. A GPU4PySCF reference selects the GPU.

    method             one of ``METHODS``.
    threshold          the cluster of orbital i holds the orbitals j with a
                       differential overlap DOI_ij above it. 0 takes all.
    virtual_threshold  an atom belongs to the cluster if one of its projected
                       atomic orbitals has a DOI above this value with one of
                       the occupied orbitals. At most 0.1. Default
                       min(0.03, 30*threshold). Not used by DLPNO, which has
                       its own domains.
    frozen             number of frozen core orbitals. Default: chemical core.
    auxbasis           fitting basis of the correlation integrals. Default:
                       the MP2-fitting set of PySCF.
    c_lmo              localized active occupied orbitals to use instead of
                       Foster-Boys orbitals.
    ao_cut             the integrals of a cluster leave out atoms on which all
                       its orbital coefficients are below this value.
    merge              join clusters contained in another one.
    pno, triples, dlpno_options
                       arguments of the DLPNO solver.
    """

    conv_tol = 1e-8         # CCSD of the clusters
    conv_tol_normt = 1e-6
    max_cycle = 60
    doi_grid = (25, 50)     # radial and angular points per atom

    def __init__(self, mf, method='mp2', *, threshold=1e-3, virtual_threshold=None, frozen=None,
                 auxbasis=None, c_lmo=None, ao_cut=1e-4, merge=True, pno='normal', triples='t0',
                 dlpno_options=None):
        method = str(method).lower().replace(' ', '')
        if method not in METHODS:
            raise ValueError(f'method must be one of {METHODS}')
        if triples not in ('t0', 't1'):
            raise ValueError("triples must be 't0' or 't1'")
        self.mf, self.method = mf, method
        self.threshold = _positive(threshold, 'threshold')
        if virtual_threshold is None:
            virtual_threshold = min(.03, 30*self.threshold)
        self.virtual_threshold = _positive(virtual_threshold, 'virtual_threshold')
        if self.virtual_threshold > .1:
            raise ValueError('virtual_threshold above 0.1 drops the atoms of the orbitals')
        if self.threshold > 3e-3:
            logger.new_logger(mf).warn('CIM: above threshold = 3e-3 neighbouring bonds are '
                                       'treated by the dipole approximation')
        self.ao_cut, self.merge = _positive(ao_cut, 'ao_cut'), bool(merge)
        self.frozen, self.auxbasis, self.c_lmo = frozen, auxbasis, c_lmo
        self.dlpno = method.startswith('dlpno')
        if dlpno_options and not self.dlpno:
            raise ValueError('dlpno_options need a DLPNO method')
        self.dlpno_options = dict(dlpno_options or {}, pno=pno, triples=triples)
        self.clusters = None

    # --- orbitals and clusters
    def build(self):
        """Localized orbitals, overlaps, dipole energies and the clusters."""
        from pyscf import df
        from .cc_family import _reference
        from .dlpno import setup as su
        mf, mol = self.mf, self.mf.mol
        core = su.count_frozen_core(mol)
        n = core if self.frozen is None else self.frozen
        if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
            raise ValueError('frozen must be the number of frozen core orbitals')
        if self.dlpno and n not in (0, core):
            raise ValueError(f'DLPNO clusters need frozen = 0 or the chemical core, {core}')
        if not mf.istype('RHF') or mol.spin:
            raise NotImplementedError('CIM: closed-shell RHF references only')
        xp, c, eps, (nocc, _), restricted = _reference(mf, 0)
        if not restricted:
            raise NotImplementedError('CIM: closed-shell RHF references only')
        if n >= nocc:
            raise ValueError('no correlated electrons left')
        self.gpu = xp is not np
        c, eps = host(c[0]), host(eps[0])
        self.ncore, self.nocc, self.mo_coeff, self.mo_energy = int(n), nocc, c, eps
        self.aux = self.auxbasis or df.make_auxbasis(mol, mp2fit=True)
        s = host(mf.get_ovlp())
        sc = s @ c
        fock = (sc*eps) @ sc.T
        self.orb = orb = su.Orbitals(mol, s, fock, c, nocc, self.ncore, c_lmo=self._localized(s))
        ao = mol.aoslice_by_atom()[:, 2:]
        self.ao_atom = np.repeat(np.arange(mol.natm), ao[:, 1]-ao[:, 0])
        atom_ao = [np.arange(*x) for x in ao]
        if self.gpu:
            from .dlpno.setup import compute_doi, dipole_pair_energies
        else:
            from .dlpno.reference_cpu import compute_doi, dipole_pair_energies
        self.doi, self.doi_virtual, _ = compute_doi(mol, orb.C_lmo, orb.C_pao, self.doi_grid,
                                                    need_uv=False)
        self.dipole = dipole_pair_energies(orb, self.doi_virtual, 3e-2, _S_CUT,
                                           self.ao_atom, atom_ao)[0]
        self.clusters = self._clusters()
        return self

    def _localized(self, s):
        c = self.mo_coeff[:, self.ncore:self.nocc]
        if self.c_lmo is None:
            from ._localize import _joint_diagonalize
            mol = self.mf.mol
            with mol.with_common_orig(mol.atom_coords().mean(axis=0)):
                r = c.T @ mol.intor_symmetric('int1e_r', comp=3) @ c
            return c @ _joint_diagonalize(r, 1e-14, 500, 'Foster-Boys')
        x = np.asarray(host(self.c_lmo), dtype=float)
        if x.shape != c.shape or abs(x.T @ s @ x-np.eye(c.shape[1])).max() > 1e-8 or (
                abs(c @ (c.T @ s @ x)-x).max() > 1e-7):
            raise ValueError('c_lmo must be an orthonormal basis of the active occupied space')
        return x

    def _clusters(self):
        n = len(self.doi)
        near = (self.doi > self.threshold) | (self.threshold == 0) | np.eye(n, dtype=bool)
        size, home = near.sum(1), np.arange(n)
        if self.merge:
            inside = near.astype(int) @ near.T == size[:, None]     # near[i] within near[j]
            for i in range(n):
                # The smallest cluster that contains it, among those that are
                # not contained in a larger one.
                j = np.flatnonzero(inside[i])
                top = [k for k in j if not (inside[k] & (size > size[k])).any()]
                home[i] = min(top, key=lambda k: (size[k], np.flatnonzero(near[k]).tolist(), k))
        atom = np.zeros((n, self.mf.mol.natm))
        np.maximum.at(atom.T, self.ao_atom, self.doi_virtual.T)
        atom = (atom > self.virtual_threshold) | (self.virtual_threshold == 0)
        out = []
        for j in np.unique(home):
            orbitals = np.flatnonzero(near[j])
            out.append(Cluster(np.flatnonzero(home == j), orbitals,
                               np.flatnonzero(atom[orbitals].any(0))))
        return out

    # --- jobs
    def jobs(self):
        """Independent calculations, one per cluster."""
        if self.clusters is None:
            self.build()
        return [self._job(x) for x in self.clusters]

    def _job(self, x):
        from .dlpno.setup import orthocanonicalize
        mf, orb, central = self.mf, self.orb, np.isin(x.orbitals, x.central)
        common = dict(method=self.method, mol=mf.mol, auxbasis=self.aux, gpu=self.gpu,
                      nocc=len(x.orbitals), conv_tol=self.conv_tol, max_cycle=self.max_cycle,
                      conv_tol_normt=self.conv_tol_normt, max_memory=mf.max_memory)
        if self.dlpno:
            occ = np.where(np.arange(self.mo_coeff.shape[1]) < self.nocc, 2., 0.)
            options = dict(self.dlpno_options, frozen_core=self.ncore > 0)
            return Job(c=orb.C_lmo[:, x.orbitals], central=central, **common,
                       reference=(self.mo_coeff, self.mo_energy, occ, float(mf.e_tot), options))
        eo, u = np.linalg.eigh(orb.F_lmo[np.ix_(x.orbitals, x.orbitals)])
        pao = np.flatnonzero(np.isin(self.ao_atom, x.atoms))
        if not len(pao):
            raise ValueError('a cluster has no virtual orbitals: lower virtual_threshold')
        if len(pao) == len(self.ao_atom):       # the complete virtual space
            v, ev = self.mo_coeff[:, self.nocc:], self.mo_energy[self.nocc:]
        else:
            ix = np.ix_(pao, pao)
            v, ev = orthocanonicalize(orb.S_pao[ix], orb.F_pao[ix], _S_CUT)
            v = orb.C_pao[:, pao] @ v
        c = np.hstack((orb.C_lmo[:, x.orbitals] @ u, v))
        atoms = np.unique(self.ao_atom[abs(c).max(1) >= self.ao_cut])
        return Job(c=c[np.isin(self.ao_atom, atoms)], eps=np.concatenate((eo, ev)), u=u[central],
                   ao_atoms=atoms, aux_atoms=x.atoms, **common)

    def outside(self):
        """Dipole energy of the pairs that no cluster describes. Each cluster
        misses half of the pairs (i, j) of its central orbitals i with
        orbitals j outside. ``dipole[i, j]`` is the energy of the whole pair."""
        return .5*float(sum(np.delete(self.dipole[x.central], x.orbitals, axis=1).sum()
                         for x in self.clusters))

    def kernel(self, workers=None):
        """``workers``: None runs the clusters one after the other here. A list
        of device numbers starts one process per GPU. For a host reference,
        a number starts that many processes."""
        if self.clusters is None:
            self.build()
        if workers is not None:
            if not self.gpu and isinstance(workers, Integral) and not isinstance(workers, bool):
                workers = range(workers)
            elif not self.gpu or isinstance(workers, (Integral, str)):
                raise ValueError('workers: device numbers on the GPU, a number of processes on '
                                 'the host')
            workers = list(workers)
            if not workers:
                raise ValueError('no workers')
        t0 = time.perf_counter()
        if workers is None:
            energies, seconds = [], []
            for x in self.clusters:
                t = time.perf_counter()
                energies.append(solve(self._job(x)))
                seconds.append(time.perf_counter()-t)
        else:
            energies, seconds = _run_workers(self.jobs(), workers, self.gpu), None
        total = time.perf_counter()-t0
        energies = [{k: float(v.sum()) for k, v in e.items()} for e in energies]
        parts = {k: sum(e[k] for e in energies) for k in energies[0]}
        parts['dipole'] = self.outside()
        e = parts['dipole']+parts.get('ccsd', parts.get('mp2'))+parts.get('t', 0.)
        r = Result(self.method, float(self.mf.e_tot), e, parts, self.clusters, energies,
                   {'clusters': total, 'each': seconds})
        logger.new_logger(self.mf).note('CIM-%s  E_corr = %.10f  %d clusters', self.method.upper(),
                                        e, len(self.clusters))
        return r


if __name__ == '__main__':
    _main(*sys.argv[1:])
