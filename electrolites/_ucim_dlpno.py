"""UHF-specific pair spaces for spin-orbital CIM.

A cluster restricts the *correlated holes*, never the occupied projector.
All arrays passed to and from a worker are on the host.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real

import numpy as np
from pyscf.scf.uhf import UHF

from .dlpno_ump2 import DLPNO_UMP2, make_options


@dataclass
class Reference:
    coeff: tuple
    energy: tuple
    nocc: tuple
    e_hf: float
    options: dict
    overlaps: tuple


@dataclass
class LocalCluster:
    """Ordered shares for all holes of one cluster, including its environment.

    `ranks` and `sizes` use local keys (s,t,i,j), where i and j are
    indexed separately within each spin. Sizes count nonredundant left
    PAOs, right PAOs, and fitting functions. No pair amplitudes are saved.
    """
    components: dict
    ranks: dict
    sizes: dict
    distant: tuple
    iterations: int
    residual: float
    gpu_stats: dict
    cc_iterations: int = 0
    cc_residual: float = 0.


def options(method, pno, overrides, gpu_memory):
    if pno is not None and not isinstance(pno, str):
        raise ValueError('pno must name a DLPNO-UMP2 accuracy level')
    if overrides is not None and not isinstance(overrides, Mapping):
        raise ValueError('dlpno_options must be a mapping')
    opts = dict(overrides or {})
    if method != 'dlpno-ump2':
        # The whole cluster uses one metric and all occupied couplings.
        # The first-order and nonlinear problems use the same projection.
        if (opts.setdefault('T_CUT_MKN', 0.) != 0. or opts.setdefault('F_CUT', 0.) != 0.
                or 'FIT_POPULATION' in opts):
            raise ValueError('PNO-UCCSD requires complete fitting and unscreened occupied couplings')
    if 'pno' in opts or 'T_CUT_PNO_CORE_SCALE' in opts:
        raise ValueError('set pno directly, UCIM has no separate correlated-core PNO scaling')
    if gpu_memory is not None and (isinstance(gpu_memory, bool) or not isinstance(gpu_memory, Real)
                                   or not np.isfinite(gpu_memory) or gpu_memory <= 0):
        raise ValueError('gpu_memory must be a positive number of MiB')
    return dict(make_options('normal' if pno is None else pno, **opts), gpu_memory=gpu_memory)


class _ClusterMP2(DLPNO_UMP2):
    """Use parent LMO labels in a proper subset of its occupied space."""

    def _domain_overlaps(self):
        # Both spin PAO sets belong to the parent. Keep both sets of
        # columns, including overlaps of a hole with opposite-spin PAOs.
        return self.cluster_overlaps

    def _localize(self, s):
        active = self.cluster_lmo[s]
        occ = self.mf.mo_coeff[s, :, :self.nocc[s]]
        u = occ.T @ self.s @ active
        if (not np.allclose(u.T @ u, np.eye(u.shape[1]), rtol=0., atol=1e-8)
                or not np.allclose(occ @ u, active, rtol=0., atol=1e-7)):
            raise ValueError('cluster LMOs must be an orthonormal subset of the parent occupied space')
        self.localization_info.append([])
        return active


def _mp2(job):
    # The parent already checked stationarity and diagonalized both diagonal
    # blocks of each actual Fock matrix. Rebuilding from those eigenpairs
    # preserves, e.g., density-fitted SCF and external one-body potentials.
    ref = job.local
    mf = UHF(job.mol)
    mf.max_memory = job.max_memory
    mf.mo_coeff, mf.mo_energy = np.asarray(ref.coeff), np.asarray(ref.energy)
    mf.mo_occ = (np.arange(job.mol.nao) < np.asarray(ref.nocc)[:, None]).astype(float)
    mf.e_tot, mf.converged = ref.e_hf, True
    sc = mf.get_ovlp() @ mf.mo_coeff
    fock = (sc * mf.mo_energy[:, None, :]) @ sc.transpose(0, 2, 1)
    mf.get_fock = lambda *args, **kwargs: fock
    # UCIM already removed the requested number of core holes independently
    # in each spin. Integer zero prevents a second, chemical core partition.
    mp = _ClusterMP2(mf, frozen_core=0, auxbasis=job.auxbasis,
                     backend='gpu' if job.gpu else 'cpu', **ref.options)
    mp.cluster_lmo = [c[:, :n] @ u.T for c, n, u in zip(job.c, job.nocc, job.rotation)]
    mp.cluster_overlaps = ref.overlaps
    mp.kernel()
    return mp


def _ledger(mp):
    na, nb = (o.n for o in mp.orb)
    shape = (na+nb,)*2
    mats = {k: np.zeros(shape) for k in ('iterated', 'pno_trunc', 'inner_dipole')}
    sel = mp.selection
    sizes, ranks = {}, {}

    def assign(name, key, value):
        s, t, i, j = key
        a, b = s*na+i, t*na+j
        mats[name][a, b] = mats[name][b, a] = .5*value

    for p, (key, pair) in enumerate(zip(sel.pairs, mp.pair, strict=True)):
        sizes[key] = (len(sel.columns.dl[p]), len(sel.columns.dr[p]), len(sel.aux[p]))
        ranks[key] = pair.t.shape
        weight = .5 if key[0] == key[1] else 1.
        assign('iterated', key, weight*np.sum(pair.k*pair.t))
        assign('pno_trunc', key, pair.trunc)
    for key in sel.distant:
        assign('inner_dipole', key, mp.distant_energies[key])
    for name, quantity in zip(mats, ('pairs', 'pno_trunc', 'dipole'), strict=True):
        if not np.isclose(mats[name].sum(), mp.e[quantity], rtol=1e-10, atol=1e-12):
            raise RuntimeError(f'UCIM failed to recover DLPNO-UMP2 {quantity}')
    return LocalCluster(mats, ranks, sizes, tuple(sel.distant), getattr(mp, 'iterations', 0),
                        getattr(mp, 'residual', 0.), mp.gpu_stats.copy())


def solve(job, xp):
    """Return only the central rows to CIM, keeping a separate cluster ledger."""
    mp = _mp2(job)
    ledger = _ledger(mp)
    p = sum(ledger.components.values())
    pick = job.central
    out = dict(local=ledger, mp2=p[pick].sum(axis=1))
    if job.method != 'dlpno-ump2':
        from ._ucim_pno_cc import amplitudes
        from .ucim import _integrals, _pairs
        projected = np.zeros_like(p)
        do_t = job.method == 'pno-uccsd(t)'
        if do_t:
            trip = np.zeros((len(p), 4))
        if mp.pair:
            # The MP2 residual buffers and its three-center transform do
            # not enter CC. Only its PNO frames and amplitudes are needed.
            mp.qia = mp.overlap = mp.metric = mp._padded = None
            ov, b = _integrals(job, xp)
            e, t1, t2, ledger.cc_iterations, ledger.cc_residual = amplitudes(job, xp, b, mp)
            projected = _pairs(xp, job, ov, t1, t2)
            if not np.isclose(projected.sum(), e, atol=1.e-11, rtol=1.e-10):
                raise RuntimeError('projected UCCSD pairs do not reconstruct the cluster energy')
            if do_t:
                # The projected amplitudes have been expanded into the
                # quasi-canonical cluster frame. No additional TNO cut.
                from ._ucim_cc import triples
                trip = triples(job, xp, b, t1, t2)
        if do_t:
            out.update(t=trip[pick].sum(axis=1), triples=trip[pick])
        del ledger.components['iterated']
        ledger.components['projected_ccsd'] = projected
        p = sum(ledger.components.values())
        out['ccsd'] = p[pick].sum(axis=1)
    if not np.isfinite(p).all():
        raise FloatingPointError('nonfinite UCIM local cluster energy')
    out['pairs'] = p[pick]
    if job.environment is not None:
        i, j = job.environment
        out['environment'] = p[i, j]+p[j, i]
    return out


def components(model, result):
    """Apply the same central and multiplicity rules to each component."""
    out = {k: np.zeros_like(result.pairs) for k in result.local_clusters[0].components}
    for x, local in zip(result.clusters, result.local_clusters, strict=True):
        nodes = x.orbitals
        pick = np.isin(nodes, x.central)
        env = model._environment(x)
        for name, block in local.components.items():
            out[name][np.ix_(x.central, nodes)] = block[pick]
            if env is not None:
                for i, j in zip(*env, strict=True):
                    a, b = nodes[i], nodes[j]
                    count = result.outside_pairs[a, b][1]
                    v = .5*len(x.central)*(block[i, j]+block[j, i])/count
                    out[name][a, b] += v
                    out[name][b, a] += v
    out['outer_dipole'] = .5*model.dipole
    if not np.allclose(sum(out.values()), result.pairs, rtol=1e-11, atol=1e-12):
        raise RuntimeError('UCIM local pair components do not reconstruct the energy')
    return out
