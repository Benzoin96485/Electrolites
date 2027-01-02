"""Fully internally contracted NEVPT2 (Angeli, Cimiraglia, Evangelisti,
Leininger, Malrieu 2001; Angeli, Cimiraglia, Malrieu 2002: the
'partially contracted' PC-NEVPT2, ORCA's FIC-NEVPT2) on the GPU, and
SC-NEVPT2 from the same blocks (docs/MRPT2_PLAN.md stage R1).

It shares everything but H0 with ``caspt2_gpu``: the first-order space
E_pq E_rs |0> in the classes A-H, the right-hand side, the sub-cases,
linear-dependence removal and the model-space evaluation of the
within-class matrices.  H0 is Dyall's,

    H_D = sum_{ij in core} f_ij E_ij + sum_{ab in virt} f_ab E_ab + H_act,

H_act the CAS Hamiltonian (core-dressed one-electron integrals, active
ERIs), which has no inter-class blocks: each sub-case is solved by one
division in its eigenbasis.  With canonical core and virtual orbitals,
<P|H_D - E0|Q> = <P|H_act|Q> - eH <P|Q> + Delta <P|Q>, eH = <c|H_act|c>.

``mrpt2_sym.dyall_terms`` reduces <P|H_act|Q> to active strings
<E H E>, <E H E E> (``caspt2_gpu.dyall_strings``: vectors H T_pq) and,
for the 4-E ERI terms of classes A and C, <E E Y> with Y_fx = sum_y
E_xy W_fy, W_fy = sum (wz|fy) E_wz (``mrpt2_sym.fold_g4``; the pairs
that would fold to Z_fx = sum_y E_yx W_fy are transposed first) -- no
4-RDM.

SC-NEVPT2 (strongly contracted) is the same sub-cases with one function
per external index set, the projection of H|0> onto them:
E2 = -sum_e N_e^2 / sum_k (b_k + Delta_e) v_ek^2, N_e = sum_k v_ek^2
(v the right-hand side in the orthonormal eigenbasis).  The projection
needs (nearly) the full range of the metric -- SC codes (PySCF, ORCA)
never invert it -- so SC uses its own eigenbasis with ``sc_thresh``
(1e-10, raw metric): with FIC's 1e-6, the F class of H4's second state
is 1e-7 Eh off ORCA's SC-NEVPT2, with 1e-8-1e-10 it agrees to 1e-8.
"""
import functools
import time

import numpy as np
from pyscf.lib import logger

from electrolites import mrpt2_sym as M
from electrolites import caspt2_gpu as C
from electrolites.caspt2_gpu import CLASSES, ORCA_NAMES


@functools.lru_cache(maxsize=None)
def _dyall_terms(P, Q):
    return M.dyall_terms(P, Q)


class FICNEVPT2(C.CASPT2):
    """FIC-NEVPT2 (and SC-NEVPT2) on a CASSCF/CASCI reference (PySCF or
    ``casscf_gpu``).

    Attributes as ``caspt2_gpu.CASPT2`` (nfrozen, root, metric, thresh,
    spin_project, density_fit). No level shifts. Set ``backend='cpu'`` for
    small active spaces with host integrals. The host contractions require
    neither CuPy nor a CUDA device. The default is ``backend='gpu'``. ``sc_thresh``: the
    eigenvalue threshold (raw metric) of the SC projection.  After
    ``kernel``: e_corr, e_tot, e_class (FIC) and e_corr_sc, e_tot_sc,
    e_class_sc.

    core_orbitals='fixed' freezes the first nfrozen input orbitals.
    With 'state', select the lowest nfrozen eigenvectors of this root's
    entire inactive Fock block. frozen_gap reports the boundary gap in
    Eh or None if no selection was needed. Requires a full CAS vector.
    """

    def __init__(self, mc, nfrozen=0, root=0, density_fit=None,
                 auxbasis=None, *, backend='gpu', core_orbitals='fixed'):
        C.CASPT2.__init__(self, mc, nfrozen, root, density_fit, auxbasis)
        self.backend = backend
        self.core_orbitals = core_orbitals
        self.frozen_gap = None
        self.coupled = False
        self.sc_thresh = 1e-10
        self.e_corr_sc = None
        self.e_class_sc = None

    def _transition_settings(self):
        return super()._transition_settings() + (self.core_orbitals,)

    def canonicalize(self, mo, ci):
        """Keep the input frozen subspace or select it before freezing."""
        self.frozen_gap = None
        first = self.nfrozen
        if self.core_orbitals == 'state':
            if type(self) is not FICNEVPT2 or self.fock_dm_ao is not None:
                raise ValueError("core_orbitals='state' requires full CAS vectors "
                                 "and the state-specific Fock density")
            if 0 < first < self.mc.ncore:
                first = 0
        elif self.core_orbitals != 'fixed':
            raise ValueError("core_orbitals must be 'fixed' or 'state'")
        return self._canonicalize(mo, ci, first)

    def _strings(self, ci, n, nelec):
        h, g, _ = self._active_hamiltonian(ci)
        fn = C.host_dyall_strings if self.xp is np else C.dyall_strings
        st, eh = fn(ci, h, g, n, nelec)
        self._hact, self._gact, self._eh = h, g, eh
        return st

    def _model_blocks(self, cls):
        data = C._model_data(cls, self.mc.ncas, self._data.strings,
                             h_act=self._hact, g_act=self._gact,
                             eh=self._eh, xp=self.xp)
        return C._model_blocks(cls, data, _dyall_terms, self._eh)

    # ------------------------------------------------ the H class by blocks
    def _h_blocks(self, datas=()):
        """(a0, a1, v_H, [transition v_H]) per block of first virtuals."""
        for a0, a1 in self._h_ranges:
            yield (a0, a1, self._h_rhs(a0, a1),
                   [self._h_rhs(a0, a1, d) for d in datas])

    def _h_block_terms(self, a0, a1, v, ve, sc=None):
        """One H block: FIC E2, SC E2, FIC |x|^2 and, for transition
        right-hand sides ``ve``, sum (W^T ve) . x (FIC; ``sc``: the SC
        functions' sum_e (sum_k ve_k v_k) (-N_e / sum_k D_k v_k^2))."""
        xp = self.xp
        hb, hs = self._subs.h, self._subs_sc.h
        masks = hb.masks(a0, a1)
        cv = hb.coords(v, masks)
        u = [-c / d for c, d in zip(cv, hb.energies(a0, a1, masks))]
        ef = sum(float(xp.sum(c * x)) for c, x in zip(cv, u))
        nn = sum(float(xp.sum(x * x)) for x in u)
        cs = hs.coords(v, masks)
        ds = hs.energies(a0, a1, masks)
        nrm = cs[0] ** 2 + cs[1] ** 2
        den = ds[0] * cs[0] ** 2 + ds[1] * cs[1] ** 2
        ok = nrm > 1e-30
        fac = xp.where(ok, -nrm / xp.where(ok, den, 1.), 0.)
        es = float(xp.sum(fac * nrm))
        dots = []
        for w in ve:
            if sc:
                ca = hs.coords(w, masks)
                dots.append(float(xp.sum((ca[0] * cs[0] + ca[1] * cs[1])
                                         * fac)))
            else:
                ca = hb.coords(w, masks)
                dots.append(sum(float(xp.sum(a * x)) for a, x in zip(ca, u)))
        return ef, es, nn, dots

    def h_transition(self, datas, sc=False):
        """With the H class in blocks: its part of the QD-NEVPT2
        coupling for transition data of each state I (FIC, or SC)."""
        out = np.zeros(len(datas))
        for a0, a1, v, ve in self._h_blocks(datas):
            out += self._h_block_terms(a0, a1, v, ve, sc)[3]
        return out

    @C._pooled
    def kernel(self, mo_coeff=None, ci=None):
        self.converged = False
        if self.shift or self.imag_shift or self.ipea:
            raise ValueError('NEVPT2 has no level shifts')
        log = logger.new_logger(self)
        xp = self.xp
        t0 = time.perf_counter()
        tm = self.timing
        self._prepare(mo_coeff, ci, log)
        t1 = time.perf_counter()
        subs = self._subs = self._subspaces()
        subs_sc = self._subs_sc = self._subspaces(
            (self.sc_thresh, False, 0.))
        tm['metric'] = time.perf_counter() - t1

        t1 = time.perf_counter()
        e_fic = {cls: 0. for cls in CLASSES}
        e_sc = {cls: 0. for cls in CLASSES}
        x = []
        self._vt = []
        for s in subs:
            v = s.W.T @ self._gather(self._V, s)        # (rank, n_ext)
            self._vt.append(v)
            c = -v / s.D
            x.append(c)
            e_fic[s.cls] += float(xp.sum(v * c))
        self._vt_sc = []
        for s in subs_sc:
            v = s.W.T @ self._gather(self._V, s)
            self._vt_sc.append(v)
            nrm = xp.sum(v * v, axis=0)
            den = xp.sum(s.D * v * v, axis=0)
            ok = nrm > 1e-30
            e_sc[s.cls] -= float(xp.sum(nrm[ok] ** 2 / den[ok]))
        norm_h = 0.
        if subs.h is not None:
            e_fic['H'] = e_sc['H'] = 0.
            for blk in self._h_blocks():
                ef, es, nn, _ = self._h_block_terms(*blk)
                e_fic['H'] += ef
                e_sc['H'] += es
                norm_h += nn
        tm['solve'] = time.perf_counter() - t1
        self.amplitudes = x
        if type(self) is FICNEVPT2:
            self._transition_input = self._transition_settings()
        self.e_class = e_fic
        self.e_class_sc = e_sc
        self.e_corr = sum(e_fic.values())
        self.e_corr_sc = sum(e_sc.values())
        self.e_tot = self.e_ref + self.e_corr
        self.e_tot_sc = self.e_ref + self.e_corr_sc
        self.norm = float(sum(xp.sum(a * a) for a in x)) + norm_h
        self.converged = bool(np.isfinite([self.e_tot, self.e_tot_sc, self.norm]).all())
        tm['total'] = time.perf_counter() - t0
        for cls in CLASSES:
            log.info('  class %s (%-7s) FIC E2 = %.12f  SC E2 = %.12f',
                     cls, ORCA_NAMES[cls], e_fic[cls], e_sc[cls])
        log.note('FIC-NEVPT2 E2 = %.12f  E = %.12f  (reference weight '
                 '%.6f)', self.e_corr, self.e_tot, 1 / (1 + self.norm))
        log.note('SC-NEVPT2  E2 = %.12f  E = %.12f', self.e_corr_sc,
                 self.e_tot_sc)
        log.info('FIC-NEVPT2 timings: %s',
                 ' '.join('%s %.2f s' % kv for kv in tm.items()))
        return self.e_corr
