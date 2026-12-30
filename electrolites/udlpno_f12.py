"""Spin-pair DLPNO-CCSD(2)F12 on high-spin ROHF and QRO determinants.

The PAO and PNO domains and the CC amplitudes belong to the input solver.
See docs/M5_UDLPNO_CCSD_F12.md for the relation to Kumar, Neese and Valeev,
J. Chem. Phys. 153, 094105 (2020), and the noncanonical singles convention.
"""
from copy import copy

import numpy as np
from pyscf import df, lib

from electrolites import _f12
from electrolites._population import array_module, host
from electrolites.dlpno_f12 import DLPNOF12, _PairSpace
from electrolites.mp2_f12 import F12Space, MP2F12, _one_electron_b, cabs_singles


def _solver(parent):
    s = getattr(parent, 'solver', parent)
    if s is None or not {'ccsd', 'tot'}.issubset(getattr(s, 'e', {})):
        raise ValueError('run DLPNO-CCSD first')
    if getattr(s, 'reference', None) not in ('rohf', 'qro') or not hasattr(s, 'e_ref'):
        raise NotImplementedError('expected a high-spin ROHF or QRO DLPNO-CCSD solver')
    if (getattr(s, 'sparse_pairs', False) or getattr(s, 'pair_domains', None) is not None
            or getattr(s, 'somo_domains', None) is not None):
        raise NotImplementedError("use integral_backend='dense' with all SOMOs")
    plan = s.fragment_plan
    if s.hfld_nev or (plan is not None and not (
            plan.isolated and plan.cc_convention == 'nev_doublet' and plan.subsystem is None)):
        raise NotImplementedError('fragment rules and HFLD are not supported')
    if (s.reference == 'qro' and getattr(s, '_solved_qro_fock', s.qro_fock) != s.qro_fock):
        raise ValueError('QRO convention changed after CCSD')
    if (getattr(s, 'T1', None) is None or getattr(s, 'T2', None) is None
            or not np.isfinite(s.e['tot'])
            or not np.isclose(s.e['tot'], s.e_ref + s.e['ccsd'] + s.e.get('t', 0.),
                              atol=1e-9, rtol=0.)):
        raise ValueError('missing amplitudes or inconsistent DLPNO-CCSD energy')
    mf, mol = s.mf, s.mol
    if (mf.istype('KohnShamDFT') or mf.istype('GHF') or hasattr(mol, 'lattice_vectors')
            or mol.has_ecp() or getattr(mf, 'with_x2c', None) or getattr(mf, 'with_solvent', None)):
        raise NotImplementedError('a nonrelativistic all-electron molecular HF reference is required')
    if not mf.converged:
        raise ValueError('converge the SCF first')
    if np.iscomplexobj(host(mf.mo_coeff)) or np.iscomplexobj(s.C_ref):
        raise NotImplementedError('complex orbitals')
    occ = host(mf.mo_occ)
    counts = ((np.count_nonzero(occ > 0), np.count_nonzero(occ == 2))
              if occ.ndim == 1 else tuple(np.sum(occ, axis=1)))
    if (not np.isin(occ, (0, 1, 2) if occ.ndim == 1 else (0, 1)).all()
            or counts != mol.nelec or mol.nelec != (s.ncore + s.n, s.ncore + s.nda)
            or s.ns != s.n - s.nda):
        raise ValueError('expected integral occupations with the reference spin counts')
    return s


class _SpinSpace(_PairSpace):
    """Common spatial frame with two occupied boundaries."""
    nspin = 2

    def __init__(self, xp, u, no, nv, ns, fock, k):
        self.xp = xp
        self.nocc, self.nobs = (no, no - ns), no + nv
        self.fock = [u.T @ f @ u for f in fock]
        self.k = [u.T @ v @ u for v in k]
        self.h = [f + v for f, v in zip(self.fock, self.k)]


class UDLPNOCCSDF12(DLPNOF12):
    """Perturbative F12 correction of a finished high-spin DLPNO-CCSD(T).

    Both the CPU and GPU dense-integral solvers are accepted. The parent
    defines the orbitals, integral fitting basis and CC amplitudes. Existing
    triples are carried through unchanged. The QRO energy uses the determinant
    of the parent, which may differ from the UHF input. Energies are in Eh.

    The default singles='cabs' drives the joint virtual/CABS response
    only with the occupied-CABS Fock elements. 'full' also drives it with
    the occupied-virtual elements. 'increment' subtracts the response of
    the orbital basis alone from 'full'.

    xf_occupied='active' uses only correlated occupied orbitals to dress
    the ket in X_F. 'all' additionally includes frozen occupied rows of
    the spin Fock matrices. Neither option correlates frozen pairs.
    """

    def __init__(self, dlpno, cabs, gamma=1., geminal=None, approximation='D',
                 decontract=True, cabs_tol=1e-8, max_memory=4000, *, singles='cabs',
                 xf_occupied='active'):
        s = self._dlpno = _solver(dlpno)
        self._parent, self._convention = dlpno, (s.reference, s.qro_fock)
        MP2F12.__init__(self, s.mf, cabs, s.auxmol, gamma=gamma, geminal=geminal,
                       approximation=approximation, fit='operator', decontract=decontract,
                       cabs_tol=cabs_tol)
        self.xf_occupied = xf_occupied
        self.max_memory, self.singles = max_memory, singles
        self._check_options()
        self.coupled_cluster = True
        self.e_ref, self.e_dlpno, self.e_t = s.e_ref, s.e['ccsd'], s.e.get('t', 0.)
        self._invalidate()

    def _check_options(self):
        if not 0 < self.cabs_tol < 1e-2:
            raise ValueError('cabs_tol must be between zero and 1e-2')
        if not np.isfinite(self.max_memory) or self.max_memory <= 0:
            raise ValueError('max_memory must be positive and finite')
        if self.approximation not in ('C', 'D'):
            raise ValueError("approximation must be 'C' or 'D'")
        if self.singles not in ('cabs', 'increment', 'full'):
            raise ValueError("singles must be 'cabs', 'increment' or 'full'")
        if self.xf_occupied not in ('active', 'all'):
            raise ValueError("xf_occupied must be 'active' or 'all'")

    @property
    def e_corr(self):
        return None if self.e_f12 is None else self.e_dlpno + self.e_f12 + self.e_t

    @property
    def e_tot(self):
        return None if self.e_corr is None else self.e_ref + self.e_corr + self.e_cabs

    def _invalidate(self):
        self.space = self.domains = self.pairs = self.f12_pairs = None
        self.e_f12 = self.e_cabs = self.e_cabs_full = self.e_obs = self.e_cabs_only = None
        self.e_2v = self.e_b = self.e_xf = None
        self.e_doubles = self.e_singles = self.e_coupling = None
        self._b = self._dens = self._inverse = self._f = self._k = self._ri_in_mo = None

    def build(self):
        self._invalidate()
        self._check_options()
        s = _solver(self._parent)
        if (s is not self._dlpno or self._scf is not s.mf or s.auxmol is not self.auxbasis
                or self._convention != (s.reference, s.qro_fock)
                or (self.e_ref, self.e_dlpno, self.e_t) != (s.e_ref, s.e['ccsd'], s.e.get('t', 0.))):
            raise ValueError('parent calculation changed, initialize F12 again')
        nc, na = s.ncore, s.ncore + s.n
        c = np.hstack((s.C_ref[:, :nc], s.orb.C_lmo, s.C_ref[:, na:]))
        if not np.allclose(c.T @ s.orb.S @ c, np.eye(c.shape[1]), atol=1e-7, rtol=0.):
            raise ValueError('nonorthogonal parent reference')
        with_df = getattr(s.mf, 'with_df', None)
        fock = _f12.ri_fock
        if with_df is not None:
            aux = getattr(with_df, 'auxmol', None)
            if aux is None:
                aux = df.make_auxmol(self.mol, with_df.auxbasis)

            def fock(rimol, dms):
                return _f12.ri_fock_df(rimol, dms, aux, self.max_memory)
        xp = self.xp = array_module(s.J2c)
        sp = self.space = F12Space(self.mol, [c, c], [na, na - s.ns], nc, self.cabs,
                                   self.auxbasis, self.geminal, self.decontract, self.cabs_tol,
                                   'operator', xp, self.max_memory, fock)
        self.fock_error = max(np.max(abs(f[:sp.nobs, :sp.nobs] - c.T @ host(g) @ c))
                              for f, g in zip(sp.fock, (s.Fa_ao, s.Fb_ao)))
        if not np.isfinite(self.fock_error) or self.fock_error > 1e-6:
            raise ValueError(f'inconsistent Fock matrices (error {self.fock_error:.1e})')
        self._f, self._k = [xp.asarray(f) for f in sp.fock], [xp.asarray(k) for k in sp.k]
        self._three_index()
        self._domains()
        return self

    def _three_index(self):
        """One set of spatial integrals. A dressed occupied index is spin specific."""
        s, sp = self._dlpno, self.space
        nc, na = sp.ncore, sp.nocc[0]
        c = sp.coeff[0]
        first = 0 if self.xf_occupied == 'all' else nc
        self._b, self._dens = {}, {}
        for op in ('g', 'f', 'gf', 'tau', 'f2'):
            nbas = self.mol.nbas if op in ('gf', 'tau') else sp.rimol.nbas
            occ = c[:self.mol.nao, first:na] if op == 'f' else s.orb.C_lmo
            v = _f12.kernel_3c(sp.rimol, self.mol.nbas, sp.aux, op, self.geminal,
                               occ, nbas, self.max_memory)
            u = c if v.shape[1] == len(c) else c[:v.shape[1], :sp.nobs]
            b = np.einsum('kmx,mp->xkp', v, u, optimize=True)
            del v
            if op in ('gf', 'tau', 'f2'):
                self._dens[op] = b[:, :, nc:na].transpose(0, 2, 1).copy()
            if op == 'f':
                f_occ = b
                self._b['f'] = b[nc-first:]
            elif op != 'tau':
                self._b[op] = b
        # F_ki runs over the selected occupied space of spin sigma even
        # when only a subset is used in the pair projector. For f² the
        # other leg is always active, so reuse the stored spatial densities.
        for op in ('f', 'f2'):
            b = f_occ if op == 'f' else self._b['f2'][:, :, first:na].transpose(2, 1, 0)
            xf = [np.einsum('xy,xkp->ykp', f[first:o, nc:o], b[:o-first], optimize=True)
                  for f, o in zip(sp.fock, sp.nocc)]
            if op == 'f':
                self._b['fF'] = np.concatenate(xf)
            else:
                self._dens['f2F'] = np.concatenate(xf).transpose(0, 2, 1)
        self._singles_transform()

    def _virtual(self, p, spin):
        """Physical AO columns of the parent's semicanonical spin virtuals."""
        s = self._dlpno
        x, y = s._vir_coef(p, spin)
        v = s.orb.C_pao[:, s.pao[p]] @ host(x)
        if y is not None:
            v += s.orb.C_lmo[:, s.nda:] @ host(y)
        return v

    def _singles_transform(self):
        s, sp = self._dlpno, self.space
        c = sp.coeff[0][:self.mol.nao, :sp.nobs]
        ct = np.empty((self.mol.nao, len(s.so)))
        for index, (i, spin) in enumerate(s.so):
            p = s.pl.ij[i, i]
            t = host(s.T1[index])
            if t.dtype.kind != 'f' or not np.isfinite(t).all():
                raise ValueError('nonfinite or non-real CC singles')
            ct[:, index] = self._virtual(p, spin) @ t[s._vslice(p, spin)]
        v = _f12.kernel_3c(sp.rimol, self.mol.nbas, sp.aux, 'g', None, ct, self.mol.nbas,
                           self.max_memory)
        self._b['gt'] = np.einsum('kmx,mp->xkp', v, c, optimize=True)
        t = c.T @ s.orb.S @ ct
        self._dens['gft'] = np.einsum('xkp,py->yxk', self._b['gf'], t, optimize=True)

    def _domains(self):
        super()._domains()
        s = self._dlpno
        self.f12_pairs = [p for p in self.f12_pairs if p in s.sop_of]
        self._core_domain = np.ones((s.n, s.ncore), dtype=bool)
        if s.ncore and self.domain_cut > 0:
            if self.xp is np:
                from electrolites.dlpno.reference_cpu import compute_doi
            else:
                from electrolites.dlpno.setup import compute_doi
            _, ci, _ = compute_doi(s.mol, s.C_ref[:, :s.ncore], s.orb.C_lmo,
                                   s.opt['DOI_GRID'], need_uv=False)
            self._core_domain = ci.T >= self.domain_cut
        # The spatial span of one SOMO belongs to every local OBS (alpha
        # occupied, beta virtual). SOMOs have a common extended domain.
        if s.ns:
            self._core_domain[s.nda:] = self._core_domain[s.nda:].any(axis=0)
            self._occ_domain[s.nda:] = self._occ_domain[s.nda:].any(axis=0)
            self._occ_domain[:, s.nda:] = True
            atoms = np.unique(np.concatenate(self._cabs_atoms[s.nda:]))
            self._cabs_atoms[s.nda:] = [atoms] * s.ns

    def _closed_transform(self, op, aux, i, j, left, right, transform):
        """(D,E) for (t1_i + t1_j) or (F_i + F_j) in the bra or ket.

        Keep spin indices on the transformed orbital, including two
        different transforms of the same doubly occupied spatial orbital.
        """
        inv, xp = self._metric(op, aux), self.xp
        d = self._dens[op]
        t = self._dens[transform]
        ii, ij, jj = (xp.asarray(d[x, y][aux]) for x, y in ((i, i), (i, j), (j, j)))
        tii, tij = (xp.asarray(t[left, x][aux]) for x in (i, j))
        tjj, tji = (xp.asarray(t[right, x][aux]) for x in (j, i))
        return float(tii @ inv @ jj + ii @ inv @ tjj), float((tij + tji) @ inv @ ij)

    def _rotation(self, p, external):
        """From the parent's virtual axes to PNO and [SOMO | PNO] axes."""
        s = self._dlpno
        va = s.orb.C_pao[:, s.pao[p]] @ external
        vb = np.hstack((s.orb.C_lmo[:, s.nda:], va))
        rotations = []
        for spin, v in enumerate((va, vb)):
            r = v.T @ s.orb.S @ self._virtual(p, spin)
            if not np.allclose(r @ r.T, np.eye(len(r)), atol=2e-7, rtol=0.):
                raise ValueError('CC spin space does not contain the requested PNOs')
            rotations.append(self.xp.asarray(r))
        return rotations

    def _doubles(self, p, left, right, a, b, rotations):
        s, xp = self._dlpno, self.xp
        raw = xp.asarray(s.T2[left, right])[s._vslice(p, a), s._vslice(p, b)]
        if raw.dtype.kind != 'f':
            raise ValueError('expected real CC doubles')
        ra, rb = rotations[a], rotations[b]
        t = ra @ raw @ rb.T
        if t.shape != raw.shape and float(xp.linalg.norm(raw - ra.T @ t @ rb)) > 2e-7:
            raise ValueError('doubles outside the parent NEV doubles subspace')
        if a == b:
            # The dense same-spin T2 already includes both permutations.
            t = (t - t.T) * (.5 / np.sqrt(2.))
        return t

    def _pair_terms(self, p, work):
        """All physical spin pairs belonging to one unordered spatial pair."""
        xp, s, sp = self.xp, self._dlpno, self.space
        i, j = s.pl.pairs[p]
        aux = np.sort(np.asarray(s.ribfs[p]))
        external = host(s.Xpno[p])
        if s.fragment_plan is not None:
            # The NEV diagonal stores a larger space for the singles.
            external = external[:, :s.nev_pairs[i, j].rank]
        core = np.flatnonzero(self._core_domain[i] | self._core_domain[j])
        u, no, nv = self._pair_orbitals(p, external=external, core=core)
        loc = _SpinSpace(xp, u, no, nv, s.ns, self._f, self._k)
        m, n, nobs = loc.nocc[1], loc.nobs, sp.nobs
        self.domains[i, j].update(nocc=loc.nocc, singles_space=s.Xpno[p].shape[1])
        rotations = self._rotation(p, external)
        obs = u[:nobs, :n].copy()

        def three(op, x):
            return xp.asarray(self._b[op][x][aux]) @ (obs if op in ('gf', 'gt') else u)

        gi, gj = three('g', i), three('g', j)
        fi, fj = three('f', i), three('f', j)
        inv_g, inv_f = self._metric('g', aux), self._metric('f', aux)
        g, f = gi.T @ inv_g @ gj, fi.T @ inv_f @ fj
        gf = three('gf', i).T @ self._metric('gf', aux) @ three('gf', j)
        closed_gf = self._closed('gf', i, j, aux)
        dress = {}
        for x in {i, j}:
            hx = self._f[0][:, sp.ncore + x] + self._k[0][:, sp.ncore + x]
            dress[x] = u @ (u.T @ hx)
        b0 = np.add(self._closed('tau', i, j, aux), self._closed('f2', i, j, aux, dress))
        for q in ((p,) if i == j else (p, s.pl.ji[p])):
            # For i != j, (j-alpha,i-beta) is an independent pair.
            ga, gb, fa, fb = (gi, gj, fi, fj) if p == q else (gj, gi, fj, fi)
            go, fo, gfo = (g, f, gf) if p == q else (g.T, f.T, gf.T)
            for left, right in s.sop_of[q]:
                if left >= right:
                    continue
                (x, a), (y, b) = s.so[left], s.so[right]
                same = a == b
                d, e, norm = (.25, -.25, np.sqrt(.5)) if same else (.375, .125, 1.)
                lin = np.array((d, e))
                quad = norm**2 * np.array((d*d + e*e, 2*d*e))
                w = norm * (d*fo + e*fo.T)
                ff = three('fF', left).T @ inv_f @ fb + fa.T @ inv_f @ three('fF', right)
                wf = norm * (d*ff + e*ff.T)
                xf0 = self._closed_transform('f2', aux, x, y, left, right, 'f2F')
                gpair = norm * (go - go.T) if same else go
                v = lin @ closed_gf - loc.outside(gpair, w, a, b)
                xf = quad @ xf0 - loc.outside(w, wf, a, b)
                be = (quad @ b0 + _one_electron_b(loc, w, a, b, self.approximation)
                      + _one_electron_b(loc, w.T, b, a, self.approximation))

                # Standard approximation in the CC-amplitude terms only.
                # Keep T1 in its *diagonal* space, including directions
                # orthogonal to the present pair's PNOs.
                gs = (three('gt', left).T @ inv_g @ gb[:, :n]
                      + ga[:, :n].T @ inv_g @ three('gt', right))
                if same:
                    gs = norm * (gs - gs.T)
                st = self._closed_transform('gf', aux, x, y, left, right, 'gft')
                singles = lin @ st - float((gs * w[:n, :n]).sum())
                t = self._doubles(q, left, right, a, b, rotations)
                cab = float((loc.coupling(w, a, b) * t).sum())
                # The ladder sees a shared spatial virtual range starting
                # at the beta boundary. No alpha amplitude enters the SOMOs.
                tt = xp.zeros((n - m, n - m))
                tt[loc.nocc[a] - m:, loc.nocc[b] - m:] = t
                vgf = norm * (d*gfo[m:, m:] + e*gfo[m:, m:].T)
                pair = dict(pair=(x, y), spin='ab'[a] + 'ab'[b],
                            v=2*float(v), b=float(be), xf=float(xf), coupling=2*cab,
                            singles=2*float(singles), doubles=2*float((tt * vgf).sum()))
                if t.size:
                    work.append((pair, tt, w[:n, :n].copy(), obs, m, aux))
                yield pair
        self._finish_ladder(work)

    def _finish_ladder(self, work, force=False):
        sizes = {id(u): len(aux) * u.shape[1] * (u.shape[1] - m) * 8e-6
                 for _, _, _, u, m, aux in work}
        if work and (force or sum(sizes.values()) > self.max_memory):
            self._doubles_ladder(work)
            # Each spin pair occurred once (no extra spatial factor).
            work.clear()

    def _cabs(self):
        sp = self.space
        # Occupied-virtual Fock elements need not vanish in an ROHF or QRO
        # determinant. Project the *source*, retaining the complete coupled
        # virtual + CABS denominator and the original Fock matrices for F12.
        projected = copy(sp)
        projected.fock = [f.copy() for f in sp.fock]
        for f, o in zip(projected.fock, sp.nocc):
            f[:o, o:sp.nobs] = f[o:sp.nobs, :o] = 0.
        obs = copy(sp)
        obs.fock, obs.k = ([f[:sp.nobs, :sp.nobs] for f in v] for v in (sp.fock, sp.k))
        self.e_cabs_only = cabs_singles(projected, self.approximation)
        self.e_cabs_full = cabs_singles(sp, self.approximation)
        self.e_obs = cabs_singles(obs, self.approximation)
        self.e_cabs = {'cabs': self.e_cabs_only, 'full': self.e_cabs_full,
                       'increment': self.e_cabs_full - self.e_obs}[self.singles]

    def kernel(self):
        """Return DLPNO correlation plus F12. CABS singles enter e_tot only."""
        try:
            self.build()
            self._cabs()
            work = []
            pairs = [pair for p in self.f12_pairs for pair in self._pair_terms(p, work)]
            self._finish_ladder(work, force=True)
            for pair in pairs:
                pair['f12'] = (pair['v'] + pair['b'] - pair['xf'] + pair['coupling']
                               + pair['singles'] + pair['doubles'])
            self.e_2v, self.e_b, self.e_xf, self.e_coupling, self.e_singles, self.e_doubles = (
                sum(t[k] for t in pairs) for k in ('v', 'b', 'xf', 'coupling', 'singles', 'doubles'))
            self.pairs = pairs
            self.e_f12 = sum(t['f12'] for t in pairs)
            if not np.isfinite(self.e_tot):
                raise ValueError('nonfinite DLPNO-CCSD-F12 energy')
        except Exception:
            self._invalidate()
            raise
        finally:
            self._b = self._dens = self._inverse = self._f = self._k = self._ri_in_mo = None
        lib.logger.note(self, 'E(DLPNO-CCSD) = %.12f  F12/%s correction = %.12f  '
                        'CABS singles = %.12f', self.e_dlpno, self.approximation,
                        self.e_f12, self.e_cabs)
        return self.e_corr
