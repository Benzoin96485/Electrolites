"""Adjoint of the DLPNO-MP2 energy on a UHF or UKS reference.

The converged pair energy equals the stationary value of a Hylleraas
functional for each spin component. The amplitudes therefore need no
response equation, also with spin-component scaling. The remaining chain is

    pair functional -> PNOs and semicanonical PAOs (one small tape per pair)
    -> localized orbitals and PAOs -> Foster-Boys -> frozen core -> UHF/UKS.

Orbital steps reuse the implicit solves of the high-spin adjoint.
"""
import threading
from types import SimpleNamespace

import numpy as np

from .._population import host
from . import reverse as ad
from ..dlpno_ump2 import _selected_space
from .open_orbitals import _boys, _fock, _freeze, _uhf_orbitals
from .orbital_response import one_center_derivatives


def _subspace(density, n):
    """Leading eigenvectors of a pair density; only their span responds.

    Rotations among the retained vectors do not change a stationary pair
    functional, so no derivative inside the block is needed or defined.
    """
    w, u = np.linalg.eigh(density.v)
    w, u = w[::-1], u[:, ::-1]
    keep, drop = u[:, :n], u[:, n:]

    def reverse(bar):
        if not drop.shape[1]:
            return (np.zeros_like(density.v),)
        gap = w[None, :n]-w[n:, None]
        if gap.min() <= 0:
            raise RuntimeError('the PNO selection splits a degenerate block')
        x = drop @ ((drop.T @ bar)/gap) @ keep.T
        return ((x+x.T)*.5,)

    return ad.operation(keep, [density], reverse)


def _linear(ref):
    """Self-adjoint response operator behind the `_fock` interface."""
    response = ref.gen_response(ref.mo_coeff, ref.mo_occ, hermi=1)
    return SimpleNamespace(mol=ref.mol, get_veff=lambda mol, dm: np.asarray(response(dm)))


def _grid_correction(mf, p, size=4096):
    """Motion of quadrature points and weights in Exc[D] + P.Vxc[D].

    PySCF's UKS make_h1 and the fixed-grid reference gradient already
    differentiate AO centres. Here D is the reference density and P the
    relaxed contribution to the Fock derivative from local correlation.
    """
    from .._td_grid import _ao, _blocks, _density, _spatial
    kind = mf._numint._xc_type(mf.xc)
    result = np.zeros((mf.mol.natm, 3))
    if kind == 'HF':
        return result
    if kind not in ('LDA', 'GGA', 'MGGA') or mf._numint.libxc.needs_laplacian(mf.xc):
        raise NotImplementedError('UKS grid response needs a semilocal LDA, GGA or tau functional')
    d = np.asarray(mf.make_rdm1())
    for coords, w, center, dw in _blocks(mf, np, size, True):
        ao = _ao(mf, coords, 1 if kind == 'LDA' else 2, np)
        rho = np.stack([_density(ao, x, kind, np) for x in d])
        rp = np.stack([_density(ao, x, kind, np) for x in p])
        exc, v, f = mf._numint.eval_xc_eff(mf.xc, rho[:, 0] if kind == 'LDA' else rho,
                                           deriv=2, xctype=kind, spin=1)[:3]
        v = v.reshape(rho.shape)
        f = f.reshape((*rho.shape[:2], *rho.shape[:2], len(w)))
        fp = np.einsum('sitjg,tjg->sig', f, rp, optimize=True)
        lag = exc.reshape(-1)*rho[:, 0].sum(axis=0) + (v*rp).sum(axis=(0, 1))
        result += np.einsum('axg,g->ax', dw, lag, optimize=True)
        for s in (0, 1):
            result[center] += _spatial(ao, d[s], w*(v[s]+fp[s]), np).sum(axis=(1, 2))
            result[center] += _spatial(ao, p[s], w*v[s], np).sum(axis=(1, 2))
    if not np.isfinite(result).all():
        raise RuntimeError('nonfinite UKS moving-grid gradient')
    return result


class Response:
    """Relaxed density and the sources of the nuclear gradient."""

    def __init__(self, base):
        self.base, self.mol, self.diagnostics = base, base.mol, {}
        mf = base.mf
        if (self.mol.has_ecp_soc() or getattr(self.mol, 'pseudo', None)
                or getattr(mf, 'with_x2c', None) is not None or getattr(mf, 'mm_mol', None) is not None):
            raise NotImplementedError('DLPNO-UMP2 response requires at most scalar molecular ECPs')
        self.only_j = getattr(mf, 'with_df', None) is not None and getattr(mf, 'only_dfj', False)
        if base.reference_on_gpu:
            # The converted PySCF reference supplies make_h1 and CPHF.
            # Check it at the original density, including any XC grid,
            # before combining its derivatives with a device Fock matrix.
            f = np.asarray(mf.get_fock(dm=mf.make_rdm1()))
            err = float(np.max(abs(f-base.fock)))
            self.diagnostics['host_fock_error'] = err
            if not np.isfinite(err) or err > 1e-8:
                raise ValueError(f'host response does not reproduce the GPU Fock ({err:.2e} Eh)')
        self.empty = not (base.selection.pairs or base.selection.distant)
        if self.empty:
            self.density = np.zeros_like(base.fock)
        else:
            from .._paired_tau import check
            check(mf)
            self._pairs()
            self._orbitals()

    # -- pair functional ---------------------------------------------------
    def _link_bars(self, p):
        """Derivatives of the coupling term of one pair (directed links)."""
        b, d = self.base, self.base.pair[p]
        s, t, i, j = b.selection.pairs[p]
        w = b.c_os if s != t else .5*b.c_ss
        if not b.links[p]:
            return None
        sl, sr = b.overlap[p]
        amps = b.linked_amplitudes(p, weighted=False)
        f = np.array([row[2] for row in b.links[p]])[:, None, None]
        # L = -w T_p . (Sl A Sr^T)
        bl = -w*(d.t @ (sr @ amps.transpose(0, 2, 1)))                 # d/dSl
        br = -w*(d.t.T @ (sl @ amps))                                 # d/dSr
        return f*bl, f*br, (bl*sl).sum(axis=(1, 2))

    def _pair_bars(self, p):
        """Add all derivatives of one pair to the shared arrays."""
        b, d = self.base, self.base.pair[p]
        sel, opt = b.selection, b.opt
        s, t, i, j = sel.pairs[p]
        w = b.c_os if s != t else .5*b.c_ss
        dl, dr, aux = sel.columns.dl[p], sel.columns.dr[p], sel.aux[p]
        ol, or_ = b.orb[s], b.orb[t]
        xl_bar, xr_bar = np.zeros_like(d.xl), np.zeros_like(d.xr)
        links = self._link_bars(p)
        # Each coupling appears in both directed links. Twice the derivative
        # with respect to this pair's own coefficients covers both.
        if links is not None:
            nao = len(b.s)
            yl, yr = np.zeros((d.xl.shape[1], nao)), np.zeros((d.xr.shape[1], nao))
            for row, (q, *_) in enumerate(b.links[p]):
                e = b.pair[q]
                yl[:, sel.columns.dl[q]] += links[0][row, :, :e.xl.shape[1]] @ e.xl.T
                yr[:, sel.columns.dr[q]] += links[1][row, :, :e.xr.shape[1]] @ e.xr.T
            xl_bar += 2*ol.s_pao[dl] @ yl.T
            xr_bar += 2*or_.s_pao[dr] @ yr.T
            with self.lock:
                self.s_pao[s][dl] += d.xl @ yl
                self.s_pao[t][dr] += d.xr @ yr
        factor = b.fit_factor(aux)
        jl, jr = b.qia[s][i][np.ix_(aux, dl)], b.qia[t][j][np.ix_(aux, dr)]
        cr, cl = factor.T @ (factor @ jr), factor.T @ (factor @ jl)
        same = s == t
        leaves = [ad.Variable(ol.s_pao[np.ix_(dl, dl)]), ad.Variable(ol.f_pao[np.ix_(dl, dl)]),
                  ad.Variable(jl.T @ cr), ad.Variable(np.array([ol.f_lmo[i, i], or_.f_lmo[j, j]]))]
        if not same:
            leaves += [ad.Variable(or_.s_pao[np.ix_(dr, dr)]), ad.Variable(or_.f_pao[np.ix_(dr, dr)])]
        sides = [(leaves[0], leaves[1])] if same else [(leaves[0], leaves[1]), (leaves[4], leaves[5])]
        spaces = [_selected_space(a, f, opt['S_CUT']) for a, f in sides]
        (cl_, el), (cr_, er) = spaces[0], spaces[-1]
        k = cl_.T @ leaves[2] @ cr_
        if same:
            k = k-k.T
        f = leaves[3]
        amp = -k/(el[:, None]+er[None, :]-f[0]-f[1])
        ul = _subspace(amp @ amp.T, d.ranks[0])
        ur = ul if same else _subspace(amp.T @ amp, d.ranks[1])
        kp, tp = ul.T @ k @ ur, ul.T @ amp @ ur
        energy = w*((k*amp).sum()-(kp*tp).sum())
        # Stored amplitudes refer to the canonical PNOs. Carry them to this frame.
        xl, xr = cl_ @ ul, cr_ @ ur
        vl = xl.v.T @ ol.s_pao[np.ix_(dl, dl)] @ d.xl
        vr = xr.v.T @ or_.s_pao[np.ix_(dr, dr)] @ d.xr
        if max(np.max(abs(v.T @ v-np.eye(v.shape[1]))) for v in (vl, vr)) > 1e-7:
            raise RuntimeError(f'the PNO space of pair {sel.pairs[p]} changed in the response')
        amplitude = vl @ d.t @ vr.T
        fl = xl.T @ sides[0][1] @ xl
        fr = xr.T @ sides[-1][1] @ xr
        norm = (d.t*d.t).sum()
        energy = energy+w*(2*(kp*amplitude).sum()+(fl*(amplitude @ amplitude.T)).sum()
                           + (fr*(amplitude.T @ amplitude)).sum()-(f[0]+f[1])*norm)
        energy = energy+(xl*(xl_bar @ vl.T)).sum()+(xr*(xr_bar @ vr.T)).sum()
        bars = ad.gradients(energy, leaves)
        kbar = bars[2]
        jl_bar, jr_bar, metric = cr @ kbar.T, cl @ kbar, cl @ kbar @ cr.T
        with self.lock:
            self.s_pao[s][np.ix_(dl, dl)] += bars[0]
            self.f_pao[s][np.ix_(dl, dl)] += bars[1]
            if not same:
                self.s_pao[t][np.ix_(dr, dr)] += bars[4]
                self.f_pao[t][np.ix_(dr, dr)] += bars[5]
            self.f_lmo[s][i, i] += bars[3][0]
            self.f_lmo[t][j, j] += bars[3][1]
            self.qia[s][i][np.ix_(aux, dl)] += jl_bar
            self.qia[t][j][np.ix_(aux, dr)] += jr_bar
            self.metric[np.ix_(aux, aux)] -= metric
            for row, (_, _, f, spin, occ, k) in enumerate(b.links[p]):
                self.f_lmo[spin][occ, k] += links[2][row]

    def _pairs(self):
        """Accumulate pair derivatives in the LMO, PAO and fitting bases."""
        b = self.base
        self.lock = threading.Lock()
        self.s_pao = [np.zeros_like(o.s_pao) for o in b.orb]
        self.f_pao = [np.zeros_like(o.f_pao) for o in b.orb]
        self.f_lmo = [np.zeros_like(o.f_lmo) for o in b.orb]
        if not b.pair:
            return
        if b.backend == 'gpu':
            b._pad()           # converged device amplitudes for the host response tape
        self.qia = [np.zeros_like(q) for q in b.qia]
        self.metric = np.zeros_like(b.metric)
        b._map(self._pair_bars, range(len(b.pair)))

    # -- orbitals ----------------------------------------------------------
    def _coefficient_bars(self):
        """Pull (Q|i mu') derivatives back to LMO and PAO coefficients."""
        b, nao, xp = self.base, self.mol.nao, self.base.xp
        l_bar = [np.zeros_like(o.l) for o in b.orb]
        p_bar = [np.zeros_like(o.p) for o in b.orb]
        if not b.pair:
            return l_bar, p_bar
        for start, stop, q0, q1 in b._aux_blocks():
            ints = b.ao_block(start, stop)
            for o, q, lb, pb in zip(b.orb, self.qia, l_bar, p_bar):
                if not o.n:
                    continue
                bar = xp.asarray(q[:, q0:q1])                      # (i, Q, u)
                z = (bar.reshape(-1, nao) @ xp.asarray(o.p.T)).reshape(o.n, q1-q0, nao)
                lb += host(xp.tensordot(ints, z, axes=((0, 2), (1, 2))))
                half = xp.tensordot(ints, xp.asarray(o.l), axes=(1, 0))
                pb += host(xp.tensordot(half, bar, axes=((0, 2), (1, 0))))
        return l_bar, p_bar

    def _dipole_tape(self, r, lmo, p, s_pao, f_pao, f_lmo):
        """Distant-pair energy on the orbital tape."""
        from ..dlpno_ump2 import dipole_energy, dipole_vectors
        b, sel, energy, vec, centers = self.base, self.base.selection, 0., {}, {}
        for s, i in sorted({k for s, t, i, j in sel.distant for k in ((s, i), (t, j))}):
            vec[s, i] = dipole_vectors(lmo[s][:, i], p[s], r, s_pao[s], f_pao[s],
                                       sel.columns.dipole[s, i], b.opt['S_CUT'], ad.einsum, _selected_space)
            centers[s, i] = ad.einsum('m,xmn,n->x', lmo[s][:, i], r, lmo[s][:, i])
        for s, t, i, j in sel.distant:
            energy = energy+(b.c_ss if s == t else b.c_os)*dipole_energy(
                *vec[s, i], f_lmo[s][i, i], *vec[t, j], f_lmo[t][j, j], centers[s, i]-centers[t, j])[0]
        return energy

    def _orbitals(self):
        """Relax localization, frozen core and the reference orbitals."""
        b, mol, mf = self.base, self.mol, self.base.mf
        coeff = np.asarray(mf.mo_coeff)
        s, fixed = ad.Variable(b.s), ad.Variable(np.asarray(b.fock))
        with mol.with_common_orig((0., 0., 0.)):
            r = ad.Variable(mol.intor('int1e_r', comp=3))
        linear = _linear(mf)
        cs = _uhf_orbitals(coeff, s, linear, fixed, b.nocc, self.diagnostics)
        fock = _fock(linear, fixed, [c[:, :n] @ c[:, :n].T for c, n in zip(cs, b.nocc)])
        lmo, p = [], []
        for spin, (c, o) in enumerate(zip(cs, b.orb)):
            f, n = fock[spin], b.nocc[spin]
            blocks = b._blocks(spin)
            edge = blocks[0][0] or (blocks[0][1] if len(blocks) > 1 else 0)
            c = _freeze(c, (f, f), edge, n)
            parts = []
            for m, (i0, i1) in enumerate(blocks):
                parts.append(_boys(mol, c[:, i0:i1], o.l[:, i0-b.ncore:i1-b.ncore], s, r,
                                   f'boys_{"ab"[spin]}{m}', self.diagnostics,
                                   b.localization_info[spin][m]))
            lmo.append(parts[0] if len(parts) == 1 else ad.concatenate(parts, axis=1))
            co = c[:, :n]
            x = np.eye(mol.nao)-co @ (co.T @ s)
            p.append(x*o.mask/np.sqrt(np.diag(x.T @ s @ x) + (~o.mask))[None, :])
        s_pao = [x.T @ s @ x for x in p]
        f_pao = [x.T @ fock[k] @ x for k, x in enumerate(p)]
        f_lmo = [x.T @ fock[k] @ x for k, x in enumerate(lmo)]
        l_bar, p_bar = self._coefficient_bars()
        energy = self._dipole_tape(r, lmo, p, s_pao, f_pao, f_lmo)
        for k in (0, 1):
            for x, bar in ((lmo[k], l_bar[k]), (p[k], p_bar[k]), (s_pao[k], self.s_pao[k]),
                           (f_pao[k], self.f_pao[k]), (f_lmo[k], self.f_lmo[k])):
                energy = energy+(x*bar).sum()
        self.s_bar, f_bar, self.r_bar = ad.gradients(energy, [s, fixed, r])
        self.density = (f_bar+f_bar.transpose(0, 2, 1))*.5

    # -- nuclear derivatives -------------------------------------------------
    def _integral_gradient(self):
        """Derivative of the three- and two-center correlation integrals."""
        b, mol, aux = self.base, self.mol, self.base.auxmol
        ao_atom = np.array([x[0] for x in mol.ao_labels(fmt=False)])
        aux_atom = np.array([x[0] for x in aux.ao_labels(fmt=False)])
        out, nao = np.zeros((mol.natm, 3)), mol.nao
        if not b.pair:
            return out
        for start, stop, q0, q1 in b._aux_blocks(comp=3):
            xp = b.xp
            gamma = xp.zeros((q1-q0, nao, nao))
            for o, q in zip(b.orb, self.qia):
                if not o.n:
                    continue
                z = (xp.asarray(q[:, q0:q1]).reshape(-1, nao) @ xp.asarray(o.p.T)).reshape(o.n, -1)
                gamma += (xp.asarray(o.l) @ z).reshape(nao, q1-q0, nao).transpose(1, 0, 2)
            gamma = gamma+gamma.transpose(0, 2, 1)
            ip = b.ao_block(start, stop, 'int3c2e_ip1', comp=3)
            row = host(xp.einsum('xQmn,Qmn->Qmx', ip, gamma, optimize=True))
            # Translational invariance gives the auxiliary-center derivative.
            np.add.at(out, ao_atom, -row.sum(axis=0))
            np.add.at(out, aux_atom[q0:q1], row.sum(axis=1))
        ip = aux.intor('int2c2e_ip1', comp=3)
        np.add.at(out, aux_atom, -np.einsum('xPQ,PQ->Px', ip, self.metric+self.metric.T))
        return out

    def gradient(self, atoms, grid_response=True):
        """Total nuclear gradient for the requested atoms."""
        mol, mf = self.mol, self.base.mf
        if hasattr(mf, 'xc') and (self.only_j or mol.has_ecp()):
            raise NotImplementedError('UKS nuclear gradients exclude scalar ECPs and mixed DF-J')
        natm = mol.natm
        if (not atoms or any(not isinstance(a, (int, np.integer)) or isinstance(a, bool)
                             or not 0 <= a < natm for a in atoms) or len(set(atoms)) != len(atoms)):
            raise ValueError('atmlst must contain distinct valid atom indices')
        if getattr(mf, 'field_components', None) is not None:
            raise NotImplementedError('no nuclear gradient in a finite field')
        reference = mf.nuc_grad_method()
        reference.verbose = 0
        if hasattr(reference, 'grid_response'):
            reference.grid_response = False
        grad = np.array(reference.kernel(atmlst=atoms))
        if grid_response and hasattr(mf, 'xc'):
            grad += _grid_correction(mf, self.density)[atoms]
        if self.empty:
            return grad
        if self.only_j:
            from .._rij_hessian import copy_fit, replace_coulomb
            fitted = mf.copy()
            copy_fit(fitted, np)
            hess = fitted.undo_df().Hessian()
        else:
            hess = mf.Hessian()
        if hasattr(hess, 'grid_response'):
            hess.grid_response = False
        if hasattr(hess, 'auxbasis_response'):
            hess.auxbasis_response = 2
        if self.only_j:
            # The Coulomb replacement acts on both spins and every atom.
            ha, hb = hess.make_h1(mf.mo_coeff, mf.mo_occ)
            replace_coulomb(fitted, hess, (ha, hb), np, False)
        else:
            ha, hb = hess.make_h1(mf.mo_coeff, mf.mo_occ, atmlst=atoms)
        three = self._integral_gradient()
        row = {a: i for i, a in enumerate(atoms)}
        for a in atoms:
            f1 = np.stack((np.asarray(ha[a]), np.asarray(hb[a])))
            grad[row[a]] += np.einsum('sxij,sij->x', f1, self.density)+three[a]
        for a, axis, ds, dr in one_center_derivatives(mol):
            if a in row:
                grad[row[a], axis] += (ds*self.s_bar).sum()+(dr*self.r_bar).sum()
        return grad
