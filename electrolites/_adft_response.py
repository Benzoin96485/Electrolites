"""Adiabatic X-alpha excitation matrices and numerical nuclear Hessian."""
import numpy as np
from pyscf import gto, lib

from ._adft import CX


def excitations(mf, tda, frozen):
    """Keep PySCF's iterative solvers and transition-property conventions."""
    from pyscf import tdscf
    if not mf.converged:
        raise ValueError('ADFT: converge the SCF before computing excitations')
    mod = tdscf.rhf if mf._fac == 2 else tdscf.uhf
    td = (mod.TDA if tda else mod.TDHF)(mf)
    td.frozen = frozen
    return lib.set_class(td, (_TD, type(td)))


class _TD:
    def get_ab(self, mf=None, frozen=None):
        """Explicit A, B for small-system checks and transition analyses.

        Unlike the iterative solver's AO response, this path transforms the
        auxiliary integrals to ia directly. A = gap + B for this local kernel.
        """
        if mf is not None and mf is not self._scf:
            raise ValueError('ADFT: use the reference associated with this TD object')
        mf = self._scf
        td = self if frozen is None else self.copy().set(frozen=frozen)
        mask = td.get_frozen_mask()
        restricted = mf._fac == 2
        c, e, occ = map(np.asarray, (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
        if restricted:
            c, e, occ, mask = c[None], e[None], occ[None], [mask]
        fit = mf.fit
        o = fit.o.reshape(-1, mf.mol.nao, mf.mol.nao)
        j, x, gap = [], [], []
        for i, f in enumerate(mf.exchange_fit()):
            io, iv = (occ[i] > 0) & mask[i], (occ[i] == 0) & mask[i]
            co, cv = c[i][:, io], c[i][:, iv]
            gap.append(e[i][iv][None, :] - e[i][io][:, None])
            raw = fit.jfit.raw(co, cv)
            j.append(fit.jfit.fit(raw)[0].reshape(-1, fit.jmol.nao))
            q = (co.T @ o @ cv).reshape(fit.amol.nao, -1).T
            x.append(CX*(q @ f.response(q).T))
        pairs = [(0, 0)] if restricted else [(0, 0), (0, 1), (1, 1)]
        aa, bb = [], []
        for i, k in pairs:
            b = mf._fac * (j[i] @ j[k].T)
            if restricted and not self.singlet:
                b.fill(0.)
            if i == k:
                b += x[i]
            a = b.copy()
            if i == k:
                a += np.diag(gap[i].ravel())
            shape = (*gap[i].shape, *gap[k].shape)
            aa.append(a.reshape(shape))
            bb.append(b.reshape(shape))
        return (aa[0], bb[0]) if restricted else (tuple(aa), tuple(bb))

    def nuc_grad_method(self):
        raise NotImplementedError('ADFT: excited-state gradients')

    Gradients = nuc_grad_method

    def to_gpu(self):
        raise NotImplementedError('ADFT: TD conversion to GPU4PySCF')


class NumericalHessian(lib.StreamObject):
    """Central differences of reconverged analytic gradients, in Eh/Bohr².

    Preserve the parent SCF object and use its density as the initial guess
    at every point. A discontinuous occupied subspace invalidates this test.
    """
    _keys = {'base', 'step', 'order', 'de', 'max_asymmetry', 'min_overlap'}

    def __init__(self, mf, step=.002, order=4):
        self.base = mf
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.step, self.order = step, order
        self.de = self.max_asymmetry = self.min_overlap = None

    def kernel(self):
        mf = self.base
        if not mf.converged:
            raise ValueError('ADFT: converge the SCF before computing a Hessian')
        if self.order not in (2, 4) or not 0 < self.step < np.inf:
            raise ValueError('ADFT: positive finite step and order 2 or 4 required')
        mol = mf.mol
        xyz, dm = mol.atom_coords(), mf.make_rdm1()
        n = mol.natm
        second = np.empty((n, 3, n, 3))
        self.min_overlap = 1.

        def occupied(ref):
            c, occ = np.asarray(ref.mo_coeff), np.asarray(ref.mo_occ)
            if ref._fac == 2:
                return [c[:, occ > 0]]
            return [v[:, o > 0] for v, o in zip(c, occ) if np.any(o > 0)]
        initial = occupied(mf)

        def gradient(i, a, step):
            pos = xyz.copy()
            pos[i, a] += step
            moved = mol.set_geom_(pos, unit='Bohr', inplace=False)
            trial = mf.copy().reset(moved)
            trial.chkfile = None
            trial.conv_tol = min(mf.conv_tol, 1e-12)
            trial.conv_tol_grad = min(mf.conv_tol_grad or np.inf, 5e-10)
            trial.kernel(dm0=dm)
            if not trial.converged:
                raise RuntimeError(f'ADFT: displaced SCF failed at {i}, {a}, {step}')
            s = gto.intor_cross('int1e_ovlp', mol, moved)
            for p, q in zip(initial, occupied(trial)):
                singular = np.linalg.svd(p.T @ s @ q, compute_uv=False)
                self.min_overlap = min(self.min_overlap, float(singular.min()))
            if self.min_overlap < .5:
                raise RuntimeError('ADFT: displaced occupied subspace changed discontinuously')
            return trial.Gradients().kernel()

        h = self.step
        for i, a in np.ndindex(n, 3):
            d = (gradient(i, a, h) - gradient(i, a, -h))/(2*h)
            if self.order == 4:
                d = (4*d-(gradient(i, a, 2*h) - gradient(i, a, -2*h))/(4*h))/3
            second[i, a] = d
        ht = second.transpose(2, 3, 0, 1)
        self.max_asymmetry = float(abs(second-ht).max())
        self.de = (.5*(second+ht)).transpose(0, 2, 1, 3)
        return self.de
