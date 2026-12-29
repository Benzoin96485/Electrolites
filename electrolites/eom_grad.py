"""Analytic valence EOM-EE-CCSD gradients on DFCCSD and DFUCCSD.

The state-specific amplitude multiplier and the integral derivatives
come from the same CCSD Lagrangian. See docs/M3_EOM_GRAD.md.
"""
from copy import copy
from dataclasses import dataclass

import numpy as np
from pyscf import gto, lib

from electrolites.eom_tracking import EETracker, Selection


@dataclass(frozen=True)
class Result:
    """Excited-state total energy and excitation energy in Eh.

    gradient is the derivative of the total energy in Eh/Bohr. dm1 is
    the relaxed total MO density (spin sum for RHF, spin pair otherwise).
    index is zero based. selection is present only for a tracked state.
    density_error is the signed difference in Eh from reconstructing
    E_corr + excitation from the amplitude-relaxed densities.
    """

    energy: float
    excitation: float
    gradient: np.ndarray
    dm1: np.ndarray | tuple
    index: int
    selection: Selection | None
    density_error: float


def _polarize(build, t, r, left, out=None):
    """Accumulate [u] (build(T+uR,L) - build(T+uR,0)).

    The L-independent term is at most quadratic in T, the L-linear
    term at most quartic. Odd parts remove even powers. At |u|=2,
    scaling L by 1/4 cancels the cubic and the unwanted linear term
    simultaneously. Each evaluation can release its intermediates.
    """
    for u, weight in ((1, 2/3), (-1, -2/3), (2, -1/3), (-2, 1/3)):
        x = tuple(a + u*b for a, b in zip(t, r))
        y = left if abs(u) == 1 else tuple(.25*b for b in left)
        blocks = build(x, y)
        if out is None:
            out = tuple(weight*b for b in blocks)
        else:
            for dest, b in zip(out, blocks):
                dest += weight*b
            del dest, b
        del blocks, x, y
    return out


def _source(action, t, r, left, omega, einsum, *, jr1=None):
    """Derivative of the connected CC Jacobian contracted with L and R.

    Away from the solution the homogeneous Lambda update contains an
    extra L2 times the CC singles residual. Its R derivative is L2
    times (J R)1. For valence roots this equals omega R1. For CVS the
    unprojected singles action must be supplied explicitly.
    """
    src = _polarize(action, t, r, left)
    scale = omega if jr1 is None else 1.
    if jr1 is None:
        jr1 = r
    if len(t) == 2:
        l2 = left[1]
        z = (2*einsum('ijab,jb->ia', l2, jr1[0]) - einsum('ijba,jb->ia', l2, jr1[0]),)
    else:
        aa, ab, bb = left[2:]
        z = (einsum('ijab,jb->ia', aa, jr1[0]) + einsum('ijab,jb->ia', ab, jr1[1]),
             einsum('ijab,jb->ia', bb, jr1[1]) + einsum('ijab,ia->jb', ab, jr1[0]))
    for s, d in zip(src, z):
        s -= scale*d
    return src


def _restricted(cc, rv, lv, omega, *, jr1=None):
    import cupy as cp
    from electrolites import ccsd_lambda_gpu as lam, dfccsd, eom_gpu

    def unpack(v):
        a, b = eom_gpu._unpack_singlet(cp.asarray(v)[None], *cc.t1.shape)
        return a[0], b[0]

    t = cp.asarray(cc.t1), cp.asarray(cc.t2)
    r, left = unpack(rv), unpack(lv)
    eri = eom_gpu._Imds(cc)

    def action(x, y):
        imds = copy(eri)
        imds.t1, imds.t2 = x
        lam.make_intermediates(imds)
        p, q = lam.lambda_linear(imds, cc, y[0][None], y[1][None])
        return p[0], q[0]

    sigma = None if jr1 is None else tuple(cp.asarray(a) for a in jr1)
    src = _source(action, t, r, left, omega, cp.einsum, jr1=sigma)
    eri = None
    conv, z1, z2 = lam.kernel(cc, max_cycle=cc.max_cycle, tol=cc.conv_tol_normt, source=src)
    if not conv:
        raise RuntimeError('EOM amplitude response did not converge')

    def density(c):
        def build(x, y):
            return dfccsd._gamma1(cc, *x, *y), dfccsd._gamma_P(cc, *x, *y, c)

        base = build(t, (cp.asarray(z1), cp.asarray(z2)))
        return _polarize(build, t, r, left, base)

    return density


def _unrestricted(cc, rv, lv, omega, *, jr1=None):
    import cupy as cp
    from electrolites import dfuccsd_grad as grad, dfueom

    def unpack(v):
        a, b = dfueom.vector_to_amplitudes(cp.asarray(v), cc.nmo, cc.nocc)
        return a + b

    t = tuple(cp.asarray(x) for x in (*cc.t1, *cc.t2))
    r, left = unpack(rv), unpack(lv)
    eris = cc.ao2mo()

    def action(x, y):
        imds = grad.make_intermediates(cc, x[:2], x[2:], eris)
        a, b = grad.update_lambda(cc, x[:2], x[2:], y[:2], y[2:], eris, imds, linear=True)
        return a + b

    sigma = None if jr1 is None else tuple(cp.asarray(a) for a in jr1)
    src = _source(action, t, r, left, omega, cp.einsum, jr1=sigma)
    conv, z1, z2 = grad.solve_lambda(cc, eris, t[:2], t[2:], max_cycle=cc.max_cycle,
                                     tol=cc.conv_tol_normt, source=(src[:2], src[2:]))
    if not conv:
        raise RuntimeError('EOM amplitude response did not converge')

    def density(c):
        def build(x, y):
            args = x[:2], x[2:], y[:2], y[2:]
            return grad.gamma1(*args) + grad.gamma_P(*args, c)

        out = _polarize(build, t, r, left, build(t, z1 + z2))
        return out[:2], out[2:]

    return density


def _solve(cc, unrestricted, nroots, conv_tol, track):
    """Only tracking needs ground-state Lambda and transition densities."""
    from electrolites import cvs, eom_gpu, ueom_properties
    from electrolites.ueom_dyson import _pair

    if unrestricted:
        w, r, left, _ = ueom_properties._eigenpairs(cc, nroots, None, False, None, conv_tol)
        props = ueom_properties._properties(cc, w, r, left, True) if track else None
        return w, r, left, props

    eom = eom_gpu.EOMEESinglet(cc)
    eom.conv_tol = conv_tol
    eom.conv_tol_residual = 1e-9
    if nroots > eom.vector_size():
        raise ValueError('more roots requested than the singlet dimension')
    if track:
        _, props = eom_gpu.eomee_singlet_properties(cc, nroots, eom=eom, with_density=True)
        return props['e'], props['right'], props['left'], props
    w, r = eom.kernel(nroots)
    w, r = np.atleast_1d(w), np.atleast_2d(r)
    if not np.all(eom.converged):
        raise RuntimeError('right EOM-EE roots did not converge')
    conv, wl, lv = eom_gpu._left_kernel(eom, nroots, guess=r)
    if not np.all(conv):
        raise RuntimeError('left EOM-EE roots did not converge')
    dual = cvs._singlet_dual(r, *cc.t1.shape)
    return w, r, _pair(w, dual, wl, np.asarray(lv)), None


def _validate(index, nroots, tracker, conv_tol, z_tol):
    if tracker is not None:
        if not isinstance(tracker, EETracker) or index is not None or nroots is None:
            raise ValueError('specify an EETracker and nroots without an index')
    else:
        if index is None:
            index = 0
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)) or index < 0:
            raise ValueError('index must be a nonnegative integer')
        index = int(index)
        if nroots is None:
            nroots = index + 2
    if (isinstance(nroots, bool) or not isinstance(nroots, (int, np.integer))
            or nroots < 1 or (index is not None and index >= nroots)):
        raise ValueError('nroots must be positive and cover the requested index')
    if not all(np.isfinite(v) and v > 0 for v in (conv_tol, z_tol)):
        raise ValueError('conv_tol and z_tol must be positive and finite')
    return index, int(nroots)


def _reference(cc):
    """Validate and isolate the reference used for EE response densities."""
    from electrolites import dfccsd
    from electrolites.dfuccsd import DFUCCSD

    unrestricted = isinstance(cc, DFUCCSD)
    if not unrestricted and not isinstance(cc, dfccsd.DFCCSD):
        raise TypeError('EOM response requires DFCCSD or DFUCCSD')
    if not cc.converged or not cc._gscf.converged:
        raise RuntimeError('converge the HF and CCSD references first')
    if getattr(cc._gscf, 'with_solvent', None) is not None:
        raise NotImplementedError('EOM response with solvent')
    masks = cc.get_frozen_mask()
    masks = masks if unrestricted else (masks,)
    occ = cc.mo_occ if unrestricted else (cc.mo_occ,)
    if any(np.any(~m & (o == 0)) for m, o in zip(masks, occ)):
        raise NotImplementedError('EOM response with frozen virtuals')
    # Isolate all Lambda caches and the density energy diagnostic.
    mc = copy(cc)
    mc.conv_tol_normt = min(cc.conv_tol_normt, 1e-10)
    return mc, unrestricted


def kernel(cc, index=None, *, nroots=None, tracker=None, conv_tol=1e-12, z_tol=1e-9):
    """Return a Result for one isolated EOM-EE-CCSD excited state.

    Use a converged DFCCSD (RHF singlet) or DFUCCSD (UHF or high-spin
    ROHF, spin conserving). The index starts at zero and defaults to the
    first excitation. By default solve through the next higher root to
    check isolation. For tracking pass tracker and nroots instead of index.
    """
    import cupy as cp
    from pyscf.grad.rhf import grad_nuc
    from electrolites import dfccsd, dfuccsd_grad, eom_gpu

    index, nroots = _validate(index, nroots, tracker, conv_tol, z_tol)
    mc, unrestricted = _reference(cc)
    occ = mc.mo_occ if unrestricted else (mc.mo_occ,)
    w, right, left, props = eom_gpu._on_pool(_solve)(
        mc, unrestricted, nroots, conv_tol, tracker is not None)
    selection = None
    if tracker is not None:
        # Commit the reference only after the entire gradient succeeds.
        selection, reference = tracker._propose(mc, props)
        if not selection.accepted:
            raise RuntimeError('EE tracking rejected the step, check root window and geometry')
        index = selection.index
    omega = float(w[index])
    if np.count_nonzero(abs(w - omega) <= 1e-9) > 1:
        raise ValueError('the gradient requires an isolated EE root')
    response = _unrestricted if unrestricted else _restricted
    grad = dfuccsd_grad if unrestricted else dfccsd
    density = eom_gpu._on_pool(response)(mc, right[index], left[index], omega)
    del props, right, left
    prel, de = grad.grad_elec(mc, z_tol=z_tol, _density=eom_gpu._on_pool(density))
    gradient = de + grad_nuc(mc.mol)
    if not np.isfinite(gradient).all():
        raise RuntimeError('nonfinite EOM gradient')
    if unrestricted:
        dm1 = tuple(cp.asnumpy(d) + np.diag(o) for d, o in zip(prel, occ))
    else:
        dm1 = cp.asnumpy(prel) + np.diag(occ[0])
    error = float(mc._grad_ecorr - mc.e_corr - omega)
    result = Result(float(mc.e_tot) + omega, omega, gradient, dm1, index, selection, error)
    if tracker is not None:
        tracker._commit(selection, reference)
    return result


class Scanner(lib.GradScanner):
    """PySCF geometry scanner for a tracked EOM-EE-CCSD excited state.

    Pass a PySCF or GPU4PySCF HF object. The scanner reuses only the HF
    guess and tracking reference across steps. Each call constructs a
    fresh DFCCSD or DFUCCSD and returns (total energy, nuclear gradient).
    The last successful Result is available as scanner.result.
    """

    def __init__(self, mf, index=0, *, nroots=None, threshold=.5, frozen=None, auxbasis=None,
                 conv_tol=1e-12, z_tol=1e-9):
        index, self.nroots = _validate(index, nroots, None, conv_tol, z_tol)
        self.tracker = EETracker(index, threshold=threshold)
        self.base, self.mol = mf, mf.mol
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.frozen, self.auxbasis = frozen, auxbasis
        self.conv_tol, self.z_tol = conv_tol, z_tol
        self.cc_conv_tol, self.cc_conv_tol_normt, self.cc_max_cycle = 1e-11, 1e-9, 160
        self.atmlst = None
        self.result = None
        self._converged = False

    @property
    def converged(self):
        return self._converged

    @property
    def e_tot(self):
        return None if self.result is None else self.result.energy

    def __call__(self, mol_or_geom):
        from electrolites.dfccsd import DFCCSD
        from electrolites.dfuccsd import DFUCCSD

        self._converged = False
        # Optimizers may mutate the same Mole instance at every step.
        if isinstance(mol_or_geom, gto.MoleBase):
            mol = mol_or_geom.copy()
        else:
            mol = self.mol.set_geom_(mol_or_geom, inplace=False)
        if (mol.nelec != self.mol.nelec or
                not np.array_equal(mol.atom_charges(), self.mol.atom_charges())):
            raise ValueError('keep the same atoms, charge and spin during a scan')
        mf = copy(self.base)
        if getattr(mf, 'with_df', None) is not None:
            mf.with_df = copy(mf.with_df)
        mf.chkfile = None
        dm0 = None
        if mf.converged and np.array_equal(mol.ao_loc, self.mol.ao_loc):
            dm0 = mf.make_rdm1()
        mf.reset(mol)
        mf.kernel(dm0=dm0)
        if not mf.converged:
            raise RuntimeError('HF did not converge at the new geometry')
        cls = DFUCCSD if mf.istype('UHF') or mf.istype('ROHF') else DFCCSD
        mc = cls(mf, frozen=self.frozen, auxbasis=self.auxbasis)
        mc.conv_tol, mc.conv_tol_normt = self.cc_conv_tol, self.cc_conv_tol_normt
        mc.max_cycle = self.cc_max_cycle
        mc.kernel()
        result = kernel(mc, nroots=self.nroots, tracker=self.tracker, conv_tol=self.conv_tol,
                        z_tol=self.z_tol)
        self.base, self.mol, self.result = mf, mol, result
        self._converged = True
        g = result.gradient
        return result.energy, g if self.atmlst is None else g[self.atmlst]
