"""Complex-translated MC-PDFT energies (docs/M4_CAS_SRDFT.md).

MC-PDFT replaces the spin polarization of a Kohn-Sham functional by
``zeta = (1 - R)^1/2`` with ``R = 4 Pi/rho^2`` and the on-top pair density Pi.
The translated ('t') functionals set zeta = 0 where R > 1.  The
complex-translated ('ct') ones keep the imaginary zeta: LDA and PBE are
analytic in zeta, their energy is real, and the energy density stays smooth
through R = 1.

    ct_mcpdft.energy(mc, 'ctPBE')      # converged CASSCF/CASCI, CPU or GPU
    ct_mcpdft.ci_energies(mc, 'ctPBE') # linearized Hamiltonian (CI-ctPBE)

The short-range functionals of ``cas_srdft`` are translated in the same way,
see ``CASsrDFT.translated``.
"""
import numpy as np

from pyscf.mcscf import addons
from scipy.special import erf

from electrolites._population import array_module, host

BLOCK = 20000
CUTOFF = 1e-10          # density below which a point is skipped
_FZ20 = 8 / (9 * (2 * 2 ** (1 / 3) - 2))                    # f''(0)


# ----------------------------------------------------------- LDA correlation
def _g_pw92(rs, a, a1, b1, b2, b3, b4, *, ops=None):
    xp = array_module(rs) if ops is None else ops
    x = xp.sqrt(rs)
    return -2 * a * (1 + a1 * rs) * xp.log1p(
        1 / (2 * a * x * (b1 + x * (b2 + x * (b3 + x * b4)))))


def _g_vwn(rs, a, x0, b, c, *, ops=None):
    xp = array_module(rs) if ops is None else ops
    x, q = xp.sqrt(rs), (4 * c - b * b) ** .5
    big, big0 = rs + b * x + c, x0 * x0 + b * x0 + c
    t = xp.arctan(q / (2 * x + b))
    return a * (xp.log(rs / big) + 2 * b / q * t - b * x0 / big0 * (
        xp.log((x - x0) ** 2 / big) + 2 * (b + 2 * x0) / q * t))


def _lda_c(rs, z2, f, kind, *, ops=None):
    """Energy per electron for zeta^2 (negative for imaginary zeta).  'PW92' has
    the rounded prefactors of the article, as the short-range functionals of
    libxc; 'PW92mod' those of PBE."""
    if kind == 'PW92':
        e0 = _g_pw92(rs, .031091, .21370, 7.5957, 3.5876, 1.6382, .49294, ops=ops)
        e1 = _g_pw92(rs, .015545, .20548, 14.1189, 6.1977, 3.3662, .62517, ops=ops)
        ac = -_g_pw92(rs, .016887, .11125, 10.357, 3.6231, .88026, .49671, ops=ops)
    elif kind == 'PW92mod':
        e0 = _g_pw92(rs, .0310907, .21370, 7.5957, 3.5876, 1.6382, .49294, ops=ops)
        e1 = _g_pw92(rs, .01554535, .20548, 14.1189, 6.1977, 3.3662, .62517, ops=ops)
        ac = -_g_pw92(rs, .0168869, .11125, 10.357, 3.6231, .88026, .49671, ops=ops)
    else:
        e0 = _g_vwn(rs, .0310907, -.10498, 3.72744, 12.9352, ops=ops)
        e1 = _g_vwn(rs, .01554535, -.325, 7.06042, 18.0578, ops=ops)
        ac = _g_vwn(rs, -1 / (6 * np.pi ** 2), -.0047584, 1.13107, 13.0045, ops=ops)
    return e0 + f * (ac / _FZ20 * (1 - z2 * z2) + (e1 - e0) * z2 * z2)


# ------------------------------------------------- short-range uniform gas
_ALPHA = (4 / (9 * np.pi)) ** (1 / 3)
B0 = .784949                    # b0/rs, Eq. (31) of Paziani et al.


def _lr_correlation(rs, z2, ys, ec, phi, mu):
    """Correlation energy per electron with erf(mu r)/r, Eq. (26) of S. Paziani
    et al., Phys. Rev. B 73, 155111; ``ys`` = 1 +- zeta, ``ec`` the Coulomb one."""
    pi, ar2 = np.pi, 5 * _ALPHA ** 2 * rs ** 2
    g0 = .5 * (1 + .0207 * rs + .08193 * rs ** 2 - .01277 * rs ** 3
               + .001859 * rs ** 4) * np.exp(-.7524 * rs)

    def curvature(r):
        return 2 ** (5 / 3) * (1 - .02267 * r) / (
            5 * _ALPHA ** 2 * r ** 2 * (1 + .4319 * r + .04 * r ** 2))

    par = sum(y ** 2 / 4 * curvature(rs * (2 / y) ** (1 / 3)) for y in ys)
    d2 = np.exp(-.547 * rs) * (-.388 / rs + .676)
    d3 = np.exp(-.31 * rs) * (-4.95 / rs ** 2 + 1 / rs)
    phi8 = .5 * sum(y ** (8 / 3) for y in ys)
    c2 = -3 * (1 - z2) * (g0 - .5) / (8 * rs ** 3)
    c3 = -(1 - z2) * g0 / ((2 * pi) ** .5 * rs ** 3)
    c4 = -9 / (64 * rs ** 3) * (par + (1 - z2) * d2 - phi8 / ar2)
    c5 = -9 / (40 * (2 * pi) ** .5 * rs ** 3) * (par + (1 - z2) * d3)
    a, c, d = 5.84605, 3.91744, 3.44851
    b = d - 3 * pi * _ALPHA / (4 * np.log(2) - 4)
    x = mu * rs ** .5 / phi
    q = 2 * (np.log(2) - 1) / pi ** 2 * np.log(
        (1 + x * (a + x * (b + x * c))) / (1 + x * (a + x * d)))
    # u = (b0 mu)^2; the terms a_i mu^n of the paper, grouped by C_i
    u = (B0 * rs * mu) ** 2
    return (phi ** 3 * q + (4 * u ** 3 + u ** 4) * (c2 / mu ** 2 + c3 / mu ** 3)
            + u ** 4 * (c4 / mu ** 4 + c5 / mu ** 5)
            + (6 * u ** 2 + 4 * u ** 3 + u ** 4) * ec) / (1 + u) ** 4


def _erfc_exchange(a):
    """Attenuation of the uniform-gas exchange, a = mu/(2 k_F)."""
    z = .5 / a
    small = abs(z) < 1
    zs, series, fact = np.where(small, z, 0) ** 2, 0, 1.
    for k in range(1, 18):
        fact *= -k
        series = series - 2 * zs ** k / (fact * (2 * k + 1) * (k + 2) * (k + 1))
    b = np.where(small, .5, a)
    full = 1 - 8 / 3 * b * (np.sqrt(np.pi) * erf(.5 / b) + (2 * b - 4 * b ** 3)
                            * np.exp(-.25 / b ** 2) - 3 * b + 4 * b ** 3)
    return np.where(small, series, full)


def _gws_enhancement(a):
    """b(a) of the Goll-Werner-Stoll exchange, divided by its value at 0."""
    x = np.where(abs(a) < 1.5, a, 1.5)
    x2, decay = x * x, np.exp(-.25 / (x * x))
    num = 2 * x2 * (72 * x2 - 7) - (1 + 22 * x2 + 144 * x2 ** 2) * decay
    den = 864 * x2 ** 2 * (1 - 2 * x2) * decay + 54 * x2 * (
        32 * x2 ** 2 - 24 * x2 - 3 + 8 * np.sqrt(np.pi) * x * erf(.5 / x))
    b = np.where(abs(a) < 1.5, num / den, 1 / (72 * a * a) - 1 / (17280 * a ** 4))
    return 81 / 7 * b * np.exp(-19 * a * a)


# --------------------------------------------------------- energy densities
def _translate(n, sigma, ratio, functional, mu=0, correlation='VWN5'):
    """(e_x, e_c) per volume.  Analytic in all arguments: the terms of 1 + zeta
    and 1 - zeta enter symmetrically, so only zeta^2 = 1 - R matters.
    A range parameter ``mu`` > 0 selects the short-range functional."""
    xp = array_module(n)
    z2 = 1 - ratio
    zeta = xp.sqrt(z2.astype(complex))
    ys = 1 + zeta, xp.where(abs(ratio) < 1e-30, 1e-30, ratio) / (1 + zeta)
    third = 1 / 3
    rs = (3 / (4 * np.pi * n)) ** third

    def mean(p):
        return .5 * (ys[0] ** p + ys[1] ** p)

    f = (mean(4 / 3) - 1) / (2 ** third - 1)
    ax = -.75 * (3 / np.pi) ** third * n ** (4 / 3)
    kf = (3 * np.pi ** 2 * n) ** third
    if functional != 'LDA':
        correlation = 'PW92' if mu else 'PW92mod'
    ec0 = ec = _lda_c(rs, z2, f, correlation)
    phi = mean(2 / 3)
    if mu:
        ec = ec0 - _lr_correlation(rs, z2, ys, ec0, phi, mu)
    # PBE.  grad rho_s = (1 +- zeta)/2 grad rho, as in the translated GGA
    kappa, beta, gamma = .804, .06672455060314922, (1 - np.log(2)) / np.pi ** 2
    ex = 0
    for y in ys:
        p = y ** (2 / 3)
        part = .5 * ax * p * p
        a = mu / (2 * kf * y ** third) if mu else None
        if mu:
            part = part * _erfc_exchange(a)
        if functional != 'LDA':
            b = beta * np.pi ** 2 / 3 * (_gws_enhancement(a) if mu else 1)
            s2 = sigma / (4 * kf ** 2 * n ** 2 * p)
            part = part * (1 + kappa * b * s2 / (kappa + b * s2))
        ex = ex + part
    if functional == 'LDA':
        return ex, n * ec
    if mu:
        # beta (e_c^sr/e_c)^2.78, which goes to zero with e_c^sr.  Far on the
        # imaginary side the ratio can be negative; beta stays zero there
        q = ec / ec0
        beta = beta * xp.where(q.real > 0, q, 0) ** 2.78
        safe = xp.where(q.real > 0, ec, -1.)
    else:
        safe = ec
    t2 = sigma * np.pi / (16 * phi ** 2 * kf * n ** 2)
    a = beta / gamma / xp.expm1(-safe / (gamma * phi ** 3))
    h = gamma * phi ** 3 * xp.log1p(
        beta / gamma * t2 * (1 + a * t2) / (1 + a * t2 + (a * t2) ** 2))
    return ex, n * (ec + h)


def energy_density(n, sigma, ratio, functional, complex_translation=True, mu=0,
                   correlation='VWN5'):
    """(e_x, e_c) per volume from the density, |grad rho|^2 (None for LDA)
    and R = 4 Pi/rho^2.  ``mu`` > 0: short-range LDA or PBE (host arrays), the
    former with the uniform-gas ``correlation`` 'PW92' or 'VWN5'."""
    if not complex_translation:
        ratio = array_module(n).minimum(ratio, 1)
    return tuple(e.real for e in _translate(n, sigma, ratio, functional, mu, correlation))


def energy_derivatives(n, sigma, ratio, functional, complex_translation=True, mu=0,
                       correlation='VWN5'):
    """[(e, de/dn, de/dsigma, de/dR)] of exchange and correlation.

    The derivatives are Cauchy integrals over a circle of 2 % of the variable:
    eight points, of which conjugation leaves four, reach 1e-12."""
    xp = array_module(n)
    unclipped = ratio
    if not complex_translation:
        ratio = xp.minimum(ratio, 1)
    args = [n, sigma, xp.maximum(ratio, 1e-12)]
    out = [[e.real] for e in _translate(*args, functional, mu, correlation)]
    for k, x in enumerate(args):
        if x is None:
            for o in out:
                o.append(None)
            continue
        radius = .02 * (xp.maximum(x, 1e-14 * n ** (8 / 3)) if k == 1 else x)
        total = [0, 0]
        for j in range(4):
            w = np.exp(1j * np.pi * (2 * j + 1) / 8)
            shifted = [v if v is None else v.astype(complex) for v in args]
            shifted[k] = x + radius * w
            for i, e in enumerate(_translate(*shifted, functional, mu, correlation)):
                total[i] = total[i] + (e * w.conjugate()).real
        for o, t in zip(out, total):
            d = t / (4 * radius)
            o.append(xp.where(unclipped < 1, d, 0) if k == 2 and not complex_translation else d)
    return out


# ------------------------------------------------------------------ driver
_FUNCTIONALS = {'LDA': ('LDA', 0.), 'PBE': ('PBE', 0.), 'PBE0': ('PBE', .25)}


def _parse(name):
    low = str(name).lower()
    for prefix in ('ct', 't'):
        if low.startswith(prefix) and low[len(prefix):].upper() in _FUNCTIONALS:
            return (prefix == 'ct', *_FUNCTIONALS[low[len(prefix):].upper()])
    raise ValueError(f'functional {name}: use ctLDA, ctPBE, ctPBE0, tLDA, tPBE or tPBE0')


def _state(mc, state):
    """Active density matrices of one state."""
    fs, ci = mc.fcisolver, mc.ci
    if isinstance(fs, addons.StateAverageMixFCISolver):
        raise ValueError('averages over different spins are not supported')
    if isinstance(fs, addons.StateAverageFCISolver):
        fs = fs.undo_state_average()
    several = isinstance(ci, (list, tuple))
    if not 0 <= state < (len(ci) if several else 1):
        raise ValueError('state outside the computed roots')
    c = ci[state] if several else ci
    dm1s = host(fs.make_rdm1s(c, mc.ncas, mc.nelecas))
    return dm1s, host(fs.make_rdm12(c, mc.ncas, mc.nelecas)[1])


def _ao(gpu, mol, coords, deriv):
    if gpu:
        from electrolites.mcpdft_gpu import _ao_values
        return _ao_values(mol, coords, deriv)
    from pyscf.dft import numint
    ao = numint.eval_ao(mol, coords, deriv=deriv)
    return ao.reshape(-1, *ao.shape[-2:]).transpose(0, 2, 1)


def _is_gpu(mc):
    return any(c.__module__ == 'electrolites.casscf_gpu' for c in type(mc).__mro__)


def _grids(mc, grids):
    if grids is None:
        if _is_gpu(mc):
            from gpu4pyscf.dft import gen_grid
        else:
            from pyscf.dft import gen_grid
        grids = gen_grid.Grids(mc.mol)
        grids.level, grids.verbose = 4, 0
    if grids.coords is None:
        grids.build()
    return grids


def on_top_xc(mc, mo, dm1, dm2, grids, functional, complex_translation=True, mu=0,
              correlation='VWN5', scale_x=1., potential=False, *, gpu=None):
    """Integrals of a translated functional for active density matrices.

    Returns ``(e_x, e_c, electrons, electrons at R > 1)``, ``e_x`` unscaled.
    With ``potential`` also the derivatives of ``scale_x e_x + e_c`` in the
    active space: ``u[t, u]`` with respect to dm1 and ``w[t, u, v, w]`` with
    respect to dm2/2, for a fixed core."""
    gpu = _is_gpu(mc) if gpu is None else gpu
    ncas = mc.ncas
    if gpu:
        import cupy as xp
    else:
        xp = np
    mol, gga = mc.mol, functional != 'LDA'
    mo = xp.asarray(host(mo))
    core, act = mo[:, :mc.ncore], mo[:, mc.ncore:mc.ncore + ncas]
    coords, weights = xp.asarray(grids.coords), xp.asarray(grids.weights)
    d1, d2 = xp.asarray(dm1), xp.asarray(dm2).reshape(ncas ** 2, -1)
    total = np.zeros(4)
    u, wmat = xp.zeros((ncas, ncas)), xp.zeros((ncas ** 2, ncas ** 2))
    for g0 in range(0, len(weights), BLOCK):
        g1 = g0 + BLOCK
        ao = _ao(gpu, mol, coords[g0:g1], int(gga))
        c0, a0 = core.T @ ao[0], act.T @ ao[0]
        da0 = d1 @ a0
        nc, na = 2 * (c0 * c0).sum(axis=0), (a0 * da0).sum(axis=0)
        n = nc + na
        # core-core, core-active and active-active parts of the on-top density
        pair = (a0[:, None] * a0[None]).reshape(ncas ** 2, -1)
        pi = .25 * nc * nc + .5 * nc * na + .5 * (pair * (d2 @ pair)).sum(axis=0)
        sigma = grad = None
        if gga:
            da = [act.T @ x for x in ao[1:4]]
            grad = [4 * (c0 * (core.T @ x)).sum(axis=0) + 2 * (da0 * y).sum(axis=0)
                    for x, y in zip(ao[1:4], da)]
            sigma = sum(x * x for x in grad)
        ok = n > CUTOFF
        n, pi, w = n[ok], pi[ok], weights[g0:g1][ok]
        sigma = sigma[ok] if gga else None
        r = 4 * pi / n ** 2
        args = [n, sigma, r]
        if mu:                                  # short-range parts: host only
            args = [x if x is None else host(x) for x in args]
        args += [functional, complex_translation, mu, correlation]
        if potential:
            x, c = energy_derivatives(*args)
            ex, ec = xp.asarray(x[0]), xp.asarray(c[0])
            vn, vs, vr = (None if a is None else w * xp.asarray(scale_x * a + b)
                          for a, b in zip(x[1:], c[1:]))
            vp = 4 * vr / n ** 2                # dE/dPi at fixed density
            a0, pair = a0[:, ok], pair[:, ok]
            half = .5 * (vn - 2 * r * vr / n + .5 * nc[ok] * vp) * a0
            if gga:
                half += 2 * vs * sum(g[ok] * y[:, ok] for g, y in zip(grad, da))
            u += half @ a0.T + a0 @ half.T
            wmat += (pair * vp) @ pair.T
        else:
            ex, ec = (xp.asarray(e) for e in energy_density(*args))
        total += [float(x) for x in ((w * ex).sum(), (w * ec).sum(), (w * n).sum(),
                                     (w * n * (r > 1)).sum())]
    if potential:
        return total, host(u), host(wmat).reshape((ncas,) * 4)
    return total


def check_spin(fcisolver, cis, norb, nelec):
    """Reject states that ``fix_spin_`` left in another spin: PySCF only raises
    their energy, so they can converge as roots of the wanted spin."""
    target = getattr(fcisolver, 'ss_value', None)
    if target is None:
        return
    from pyscf.fci import spin_op
    for c in cis:
        ss = spin_op.spin_square0(host(c), norb, nelec)[0]
        if abs(ss - target) > 1e-4:
            raise ValueError(f'a state has <S^2> = {ss:.4f}, not {target} of fix_spin_')


def solve_linearized(mc, h1, eri, e0, nroots):
    """Lowest eigenstates of e0 + h1 + eri/2 with the CI solver of ``mc``."""
    fs = mc.fcisolver
    if isinstance(fs, addons.StateAverageFCISolver):
        fs = fs.undo_state_average()
    fs = fs.copy()
    fs.nroots, fs.conv_tol, fs.max_cycle = nroots, 1e-11, 300
    fs.lindep = min(fs.lindep, 1e-20)
    e, ci = fs.kernel(h1, eri, mc.ncas, mc.nelecas, ecore=e0)
    if not np.all(fs.converged):
        raise RuntimeError('the linearized CI did not converge')
    e, ci = np.atleast_1d(np.asarray(e, dtype=float)), list(ci) if nroots > 1 else [ci]
    if len(e) < nroots:
        raise ValueError('the active space has fewer states than requested')
    check_spin(fs, ci, mc.ncas, mc.nelecas)
    return e, ci


def _checked(mc, functional, hybrid):
    cplx, xc, hyb = _parse(functional)
    if hybrid not in ('mcscf', 'exchange', 'spinfree'):
        raise ValueError("hybrid is 'mcscf', 'exchange' or 'spinfree'")
    if hasattr(mc.mol, 'lattice_vectors'):
        raise ValueError('molecules only')
    if mc.ci is None or mc.mo_coeff is None or not np.all(mc.converged):
        raise ValueError('converge the CASSCF or CASCI first')
    check_spin(mc.fcisolver, mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci],
               mc.ncas, mc.nelecas)
    return cplx, xc, hyb


def energy(mc, functional='ctPBE', state=0, grids=None, hybrid='mcscf', *,
           density_fit=None, device=None):
    """MC-PDFT energy of one state of a converged CASCI/CASSCF.

    Returns ``e_tot``, ``e_classical`` (nuclear, one-electron and Hartree),
    ``e_x``, ``e_c``, ``e_mcscf`` (the wave function energy of the state) and
    ``fraction_complex`` (electrons at points with R > 1, per electron).
    ``PBE0`` is 0.75 E(PBE) + 0.25 E(wave function), as in PySCF.  With
    ``hybrid='exchange'`` only 25 % of e_x is replaced, by the exchange energy
    ``e_x_exact`` of the alpha and beta density matrices, and with 'spinfree' by
    -1/4 Tr D K[D] of the total one (Helmich-Paris et al., and ORCA).

    With a host DF-CASSCF reference, density_fit=mc.with_df contracts
    occupied-space factors for every Coulomb and exchange term. The
    optional device='gpu' evaluates these and the on-top grid on CUDA.
    By default follow the reference solver and its integral backend.
    """
    cplx, xc, hyb = _checked(mc, functional, hybrid)
    if device not in (None, 'cpu', 'gpu'):
        raise ValueError("device must be 'cpu' or 'gpu'")
    gpu = _is_gpu(mc) if device is None else device == 'gpu'
    dm1s, dm2 = _state(mc, state)
    dm1 = dm1s[0] + dm1s[1]
    mo = host(mc.mo_coeff)
    exchange = hybrid if hyb and hybrid != 'mcscf' else None
    if density_fit is not None:
        from ._ct_fit import terms
        e_cl, e_wf, ex = terms(mc, density_fit, dm1s, dm2, exchange, gpu)
    else:
        e_cl, e_wf, ex = _state_terms(mc, mo, dm1s, dm2, exchange)
    e_x, e_c, nelec, ncplx = on_top_xc(mc, mo, dm1, dm2, _grids(mc, grids), xc, cplx, gpu=gpu)
    e = (1 - hyb) * (e_cl + e_x + e_c) + hyb * e_wf
    out = {}
    if exchange:
        out['e_x_exact'] = ex
        e = e_cl + (1 - hyb) * e_x + hyb * ex + e_c
    return {**out, 'e_tot': float(e), 'e_classical': e_cl, 'e_x': float(e_x), 'e_c': float(e_c),
            'e_mcscf': e_wf, 'fraction_complex': float(ncplx / nelec)}


def _state_terms(mc, mo, dm1s, dm2, exchange):
    """Use the integral backend of the CASCI or CASSCF reference."""
    mol = mc.mol
    dm1 = dm1s[0] + dm1s[1]
    nocc = mc.ncore + mc.ncas
    core, act = mo[:, :mc.ncore], mo[:, mc.ncore:nocc]
    spins = np.array([core @ core.T + act @ d @ act.T for d in dm1s])
    dm = spins[0] + spins[1]
    h, vj = host(mc.get_hcore()), host(mc.get_jk(mol, dm, with_k=False)[0])
    e_cl = float(mc.energy_nuc() + np.sum(h * dm) + .5 * np.sum(vj * dm))
    h1, e_core = mc.h1e_for_cas(mo)
    from pyscf import ao2mo
    eri = ao2mo.restore(1, host(mc.get_h2cas(mo)), mc.ncas)
    e_wf = float(e_core + np.sum(host(h1) * dm1) + .5 * np.sum(eri * dm2))

    ex = 0.
    if exchange:
        d = spins if exchange == 'exchange' else np.array([dm, dm]) / 2
        vk = host(mc.get_jk(mol, d, with_j=False)[1])
        ex = -.5 * float(np.sum(vk * d))
    return e_cl, e_wf, ex


def ci_energies(mc, functional='ctPBE', grids=None, hybrid='mcscf', *, nroots=None):
    """(energies, CI vectors) of the MC-PDFT energy linearized in the density,
    its gradient and the on-top density about the (state-averaged) CASSCF or
    CASCI density, CI-ctPBE etc.  The Hamiltonian is diagonalized in the full
    active space. By default the number of states equals the size of the
    average. Set ``nroots`` to request more or fewer orthogonal eigenvectors
    of the same linearization. For ``hybrid`` use 'mcscf' or 'spinfree',
    see :func:`energy`."""
    cplx, xc, hyb = _checked(mc, functional, hybrid)
    if hyb and hybrid == 'exchange':
        raise ValueError("the linearized hybrid is spin free: 'mcscf' or 'spinfree'")
    fs = mc.fcisolver
    if isinstance(fs, addons.StateAverageMixFCISolver):
        raise ValueError('averages over different spins are not supported')
    averaged = isinstance(fs, addons.StateAverageFCISolver)
    if not averaged and isinstance(mc.ci, (list, tuple)) or isinstance(
            fs, addons.StateSpecificFCISolver):
        raise ValueError('a ground state or a state average is expected')
    if nroots is None:
        nroots = len(fs.weights) if averaged else 1
    if (isinstance(nroots, bool) or not isinstance(nroots, (int, np.integer))
            or nroots < 1):
        raise ValueError('nroots must be a positive integer')
    dm1, dm2 = (host(x) for x in fs.make_rdm12(mc.ci, mc.ncas, mc.nelecas))
    mol, mo = mc.mol, host(mc.mo_coeff)
    core, act = mo[:, :mc.ncore], mo[:, mc.ncore:mc.ncore + mc.ncas]
    dm = 2 * core @ core.T + act @ dm1 @ act.T
    h, vj = host(mc.get_hcore()), host(mc.get_jk(mol, dm, with_k=False)[0])
    scale, e_k, v = 1 - hyb, 0., vj
    if hyb and hybrid == 'spinfree':
        k = host(mc.get_jk(mol, dm, with_j=False)[1])
        e_k, v = -.25 * hyb * float(np.sum(k * dm)), vj - .5 * hyb * k
    total, u, w = on_top_xc(mc, mo, dm1, dm2, _grids(mc, grids), xc, cplx, scale_x=scale
                            if hybrid == 'spinfree' else 1., potential=True)
    e_x, e_c = total[:2]
    if hyb and hybrid == 'spinfree':
        e_x = scale * e_x + e_k
    one = act.T @ v @ act + u
    # expansion point: E[dm] - derivative . dm
    e0 = float(mc.energy_nuc() + np.sum(h * dm) + .5 * np.sum(vj * dm)) + e_x + e_c \
        - np.sum((act.T @ h @ act + one) * dm1) - .5 * np.sum(w * dm2)
    one = act.T @ h @ act + one
    if hyb and hybrid == 'mcscf':
        from pyscf import ao2mo
        h1, e_core = mc.h1e_for_cas(mo)
        eri = ao2mo.restore(1, host(mc.get_h2cas(mo)), mc.ncas)
        one, w = (1 - hyb) * one + hyb * host(h1), (1 - hyb) * w + hyb * eri
        e0 = (1 - hyb) * e0 + hyb * float(e_core)
    return solve_linearized(mc, one, w, e0, int(nroots))
