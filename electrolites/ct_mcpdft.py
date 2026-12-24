"""Complex-translated MC-PDFT energies (docs/M4_CAS_SRDFT.md).

MC-PDFT replaces the spin polarization of a Kohn-Sham functional by
``zeta = (1 - R)^1/2`` with ``R = 4 Pi/rho^2`` and the on-top pair density Pi.
The translated ('t') functionals set zeta = 0 where R > 1.  The
complex-translated ('ct') ones keep the imaginary zeta: LDA and PBE are
analytic in zeta, their energy is real, and the energy density stays smooth
through R = 1.

    ct_mcpdft.energy(mc, 'ctPBE')      # converged CASSCF/CASCI, CPU or GPU
"""
import numpy as np

from pyscf.mcscf import addons

from electrolites._population import array_module, host

BLOCK = 20000
CUTOFF = 1e-10          # density below which a point is skipped
_FZ20 = 8 / (9 * (2 * 2 ** (1 / 3) - 2))                    # f''(0)


# ----------------------------------------------------------- LDA correlation
def _g_pw92(rs, a, a1, b1, b2, b3, b4):
    xp = array_module(rs)
    x = xp.sqrt(rs)
    return -2 * a * (1 + a1 * rs) * xp.log1p(
        1 / (2 * a * x * (b1 + x * (b2 + x * (b3 + x * b4)))))


def _g_vwn(rs, a, x0, b, c):
    xp = array_module(rs)
    x, q = xp.sqrt(rs), (4 * c - b * b) ** .5
    big, big0 = rs + b * x + c, x0 * x0 + b * x0 + c
    t = xp.arctan(q / (2 * x + b))
    return a * (xp.log(rs / big) + 2 * b / q * t - b * x0 / big0 * (
        xp.log((x - x0) ** 2 / big) + 2 * (b + 2 * x0) / q * t))


def _lda_c(rs, z2, f, kind):
    """Energy per electron for zeta^2 (negative for imaginary zeta)."""
    if kind == 'PW92':
        e0 = _g_pw92(rs, .0310907, .21370, 7.5957, 3.5876, 1.6382, .49294)
        e1 = _g_pw92(rs, .01554535, .20548, 14.1189, 6.1977, 3.3662, .62517)
        ac = -_g_pw92(rs, .0168869, .11125, 10.357, 3.6231, .88026, .49671)
    else:
        e0 = _g_vwn(rs, .0310907, -.10498, 3.72744, 12.9352)
        e1 = _g_vwn(rs, .01554535, -.325, 7.06042, 18.0578)
        ac = _g_vwn(rs, -1 / (6 * np.pi ** 2), -.0047584, 1.13107, 13.0045)
    return e0 + f * (ac / _FZ20 * (1 - z2 * z2) + (e1 - e0) * z2 * z2)


# --------------------------------------------------------- energy densities
def _power_sum(xp, zeta, p):
    """((1 + zeta)^p + (1 - zeta)^p)/2, real for real or imaginary zeta."""
    return .5 * ((1 + zeta) ** p + (1 - zeta) ** p).real


def energy_density(n, sigma, ratio, functional, complex_translation=True):
    """(e_x, e_c) per volume from the density, |grad rho|^2 (None for LDA)
    and R = 4 Pi/rho^2."""
    xp = array_module(n)
    z2 = 1 - ratio
    if not complex_translation:
        z2 = xp.maximum(z2, 0)
    zeta = xp.sqrt(z2.astype(complex))
    rs = (3 / (4 * np.pi * n)) ** (1 / 3)
    f = (_power_sum(xp, zeta, 4 / 3) - 1) / (2 ** (1 / 3) - 1)
    ax = -.75 * (3 / np.pi) ** (1 / 3) * n ** (4 / 3)
    if functional == 'LDA':
        return ax * _power_sum(xp, zeta, 4 / 3), n * _lda_c(rs, z2, f, 'VWN5')
    # PBE.  grad rho_s = (1 +- zeta)/2 grad rho, as in the translated GGA
    kappa, mu, beta, gamma = .804, .06672455060314922 * np.pi ** 2 / 3, \
        .06672455060314922, (1 - np.log(2)) / np.pi ** 2
    s2 = sigma / (4 * (3 * np.pi ** 2) ** (2 / 3) * n ** (8 / 3))
    ex = 0
    for y in (1 + zeta, 1 - zeta):
        # y^(4/3) F(s2 y^(-2/3)), written without a division by y = 0
        p = y ** (2 / 3)
        ex = ex + .5 * ax * (p * p * (1 + kappa) - kappa * p ** 3 / (
            p + mu * s2 / kappa + (abs(p) == 0) * (s2 == 0))).real
    phi = _power_sum(xp, zeta, 2 / 3)
    ec = _lda_c(rs, z2, f, 'PW92')
    ks2 = 4 * (3 * np.pi ** 2 * n) ** (1 / 3) / np.pi
    t2 = sigma / (4 * phi ** 2 * ks2 * n ** 2)
    a = beta / gamma / xp.expm1(-ec / (gamma * phi ** 3))
    h = gamma * phi ** 3 * xp.log1p(
        beta / gamma * t2 * (1 + a * t2) / (1 + a * t2 + (a * t2) ** 2))
    return ex, n * (ec + h)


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


def energy(mc, functional='ctPBE', state=0, grids=None, hybrid='mcscf'):
    """MC-PDFT energy of one state of a converged CASCI/CASSCF.

    Returns ``e_tot``, ``e_classical`` (nuclear, one-electron and Hartree),
    ``e_x``, ``e_c``, ``e_mcscf`` (the wave function energy of the state) and
    ``fraction_complex`` (electrons at points with R > 1, per electron).
    ``PBE0`` is 0.75 E(PBE) + 0.25 E(wave function), as in PySCF.  With
    ``hybrid='exchange'`` only 25 % of e_x is replaced, by the exchange energy
    ``e_x_exact`` of the one-particle density matrix, as in ORCA.
    """
    cplx, xc, hyb = _parse(functional)
    if hybrid not in ('mcscf', 'exchange'):
        raise ValueError("hybrid is 'mcscf' or 'exchange'")
    if hasattr(mc.mol, 'lattice_vectors'):
        raise ValueError('molecules only')
    if mc.ci is None or mc.mo_coeff is None or not np.all(mc.converged):
        raise ValueError('converge the CASSCF or CASCI first')
    dm1s, dm2 = _state(mc, state)
    dm1 = dm1s[0] + dm1s[1]
    mol, mo = mc.mol, host(mc.mo_coeff)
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

    gpu = any(c.__module__ == 'electrolites.casscf_gpu' for c in type(mc).__mro__)
    if grids is None:
        if gpu:
            from gpu4pyscf.dft import gen_grid
        else:
            from pyscf.dft import gen_grid
        grids = gen_grid.Grids(mol)
        grids.level, grids.verbose = 4, 0
    if grids.coords is None:
        grids.build()
    if gpu:
        import cupy as xp
        from electrolites.mcpdft_gpu import _ao_values
    else:
        xp = np
        from pyscf.dft import numint

        def _ao_values(mol, coords, deriv):
            ao = numint.eval_ao(mol, coords, deriv=deriv)
            return ao.reshape(-1, *ao.shape[-2:]).transpose(0, 2, 1)
    coords, weights = xp.asarray(grids.coords), xp.asarray(grids.weights)
    core, act = xp.asarray(core), xp.asarray(act)
    d1, d2 = xp.asarray(dm1), xp.asarray(dm2).reshape(mc.ncas ** 2, -1)
    total = np.zeros(4)
    for g0 in range(0, len(weights), BLOCK):
        g1 = g0 + BLOCK
        ao = _ao_values(mol, coords[g0:g1], int(xc != 'LDA'))
        c0, a0 = core.T @ ao[0], act.T @ ao[0]
        da0 = d1 @ a0
        nc, na = 2 * (c0 * c0).sum(axis=0), (a0 * da0).sum(axis=0)
        n = nc + na
        # core-core, core-active and active-active parts of the on-top density
        pair = (a0[:, None] * a0[None]).reshape(mc.ncas ** 2, -1)
        pi = .25 * nc * nc + .5 * nc * na + .5 * (pair * (d2 @ pair)).sum(axis=0)
        sigma = None
        if xc != 'LDA':
            grad = [4 * (c0 * (core.T @ x)).sum(axis=0) + 2 * (da0 * (act.T @ x)).sum(axis=0)
                    for x in ao[1:4]]
            sigma = sum(x * x for x in grad)
        ok = n > CUTOFF
        n, pi, w = n[ok], pi[ok], weights[g0:g1][ok]
        r = 4 * pi / n ** 2
        ex, ec = energy_density(n, None if sigma is None else sigma[ok], r, xc, cplx)
        total += [float(x) for x in ((w * ex).sum(), (w * ec).sum(), (w * n).sum(),
                                     (w * n * (r > 1)).sum())]
    e_x, e_c, nelec, ncplx = total
    e = (1 - hyb) * (e_cl + e_x + e_c) + hyb * e_wf
    out = {}
    if hyb and hybrid == 'exchange':
        vk = host(mc.get_jk(mol, spins, with_j=False)[1])
        out['e_x_exact'] = -.5 * float(np.sum(vk * spins))
        e = e_cl + (1 - hyb) * e_x + hyb * out['e_x_exact'] + e_c
    return {**out, 'e_tot': float(e), 'e_classical': e_cl, 'e_x': float(e_x), 'e_c': float(e_c),
            'e_mcscf': e_wf, 'fraction_complex': float(ncplx / nelec)}
