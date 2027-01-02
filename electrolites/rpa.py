"""Density-fitted direct RPA: energy, densities and nuclear gradients.

The reference is a converged RHF/RKS or UHF/UKS object of PySCF or GPU4PySCF.
The total energy is the exact-exchange (HF) energy of the reference orbitals
plus

    E_c = 1/2pi sum_k w_k tr phi[Q(iw_k)],     phi(s) = ln(1 + s) - s,
    Q_PQ(iw) = 2 sum_s sum_ia B^P_ia B^Q_ia D_ia / (D_ia^2 + w^2),

with D_ia = e_a - e_i.  Sigma-functionals subtract H(s) from phi(s).
``docs/M3_RPA.md`` has the Lagrangian, the supported range and the checks.

    mp = electrolites.rpa.RPA(mf, frozen=1).run()
    mp.e_tot, mp.quadrature_report()
    mp.make_rdm1(), mp.dip_moment(), mp.gradient()
"""
import numpy as np

from pyscf import lib
from pyscf.lib import logger

from ._population import array_module, host

GAP_WARN = 1e-2
#: Nodes of h(sigma), H = integral of h. S1 and S2: J. Chem. Phys. 157, 114105
#: (2022), supplement. W1 to W3: ibid. 155, 134111 (2021), tables V and VI.
#: P1: ibid. 154, 014104 (2021), table VII.
_X = (0, 1e-5, 1e-4, 1e-3, 2.15443469e-3, 4.64158883e-3, 1e-2,
      .0146779926762, .0215443469003, .0316227766017, .0464158883361,
      .0681292069058, .1, .158489319246, .251188643151, .398107170553,
      .63095734448, 1.)
_X_PBE0 = _X + (2.61015721568, 10., 21.5443469)
_X_PBE = _X + (2.37137370566, 5.62341325, 15.3992652606, 31.6227766)
_X_W = tuple(10.**(k / 12) for k in (-60, -48, -44, -40, -36, -33, -30, -27, -24, -21, -18,
                                    -15, -12, -9, -6, -3, 0, 3))
_X_W0 = (0,) + _X_W + (10**(5 / 12), 10., 10**(4 / 3))
_X_W = (0,) + _X_W + (10**.5, 10**.75, 10**(19 / 16), 10**1.5)
_X_P1 = (0, 1e-4, 1e-3, 1e-2, 10**-1.5, .1, 10**-.75, 10**-.5, 10**-.25, 1., 10**(1 / 3),
         10**(2 / 3), 10.)
SIGMA = {
    'PBE_S1': (_X_PBE, (
        0, 0, -4.93740326815e-05, -0.00136110637329, -0.00506905111755,
        -0.012741122293, -0.0220144968504, -0.0239939034695, -0.043638641629,
        -0.117890214262, -0.141123921668, 0.086552487674, 0.179390274565,
        0.269368658116, 0.0785040456996, 0.0490248637276, -0.111571911794,
        -0.0197712184164, -0.0197716870218, -0.0372253617253, 0, 0)),
    'PBE_S2': (_X_PBE, (
        0, 0, -0.000156157535801, -0.0036519900327, -0.0108302033233,
        -0.0203436953346, -0.0214330355346, 0.000109617244934,
        0.00813969827075, -0.0701367130014, -0.162002361715, 0.0337288711362,
        0.140348429629, 0.271234417677, 0.078073275124, 0.0436066976238,
        -0.106097689688, -0.0133141637069, -0.0133143525246, -0.0430994711278,
        0, 0)),
    'PBE0_S1': (_X_PBE0, (
        0, 0, -0.000149500660756, -0.00353017276233, -0.0109810247734,
        -0.0231246943777, -0.0268999962858, -0.000634751994007, 0.011879289247,
        -0.0473431931326, -0.0817589390539, 0.0125726011069, 0.108028492092,
        0.193548206759, 0.0358395561305, -0.0497714974829, 0.0341059348835,
        0.0341050720155, 0.0785549033229, 0, 0)),
    'PBE0_S2': (_X_PBE0, (
        0, 0, -4.31405252048e-05, -0.00182874853131, -0.00852003132762,
        -0.0218177403992, -0.0305777654735, -0.00870882903969, 0.0137878988102,
        -0.028435200744, -0.0798812002431, -0.00334010771574, 0.0934182748715,
        0.204960802253, 0.0213204380281, -0.0401220283037, 0.0321629738336,
        0.0321618301891, 0.0808763912948, 0, 0)),
    'PBE0_W1': (_X_W0, (
        0, 0, -0.0001635941, -0.0006796447, -0.0020630557, -0.0053848774, -0.0103458407,
        -0.016841463, -0.0204773827, -0.0136547636, -0.0061554472, -0.0734864625,
        0.0082409049, 0.1179405427, 0.1493676149, -0.0403837739, -0.0056605178, 0.05523743,
        0.0392254426, 0.0899646367, 0, 0)),
    'PBE0_W2': (_X_W0, (
        0, 0, -0.0001552544, -0.0006489477, -0.0019861514, -0.0051654378, -0.0097634067,
        -0.0155019713, -0.0183159815, -0.0123715075, -0.0119942071, -0.0776734013,
        -0.0270464212, 0.1589725018, 0.114510415, 0.0061261603, -0.0313160655, 0.062558755,
        0.0526770807, 0.0874274503, 0, 0)),
    'PBE0_W3': (_X_W0, (
        0, 0, -0.0001555055, -0.0006391589, -0.001902261, -0.0048177015, -0.0089383785,
        -0.0147466527, -0.0207561524, -0.021410497, -0.0057024465, 0.0318406435,
        0.0523437202, 0.0557364536, 0.0879397054, -0.0870763797, -0.0087773677, 0.0462748,
        0.059654314, 0.1314932638, 0, 0)),
    'B3LYP_W1': (_X_W0, (
        0, 0, -0.0001372199, -0.0005641744, -0.0016952601, -0.00445126, -0.0088195069,
        -0.0152445457, -0.0209493408, -0.0208768163, -0.0208621661, -0.0825623626,
        0.0390526594, 0.1526919164, 0.1200697238, -0.0114296676, -0.0343949423, 0.04620382,
        0.0326800355, 0.0610967959, 0, 0)),
    'TPSS_W1': (_X_W, (
        0, 0, 0.0001467987, 0.0005748789, 0.0015405513, 0.0031489264, 0.0036107223,
        0.000735869, -0.0090109656, -0.0307032486, -0.0682643373, -0.089105279,
        0.0994712453, 0.2053601, 0.0513852204, 0.0632811675, -0.0890738739, -0.069038095,
        0.002727413, -0.0472452045, 0.0265078785, 0, 0)),
    'PBE_W1': (_X_W, (
        0, 0, 1.46842e-05, 3.55947e-05, -3.71193e-05, -0.0006413609, -0.0025521622,
        -0.0067023541, -0.0134545321, -0.0242715093, -0.0461787576, -0.0896767886,
        0.0342837411, 0.2249518545, 0.1243760292, 0.0564118373, -0.1019428568, -0.01613392,
        -0.0127751725, -0.0153560581, -0.0290083966, 0, 0)),
    'PBE_P1': (_X_P1, (
        0, -5.88572e-05, -.0006644983, -.011805792, -.0157084451, .176098505, .0981455147,
        -.0362832449, -.0424717837, -.0494407477, -.0094903472, .0047735285, 0)),
}


# ------------------------------------------------------------ correlation
def quadrature(nw=40, x0=.5):
    """Gauss-Legendre nodes and weights scaled to [0, inf)."""
    from pyscf.gw.rpa import _get_scaled_legendre_roots
    if int(nw) != nw or nw < 1 or not x0 > 0:
        raise ValueError('expected a positive number of points and scale')
    return _get_scaled_legendre_roots(int(nw), x0)


def _spline(sigma):
    """h(sigma) as a piecewise cubic polynomial between the first and last node."""
    from scipy.interpolate import CubicSpline, PchipInterpolator, PPoly
    x, y = (np.array(v, dtype=float) for v in SIGMA[sigma])
    if sigma != 'PBE_P1':
        return PchipInterpolator(x, y)
    # linear up to the second node, then a cubic spline with this slope and zero at the end
    slope = y[1] / x[1]
    h = CubicSpline(x[1:], y[1:], bc_type=((1, slope), (1, 0.)))
    return PPoly(np.hstack([[[0.], [0.], [slope], [0.]], h.c]), x)


def _trace(q, sigma, deriv):
    """tr phi(Q) and the matrix phi'(Q)."""
    xp = array_module(q)
    one = xp.eye(len(q))
    if sigma is None:
        low = xp.linalg.cholesky(one + q)
        e = 2 * xp.log(xp.diag(low)).sum() - xp.trace(q)
        return float(e), xp.linalg.inv(one + q) - one if deriv else None
    s, v = xp.linalg.eigh(q)
    s = s.clip(0)
    if sigma == 'second-order':             # direct MP2, for checks
        phi, dphi = -.5 * s**2, -s
    else:
        h = _spline(sigma)
        # h vanishes at and beyond the last node, H stays constant
        t = host(s).clip(0, h.x[-1])
        phi = xp.log(1 + s) - s - xp.asarray(h.antiderivative()(t))
        dphi = 1 / (1 + s) - 1 - xp.asarray(h(t))
    return float(phi.sum()), (v * dphi) @ v.T if deriv else None


def correlation(b, gap, fac, grid, sigma=None, deriv=False):
    """E_c from fitted integrals b[s] (i, a, P) and gaps e_a - e_i.

    fac is 2 for a spin-restricted reference (one block for both spins), else
    1.  With deriv also the per-spin derivatives with respect to the Fock
    blocks (P_oo, P_vv) and to b.  The Fock derivatives use the divided
    difference of D/(D^2+w^2), so degenerate orbitals need no special case.
    """
    xp = array_module(b[0])
    naux = b[0].shape[2]
    b2 = [x.reshape(-1, naux) for x in b]
    d = [x.reshape(-1, 1) for x in gap]
    e = 0.
    if deriv:
        poo = [xp.zeros((x.shape[0],) * 2) for x in b]
        pvv = [xp.zeros((x.shape[1],) * 2) for x in b]
        gam = [xp.zeros_like(x) for x in b2]
    for w, wt in zip(*grid):
        wt = wt / (2 * np.pi)
        u = [1 / (x**2 + w**2) for x in d]
        q = sum(2 * fac * (x.T @ (x * (y * t))) for x, y, t in zip(b2, d, u))
        val, m = _trace(q, sigma, deriv)
        e += wt * val
        if not deriv:
            continue
        for s, x in enumerate(b2):
            no, nv = b[s].shape[:2]
            if not no * nv:
                continue
            xm = x @ m
            gam[s] += 4 * wt * (d[s] * u[s]) * xm
            for c, f in ((w**2, u[s]), (-1., d[s] * u[s])):
                l3 = (f * x).reshape(no, nv, naux)
                r3 = (f * xm).reshape(no, nv, naux)
                poo[s] -= 2 * wt * c * (l3.reshape(no, -1) @ r3.reshape(no, -1).T)
                l3 = l3.transpose(1, 0, 2).reshape(nv, -1)
                pvv[s] += 2 * wt * c * (l3 @ r3.transpose(1, 0, 2).reshape(nv, -1).T)
    if not deriv:
        return e
    return (e, [.5 * (x + x.T) for x in poo], [.5 * (x + x.T) for x in pvv],
            [g.reshape(x.shape) for g, x in zip(gam, b)])


# ------------------------------------------------------------ host integrals
class _Fit:
    """Host counterpart of ``dfmp2_grad._RI`` and ``_AO3c``.  The three-index
    AO integrals are held in memory."""

    def __init__(self, mol, auxmol):
        from pyscf.df import incore
        self.mol, self.auxmol = mol, auxmol
        self.eri = incore.aux_e2(mol, auxmol, aosym='s2ij')
        self.low = np.linalg.cholesky(auxmol.intor('int2c2e', hermi=1))

    def half(self, c):
        """(m i|P) with one AO index, (nao, n, naux)."""
        c = np.asarray(c)
        nao, naux = self.mol.nao, self.auxmol.nao
        out = np.empty((nao, c.shape[1], naux))
        for p0, p1 in lib.prange(0, naux, 64):
            x = lib.unpack_tril(np.asarray(self.eri[:, p0:p1].T, order='C'))
            out[:, :, p0:p1] = (x @ c).transpose(1, 2, 0)
        return out

    def raw(self, c1, c2):
        return np.tensordot(c1, self.half(c2), axes=(0, 0))

    def _tri(self, x, trans):
        from scipy.linalg import solve_triangular
        y = x.reshape(-1, x.shape[-1]).T
        if not y.size:
            return x
        return solve_triangular(self.low, y, lower=True, trans=trans).T.reshape(x.shape)

    def fit(self, x):
        b = self._tri(x, 0)
        return b, self._tri(b, 1)

    def back(self, x):
        """Derivative with respect to b -> with respect to (ia|P)."""
        return self._tri(x, 1)

    def yz(self, c, ca, cv, gam):
        y = np.tensordot(self.raw(c, cv), gam, axes=((1, 2), (1, 2)))
        z = np.tensordot(self.raw(c, ca), gam, axes=((1, 2), (0, 2)))
        return y, z

    def grad(self, d3, gt):
        """Nuclear derivative of sum d3[m,n,P] (mn|P) - sum gt[P,Q] (P|Q)."""
        mol, aux = self.mol, self.auxmol
        d3 = d3 + d3.transpose(1, 0, 2)
        pmol = mol + aux
        nbas, loc = mol.nbas, aux.ao_loc
        fao = np.zeros((3, mol.nao))
        faux = np.einsum('xpq,pq->xp', aux.intor('int2c2e_ip1'), gt + gt.T)
        for k0, k1 in lib.prange(0, aux.nbas, 8):
            p0, p1 = loc[k0], loc[k1]
            sl = (0, nbas, 0, nbas, nbas + k0, nbas + k1)
            fao -= np.einsum('xmnp,mnp->xm', pmol.intor('int3c2e_ip1', shls_slice=sl),
                             d3[:, :, p0:p1], optimize=True)
            faux[:, p0:p1] -= .5 * np.einsum(
                'xmnp,mnp->xp', pmol.intor('int3c2e_ip2', shls_slice=sl),
                d3[:, :, p0:p1], optimize=True)
        return _by_atom(mol, fao) + _by_atom(aux, faux)


def _by_atom(mol, f):
    return np.array([f[:, p0:p1].sum(axis=1)
                     for p0, p1 in mol.aoslice_by_atom()[:, 2:]])


def _jk_terms(fit, da, db, co, fac, cj, ck):
    """Three-index and metric densities of the bilinear form
    cj J[A, B] - ck sum_s K[A_s, B_s] with spin densities A and B = co co^T."""
    naux = fit.auxmol.nao
    rho = []
    for d in (da, db):
        t = fac * sum(d)
        t = lib.pack_tril(2 * t - np.diag(t.diagonal()))
        rho.append(np.linalg.solve(fit.low.T, np.linalg.solve(fit.low, t @ fit.eri)))
    ta, tb = fac * sum(da), fac * sum(db)
    d3 = cj * (ta[:, :, None] * rho[1] + tb[:, :, None] * rho[0])
    gt = cj * np.outer(rho[0], rho[1])
    if ck:
        for a, o in zip(da, co):
            c = fit.fit(fit.half(o))[1]
            ac = np.tensordot(a, c, axes=(1, 0))
            d3 -= 2 * fac * ck * np.tensordot(ac, o, axes=(1, 1)).transpose(0, 2, 1)
            gt -= fac * ck * c.reshape(-1, naux).T @ ac.reshape(-1, naux)
    return d3, .5 * (gt + gt.T)


def _jk_exact(mol, da, db, fac, cj, kterms):
    """Nuclear derivative of cj J[A, B] - sum_t c_t K_t[A, B], exact integrals."""
    from pyscf.grad import rhf
    n = len(da)
    dms = np.array([*da, *db])
    vj, vk = rhf.get_jk(mol, dms)
    f = np.zeros((3, mol.nao))

    def add(v, d, c):
        f[:] += 2 * c * np.einsum('xij,ij->xi', v, d)
    add(fac * vj[:n].sum(axis=0), fac * sum(db), cj)
    add(fac * vj[n:].sum(axis=0), fac * sum(da), cj)
    for c, omega in kterms:
        if omega:
            with mol.with_range_coulomb(omega):
                vk = rhf.get_jk(mol, dms)[1]
        for s in range(n):
            add(vk[s], db[s], -c * fac)
            add(vk[n+s], da[s], -c * fac)
    return _by_atom(mol, f)


def _xc_cross(mf, d0, p, grid_response):
    """Nuclear derivative of sum_s P_s . Vxc_s[D] at fixed AO densities.
    With grid_response the quadrature points and weights move as well."""
    from pyscf.grad import rks as g
    ni, mol, grids = mf._numint, mf.mol, mf.grids
    xctype = ni._xc_type(mf.xc)
    nspin = len(d0)
    if nspin == 1:
        d0, p = [2 * d0[0]], [2 * p[0]]
    deriv = 1 if xctype == 'LDA' else 2
    nvar = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[xctype]
    loc = mol.ao_loc_nr()
    if grid_response:
        from ._ecp_grid import response_grid
        blocks = g.grids_response_cc(response_grid(grids))
    else:
        if grids.coords is None:
            grids.build()
        blocks = ((grids.coords[i:j], grids.weights[i:j], None)
                  for i, j in lib.prange(0, len(grids.weights), 20000))
    f = np.zeros((3, mol.nao))
    de = np.zeros((mol.natm, 3))
    for ia, (coords, weight, w1) in enumerate(blocks):
        ao = ni.eval_ao(mol, coords, deriv=deriv)

        def density(d):
            a = ao[0] if nvar == 1 else ao[:4]
            return ni.eval_rho(mol, a, d, xctype=xctype, hermi=1,
                               with_lapl=False).reshape(nvar, -1)
        rho = np.array([density(d) for d in d0])
        rhop = np.array([density(d) for d in p])
        vxc, fxc = ni.eval_xc_eff(mf.xc, rho if nspin == 2 else rho[0], deriv=2,
                                  xctype=xctype, spin=nspin - 1)[1:3]
        vxc = vxc.reshape(nspin, nvar, -1)
        fxc = fxc.reshape(nspin, nvar, nspin, nvar, -1)
        w = np.einsum('sxg,sxtyg->tyg', rhop, fxc, optimize=True)
        for s in range(nspin):
            for v, d in ((vxc[s], p[s]), (w[s], d0[s])):
                wv = v * weight
                mat = np.zeros((3, mol.nao, mol.nao))
                if nvar == 1:
                    g._d1_dot_(mat, mol, ao[1:4], g.numint._scale_ao(ao[0], wv[0]),
                               None, loc, True)
                else:
                    wv[0] *= .5
                    g._gga_grad_sum_(mat, mol, ao, wv, None, loc)
                    if nvar == 5:
                        g._tau_grad_dot_(mat, mol, ao, .5 * wv[4], None, loc, True)
                t = -2 * np.einsum('xij,ij->xi', mat, d)
                f += t
                if grid_response:
                    de[ia] -= t.sum(axis=1)
        if grid_response:
            de += np.einsum('sxg,sxg,nag->na', vxc, rhop, w1, optimize=True)
    return de + _by_atom(mol, f)


# ------------------------------------------------------------ backends
class _Host:
    xp = np

    def __init__(self, mf):
        self.mf = mf

    def hf(self, spin, auxbasis):
        from pyscf import scf
        hf = (scf.UHF if spin == 2 else scf.RHF)(self.mf.mol)
        return hf if auxbasis is None else hf.density_fit(auxbasis=auxbasis)

    def fit(self, mol, auxmol):
        return _Fit(mol, auxmol)

    def response(self, c, co, cv):
        """MO matrices of the SCF response to per-spin MO densities."""
        v = self.mf.gen_response(hermi=1)

        def ao(dms):
            if len(c) == 1:
                return [v(2 * dms[0])]
            return v(np.array(dms))

        def full(dms):
            return [x.T @ y @ x for x, y in
                    zip(c, ao([x @ d @ x.T for x, d in zip(c, dms)]))]

        def ov(xs):
            d = [b @ x @ a.T for a, b, x in zip(co, cv, xs)]
            return [b.T @ y @ a for a, b, y in
                    zip(co, cv, ao([x + x.T for x in d]))]
        return full, ov

    def skeleton(self, w, ks, hyb, grid_response):
        """All derivative-integral terms at fixed orbital coefficients."""
        mf, mol, fac = self.mf, self.mf.mol, w['fac']
        d = [x @ x.T for x in w['co']]
        p = [c @ x @ c.T for c, x in zip(w['c'], w['prel'])]
        g = mf.nuc_grad_method()
        h1 = g.hcore_generator(mol)
        ref = w.get('exx_energy', True)     # False: correlation terms only
        dt = fac * (sum(d) + sum(p) if ref else sum(p))
        de = np.array([np.einsum('xij,ij->x', h1(i), dt) for i in range(mol.natm)])
        de += 2 * _by_atom(mol, np.einsum('xij,ij->xi', g.get_ovlp(mol), w['w']))

        def add(df, a, cj, kterms):
            if df is None:
                return _jk_exact(mol, a, d, fac, cj, kterms)
            if any(o for _, o in kterms):
                raise NotImplementedError(
                    'RPA gradient: density-fitted range-separated references on the host')
            fit = _Fit(mol, df)
            return fit.grad(*_jk_terms(fit, a, d, w['co'], fac, cj, sum(c for c, _ in kterms)))
        half = [.5 * x for x in d]
        if hasattr(mf, '_adft_skeleton'):
            if ref:
                de += add(w['exx_aux'], half, 1, ((1., 0.),))
            de += mf._adft_skeleton(d, p)
        elif not ref:
            de += add(w['scf_aux'], p, 1, hyb)
        elif w['exx_aux'] is w['scf_aux'] and hyb == ((1., 0.),):
            de += add(w['scf_aux'], [x + y for x, y in zip(p, half)], 1, hyb)
        else:
            de += add(w['exx_aux'], half, 1, ((1., 0.),))
            de += add(w['scf_aux'], p, 1, hyb)
        if ks:
            de += _xc_cross(mf, d, p, grid_response)
        d3 = 0
        for ca, cv, gam in zip(w['ca'], w['cv'], w['gam']):
            d3 = d3 + fac * np.tensordot(ca, np.tensordot(cv, gam, axes=(1, 1)),
                                         axes=(1, 1))
        return de + w['fit'].grad(d3, sum(w['gt']) * fac)


class _Device:
    """GPU4PySCF kernels shared with the DF-MP2 gradient."""

    def __init__(self, mf):
        import cupy
        self.xp, self.mf = cupy, mf

    def hf(self, spin, auxbasis):
        from gpu4pyscf import scf
        hf = (scf.UHF if spin == 2 else scf.RHF)(self.mf.mol)
        return hf if auxbasis is None else hf.density_fit(auxbasis=auxbasis)

    def fit(self, mol, auxmol):
        from .dfmp2_grad import _AO3c, _RI

        class Fit(_RI):
            k3, xp = None, self.xp

            def back(self, x):
                from cupyx.scipy.linalg import solve_triangular
                y = x.reshape(-1, x.shape[-1])
                if not y.size:
                    return self.xp.zeros((*x.shape[:-1], self.auxmol.nao))
                if self._u is not None:
                    return (y @ self._u.T).reshape(*x.shape[:-1], -1)
                return solve_triangular(self.low.T, y.T, lower=False).T.reshape(x.shape)

            def yz(self, c, ca, cv, gam):
                if self.k3 is None:
                    self.k3 = _AO3c(self.mol, self.auxmol)
                gk = self.k3.to_kernel(gam.transpose(2, 0, 1).copy())
                return self.k3.yz(c, ca, cv, gk)
        return Fit(mol, auxmol)

    def response(self, c, co, cv):
        from .dfmp2_grad import _rhf_response, _uhf_response
        if len(c) == 2:
            return _uhf_response(self.mf, c, co, cv)
        full, ov = _rhf_response(self.mf, c[0], co[0], cv[0])
        return lambda d: [full(2 * d[0])], lambda x: [ov(2 * x[0])]

    def skeleton(self, w, ks, hyb, grid_response):
        from .dfmp2_grad import _jk_cross, _jk_cross_u, xc_cross_grad, xc_cross_grad_u
        xp, mf, fac = self.xp, self.mf, w['fac']
        g = mf.nuc_grad_method()
        d = xp.stack([x @ x.T for x in w['co']])
        p = xp.stack([c @ x @ c.T for c, x in zip(w['c'], w['prel'])])
        ref = w.get('exx_energy', True)     # False: correlation terms only
        de = host(g._hcore_energy(fac * (d + p if ref else p).sum(axis=0), -w['w']))
        dd = d if fac == 1 else 2 * d[0]
        if ref:
            de += host(w['hf'].nuc_grad_method().jk_energy_per_atom(
                dd, j_factor=1, k_factor=1, hermi=1))
        if fac == 1:
            de += _jk_cross_u(mf, g, d, p, hyb, w['prel'])
        else:
            de += _jk_cross(mf, g, dd, 2 * p[0], hyb, None, 2 * w['prel'][0])
        if ks and grid_response:
            from ._rpa_grid import xc_cross
            de += host(xc_cross(mf, d, p))
        elif ks:
            de += (xc_cross_grad_u(mf, d, p) if fac == 1
                   else xc_cross_grad(mf, dd, 2 * p[0]))
        k3 = w['fit'].k3
        for ca, cv, gam, gt in zip(w['ca'], w['cv'], w['gam'], w['gt']):
            if not gam.size:
                continue
            gk = k3.to_kernel(gam.transpose(2, 0, 1).copy())
            de += fac * k3.grad(ca, cv, .5 * gk, k3.to_kernel(k3.to_kernel(gt).T).T)
        return de


def _exchange(mf):
    """(is KS, ((c, omega), ...)) of the reference's exact exchange."""
    if hasattr(mf, '_adft_skeleton'):
        return False, ()  # grid-free exchange fit with its own mixed derivative
    if not hasattr(mf, 'xc'):
        return False, ((1., 0.),)
    ni = mf._numint
    if mf.do_nlc() or ni._xc_type(mf.xc) not in ('LDA', 'GGA', 'MGGA', 'HF'):
        raise NotImplementedError('RPA densities and gradients: NLC functionals')
    omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc)
    if omega < 0:
        raise NotImplementedError('RPA gradient: short-range-only exchange')
    terms = [(float(hyb), 0.)]
    if omega and alpha != hyb:
        terms.append((float(alpha - hyb), float(omega)))
    return ni._xc_type(mf.xc) != 'HF', tuple(t for t in terms if t[0])


# ------------------------------------------------------------ driver
class RPA(lib.StreamObject):
    """Direct RPA (or a sigma-functional) on an RHF/RKS or UHF/UKS reference.

    frozen: number of lowest occupied orbitals per spin, a list of occupied
        indices, or a pair of such lists for an unrestricted reference.
    auxbasis: fitting set of E_c. Default: that of a density-fitted reference,
        else PySCF's MP2 set.
    exx: 'scf' evaluates the exact-exchange energy with the integrals of the
        reference, 'exact' with exact integrals, 'fit' fitted in auxbasis.
    sigma: None (dRPA) or a key of ``SIGMA``.
    nw, x0: number and scale of the Gauss-Legendre frequency points.

    An equilibrium PCM or SMD on mf polarizes the parent orbitals and
    enters the coupled response. The exact-exchange energy includes the
    field energy once, including CDS for SMD. The correlation kernel uses
    bare Coulomb integrals. The density and dipole refer to the solute.
    """

    def __init__(self, mf, frozen=None, auxbasis=None, exx='scf', sigma=None,
                 nw=40, x0=.5):
        from pyscf import df
        if getattr(mf, 'with_solvent', None) is not None:
            from .solvent_corr import in_field
            mf = in_field(mf)
        self._solvent_ref = getattr(mf, '_solvent_reference', None)
        self.field = mf.field if self._solvent_ref is not None else None
        self._scf = mf
        self.mol = mf.mol
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.frozen, self.exx, self.sigma = frozen, exx, sigma
        self.nw, self.x0 = nw, x0
        with_df = getattr(mf, 'with_df', None)
        self._scf_aux = None if with_df is None else (
            with_df.auxbasis or df.make_auxbasis(self.mol))
        self.auxbasis = auxbasis or self._scf_aux or df.make_auxbasis(self.mol, mp2fit=True)
        self.z_tol = 1e-10
        self.e_hf = self.e_corr = None
        self._ints = None

    @property
    def e_tot(self):
        return self.e_hf + self.e_corr

    # -- set-up
    def _check(self):
        mf = self._scf
        if hasattr(self.mol, 'lattice_vectors'):
            raise NotImplementedError('RPA: molecules only')
        kinds = [c.__name__ for c in type(mf).__mro__]
        if any(k in kinds for k in ('ROHF', 'ROKS', 'GHF', 'GKS', 'DHF')):
            raise NotImplementedError('RPA: RHF/RKS or UHF/UKS references only')
        if not mf.converged:
            raise ValueError('RPA: converge the SCF first')
        if self.exx not in ('scf', 'exact', 'fit'):
            raise ValueError("RPA: exx must be 'scf', 'exact' or 'fit'")
        if self.sigma not in (None, 'second-order') and self.sigma not in SIGMA:
            raise ValueError(f'RPA: unknown sigma-functional {self.sigma!r}, '
                             f'expected one of {sorted(SIGMA)}')

    def _orbitals(self):
        self._check()
        mf = self._scf
        c = mf.mo_coeff
        dev = hasattr(c if hasattr(c, 'ndim') else c[0], '__cuda_array_interface__')
        back = _Device(mf) if dev else _Host(mf)
        xp = back.xp
        c, e, occ = xp.asarray(c), xp.asarray(mf.mo_energy), host(mf.mo_occ)
        if c.dtype.kind == 'c':
            raise NotImplementedError('RPA: complex orbitals')
        fac = 1
        if c.ndim == 2:
            c, e, occ, fac = c[None], e[None], occ[None], 2
        if not np.all((occ == 0) | (occ == fac)):
            raise ValueError('RPA: integer occupations required')
        w = dict(back=back, fac=fac, c=list(c), e=list(e), act=[], fro=[])
        # occupied first; the SCF may have non-Aufbau occupations
        for s in range(len(c)):
            order = np.r_[np.flatnonzero(occ[s] > 0), np.flatnonzero(occ[s] == 0)]
            w['c'][s], w['e'][s] = c[s][:, order], e[s][order]
        w['no'] = [int((o > 0).sum()) for o in occ]
        froz = self.frozen
        if froz is None or np.ndim(froz) == 0:
            froz = [range(int(froz or 0))] * len(c)
        elif not len(froz) or np.ndim(froz[0]) == 0:
            froz = [froz] * len(c)
        if len(froz) != len(c):
            raise ValueError('RPA: one frozen list per spin expected')
        for s, no in enumerate(w['no']):
            idx = sorted({int(i) for i in froz[s]})
            if self.mol.nelectron and idx and (idx[0] < 0 or idx[-1] >= max(w['no'])):
                raise ValueError('RPA: frozen orbitals must be occupied')
            mask = np.ones(no, bool)
            mask[[i for i in idx if i < no]] = False
            w['act'].append(np.flatnonzero(mask))
            w['fro'].append(np.flatnonzero(~mask))
        w['co'] = [x[:, :n] for x, n in zip(w['c'], w['no'])]
        w['cv'] = [x[:, n:] for x, n in zip(w['c'], w['no'])]
        w['ca'] = [x[:, a] for x, a in zip(w['c'], w['act'])]
        w['gap'] = [x[None, n:] - x[a][:, None]
                    for x, n, a in zip(w['e'], w['no'], w['act'])]
        low = min([float(g.min()) for g in w['gap'] if g.size] or [np.inf])
        if low <= 0:
            raise ValueError('RPA: positive occupied-virtual gaps required')
        if low < GAP_WARN:
            logger.warn(self, 'RPA: smallest gap %.1e Eh; check quadrature_report()', low)
        return w

    def _prepare(self):
        """Orbitals and fitted integrals of the current SCF solution."""
        if self._ints is None:
            from pyscf import df
            w = self._orbitals()
            auxmol = df.addons.make_auxmol(self.mol, self.auxbasis)
            w['fit'] = w['back'].fit(self.mol, auxmol)
            w['b'] = []
            for ca, cv in zip(w['ca'], w['cv']):
                if ca.shape[1] * cv.shape[1]:
                    b = w['fit'].fit(w['fit'].raw(ca, cv))[0]
                else:
                    b = w['back'].xp.zeros((ca.shape[1], cv.shape[1], auxmol.nao))
                w['b'].append(b)
            naux = min(b.shape[2] for b in w['b'])      # a truncated metric
            w['b'] = [b if b.size else b[:, :, :naux] for b in w['b']]
            self._ints = w
        return self._ints

    def reset(self, mol=None):
        """Forget the integrals and energies of the previous SCF solution."""
        if self._solvent_ref is not None:
            from .solvent_corr import in_field
            if mol is not None and mol is not self._solvent_ref.mol:
                raise ValueError('reset and reconverge the solvent SCF on the new molecule first')
            self._scf = in_field(self._solvent_ref)
            self.field = self._scf.field
            mol = self._scf.mol
        if mol is not None:
            self.mol = mol
        self._ints = self.e_hf = self.e_corr = self.de = None
        return self

    # -- energies
    def _hf(self, w):
        """The HF object that defines the exact-exchange energy."""
        aux = {'scf': self._scf_aux, 'exact': None, 'fit': self.auxbasis}[self.exx]
        return w['back'].hf(3 - w['fac'], aux)

    def _exx_fock(self, w):
        xp, fac = w['back'].xp, w['fac']
        d = xp.stack([x @ x.T for x in w['co']])
        w['hf'] = self._hf(w)       # the gradient reuses its built fit
        v = w['hf'].get_veff(self.mol, d if fac == 1 else 2 * d[0])
        v = xp.asarray(v).reshape(d.shape)
        h = xp.asarray(self._scf.get_hcore())
        e = fac * float(((h + .5 * v) * d).sum()) + float(self._scf.energy_nuc())
        return e, h + v

    def _correlation(self, w, deriv=False):
        return correlation(w['b'], w['gap'], w['fac'], quadrature(self.nw, self.x0),
                           self.sigma, deriv)

    def kernel(self, nw=None, x0=None):
        """Correlation energy; also sets e_hf and e_tot."""
        self.nw, self.x0 = nw or self.nw, x0 or self.x0
        w = self._prepare()
        self.e_hf = self._exx_fock(w)[0]
        self.e_corr = self._correlation(w)
        logger.note(self, 'E(RPA) = %.15g  E_corr = %.15g  E_hf = %.15g',
                    self.e_tot, self.e_corr, self.e_hf)
        return self.e_corr

    def run(self, *args, **kwargs):
        self.kernel(*args, **kwargs)
        return self

    def quadrature_report(self, nws=None, x0=None):
        """E_c for several numbers of points: a list of (nw, E_c, change from
        the previous row).  Default: nw/2, nw, 2 nw, 4 nw."""
        w = self._prepare()
        nws = nws or (max(1, self.nw // 2), self.nw, 2 * self.nw, 4 * self.nw)
        out = []
        for n in nws:
            e = correlation(w['b'], w['gap'], w['fac'],
                            quadrature(n, x0 or self.x0), self.sigma)
            out.append((n, e, e - out[-1][1] if out else None))
            logger.note(self, 'RPA quadrature %4d points  E_corr = %.12f', n, e)
        return out

    def plasmon_energy(self):
        """dRPA E_c = 1/2 sum (Omega - A) from the full Casida matrix in the
        same fitted integrals. O((ov)^3), a check for small molecules."""
        w = self._prepare()
        xp = w['back'].xp
        b = xp.concatenate([x.reshape(-1, x.shape[2]) for x in w['b']])
        d = xp.concatenate([x.ravel() for x in w['gap']])
        k = w['fac'] * (b @ b.T)
        r = xp.sqrt(d)
        om = xp.sqrt(xp.linalg.eigvalsh(xp.diag(d**2) + 2 * r[:, None] * k * r))
        return .5 * float(om.sum() - d.sum() - xp.trace(k))

    # -- densities and gradients
    def _derivative(self, relaxed=True):
        """Per-spin difference densities in the MO basis (occupied first) and,
        when relaxed, the intermediates of the gradient."""
        w = dict(self._prepare())
        xp, fac, e = w['back'].xp, w['fac'], w['e']
        spins = range(len(e))
        if getattr(self._scf, 'level_shift', None):
            raise ValueError('RPA derivatives: converge the SCF without a level shift')
        if relaxed:
            ks, hyb = _exchange(self._scf)
            w['ks'], w['hyb'] = ks, hyb
        ec, poo, pvv, gam = self._correlation(w, True)
        self.e_corr = ec
        nmo = len(e[0])
        p = []
        for s in spins:
            a, no = w['act'][s], w['no'][s]
            t = xp.zeros((nmo, nmo))
            t[xp.ix_(xp.asarray(a), xp.asarray(a))] = poo[s]
            t[no:, no:] = pvv[s]
            p.append(t)
        if not relaxed:
            w['prel'] = p
            return w
        w['gam'], w['gt'] = [], []
        for x, b in zip(gam, w['b']):
            x, c = w['fit'].back(x), w['fit'].back(b)
            w['gam'].append(x)
            t = .5 * c.reshape(-1, c.shape[2]).T @ x.reshape(-1, c.shape[2])
            w['gt'].append(.5 * (t + t.T))
        self.e_hf, fock = self._exx_fock(w)
        full, ov = w['back'].response(w['c'], w['co'], w['cv'])

        ys, zs, zf, fh = [], [], [], []
        for s in spins:
            a, f = w['act'][s], w['fro'][s]
            c = w['c'][s]
            y, z = xp.zeros((nmo, w['no'][s])), xp.zeros((nmo, nmo - w['no'][s]))
            if w['gam'][s].size:
                y[:, xp.asarray(a)], z = w['fit'].yz(c, w['ca'][s], w['cv'][s], w['gam'][s])
            ys.append(y)
            zs.append(z)
            t = xp.zeros((nmo, nmo))
            if len(f) and len(a):
                # keep the frozen and active occupied orbitals canonical
                ix = xp.ix_(xp.asarray(f), xp.asarray(a))
                t[ix] = y[ix] / (e[s][f][:, None] - e[s][a][None])
            zf.append(t)
            fh.append(c.T @ fock[s] @ c)
        g = full([x - .5 * (t + t.T) for x, t in zip(p, zf)])
        rhs, gap = [], []
        for s in spins:
            no = w['no'][s]
            rhs.append(2 * g[s][no:, :no] + 2 * fh[s][no:, :no]
                       + ys[s][no:] - zs[s][:no].T)
            gap.append(e[s][no:, None] - e[s][None, :no])
        z = self._zvector(xp, rhs, gap, ov)

        w['prel'] = []
        for s in spins:
            t = zf[s].copy()
            t[w['no'][s]:, :w['no'][s]] += z[s]
            zf[s] = t
            w['prel'].append(p[s] - .5 * (t + t.T))
        g = full(w['prel'])
        w['w'] = 0
        for s in spins:
            no = w['no'][s]
            o = xp.zeros(nmo)
            o[:no] = 1
            x = (zf[s] - p[s]) * e[s][None]
            x[:no, :no] -= g[s][:no, :no] + fh[s][:no, :no]
            act = xp.zeros(no)
            act[xp.asarray(w['act'][s])] = 1
            x[:no, :no] -= .5 * act[:, None] * ys[s][:no]
            x[no:, no:] -= .5 * zs[s][no:]
            x[:no, no:] -= zs[s][:no]
            c = w['c'][s]
            w['w'] = w['w'] + .5 * fac * c @ (x + x.T) @ c.T
        return w

    def _zvector(self, xp, rhs, gap, ov):
        """(e_a - e_i) z + G[z + z^T]_ai = L, all spins together."""
        from ._polar_response import _solve
        dia = xp.concatenate([x.ravel() for x in gap])
        b = xp.concatenate([x.ravel() for x in rhs])
        norm = float(xp.linalg.norm(b))
        shapes = [x.shape for x in gap]
        cut = int(np.prod(shapes[0]))
        if norm < 1e-14:
            return [xp.zeros(s) for s in shapes]

        def split(x):
            return [y.reshape(n) for y, n in zip((x[:cut], x[cut:]), shapes)]

        def coupling(x):
            return xp.stack([xp.concatenate([v.ravel() for v in ov(split(r))])
                             for r in x.reshape(-1, len(dia))])
        z = _solve(lambda x: coupling(x) / dia, (b / norm / dia)[None], xp,
                   self.z_tol, 60)[0]
        self.z_residual = float(xp.linalg.norm(dia * z + coupling(z[None])[0] - b / norm))
        if not self.z_residual < max(1e-7, 100 * self.z_tol):
            raise RuntimeError(f'RPA Z-vector not converged ({self.z_residual:.1e})')
        return split(z * norm)

    def make_rdm1(self, relaxed=True):
        """AO density of the total energy: (nao, nao), or (2, nao, nao) for an
        unrestricted reference. The relaxed density is dE/dh."""
        w = self._derivative(relaxed)
        d = [w['fac'] * (o @ o.T + c @ x @ c.T)
             for o, c, x in zip(w['co'], w['c'], w['prel'])]
        return d[0] if len(d) == 1 else w['back'].xp.stack(d)

    def dip_moment(self, relaxed=True, unit='AU'):
        """Dipole moment (3,) from make_rdm1."""
        from pyscf.scf import hf
        d = host(self.make_rdm1(relaxed))
        return hf.dip_moment(self.mol, d if d.ndim == 2 else d.sum(axis=0),
                             unit=unit, verbose=0)

    def gradient(self, grid_response=False):
        """Nuclear gradient of e_tot, (natm, 3) in Eh/Bohr.

        grid_response: include the motion of the KS quadrature points and
        weights. See docs/M3_RPA_GRID.md for supported GPU grids. Without
        it the KS part has the usual error of a finite grid.
        """
        from pyscf import df
        if 'get_hcore' in vars(self._scf):
            raise NotImplementedError('RPA gradient: modified core Hamiltonian')
        if 'energy_nuc' in vars(self._scf):
            raise NotImplementedError('RPA gradient: modified nuclear energy')
        ks, hyb = _exchange(self._scf)
        if grid_response and ks and hasattr(self._scf.mo_coeff[0], '__cuda_array_interface__'):
            from ._rpa_grid import check
            check(self._scf)
        w = self._derivative()

        def aux(basis):
            return None if basis is None else df.addons.make_auxmol(self.mol, basis)
        w['scf_aux'] = aux(self._scf_aux)
        exx = {'scf': self._scf_aux, 'exact': None, 'fit': self.auxbasis}[self.exx]
        w['exx_aux'] = w['scf_aux'] if exx is self._scf_aux else aux(exx)
        de = w['back'].skeleton(w, ks, hyb, grid_response and ks)
        self.de = de + host(self._scf.nuc_grad_method().grad_nuc(self.mol))
        if self.field is not None:
            # The reference field is absorbed in hcore for the energy
            # and Z-vector. Its explicit cavity derivative is still needed.
            d = w['fac']*sum(c @ c.T for c in w['co'])
            p = w['fac']*sum(c @ x @ c.T for c, x in zip(w['c'], w['prel']))
            self.de += self.field.grad(d, p)
        return self.de
