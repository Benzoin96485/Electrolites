"""Pseudospins, crystal fields, magnetism and exchange-coupled centers.

Run from the repository root. The references are model Hamiltonians with
known parameters, brute-force product spaces, finite differences and
tabulated ORCA 7.0.0 output. See docs/M3_ANISO.md.
"""
import importlib.util
import json
from math import factorial
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from electrolites import aniso, qdpt
from electrolites.aniso import GE, KB_CM, MOLAR, MUB_CM, Center, SpinOrbitModel

ROOT = Path(__file__).resolve().parents[1]
CURIE = MOLAR * MUB_CM / KB_CM


def close(x, y, tol=1e-10):
    assert_allclose(x, y, rtol=0, atol=tol)


def unitary(n, seed):
    rng = np.random.default_rng(seed)
    return np.linalg.qr(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))[0]


def spin_model(s, g, h, seed=0):
    """Eigenstates of h with L + g_e S = g.S, in a scrambled basis."""
    sp = qdpt._spin(s)
    u = unitary(len(h), seed)
    orbital = np.einsum('ab,bij->aij', g - GE*np.eye(3), sp)
    return SpinOrbitModel.from_hamiltonian(u.conj().T @ h @ u, u.conj().T @ sp @ u,
                                           u.conj().T @ orbital @ u)


def standard_basis(spin):
    """Columns |S,M> for given spin components, with standard phases."""
    m, u = np.linalg.eigh(spin[2])
    u = u[:, ::-1]
    for i in range(1, len(m)):
        x = u[:, i-1].conj() @ spin[0] @ u[:, i]
        u[:, i] *= abs(x)/x
    return u


def same_axes(a, b, tol=1e-7):
    close(abs(np.einsum('ai,ai->i', a, b)), 1, tol)


# ---- operators ----------------------------------------------------------------

def test_ito_spherical_ladder():
    """Chibotaru and Ungur Eqs. (37), (42), (50), independent spin ladder."""
    s = 3.5
    x, y, z = qdpt._spin(s)
    p = x + 1j*y
    c, one = s*(s+1), np.eye(len(x))
    diag = {2: 3*z@z-c*one,
            5: 63*np.linalg.matrix_power(z, 5) - (70*c-105)*np.linalg.matrix_power(z, 3)
               + (15*c*c-50*c+12)*z}
    for k, t in diag.items():
        close(t, aniso.stevens(s, k, 0), 1.e-10)
        for q in range(1, k+1):
            t = (p @ t - t @ p)/np.sqrt((k+q)*(k-q+1))
            a = (-1)**q * t
            # Positive q labels the cosine, negative q labels the sine.
            for m, op in [(q, (a+a.conj().T)/2), (-q, (a-a.conj().T)/2j)]:
                close(aniso.stevens(s, k, m)*aniso.ito_ratio(k, m), op, 1.e-9)
                close(aniso.expand(op, normalization='ito')[k, m], 1.)
            if (k, q) == (5, 3):
                # Appendix C, Table XI gives K^2 = 35/2. Test the underlying
                # Stevens definition and extract the ratio from both matrices.
                # Delta^3 O_5^0(m) = 420 [9m^2 + 27m + 24 - S(S+1)].
                normal = np.linalg.matrix_power(p, 3) @ (9*z@z + 27*z + (24-c)*one)
                o53 = (normal + normal.conj().T)/2
                close(o53, aniso.stevens(s, k, q), 1.e-10)
                close((np.linalg.norm((a+a.conj().T)/2)/np.linalg.norm(o53))**2, 35/4)
    # The seventh difference annihilates all lower powers of O_7^0.
    # Its leading term is 429 m^7, and the ladder denominator is sqrt(14!).
    ratio = 429*factorial(7)/np.sqrt(factorial(14))
    close(ratio**2, 53.625)
    top = np.linalg.matrix_power(p, 7)
    for q, op in [(7, (top+top.conj().T)/2), (-7, (top-top.conj().T)/2j)]:
        close(aniso.stevens(s, 7, q), op, 1.e-9)
        close(aniso.ito_ratio(7, q), ratio)


def test_pseudospin_phase_choice():
    """The Y link fixes a missing X link, with A = -mu/mu_B and g_Z > 0."""
    for s in (.5, 1., 1.5):
        n = int(2*s+1)
        for g in ([1., 1.5, 2.], [0., 1.5, 2.], [1., -1.5, 2.]):
            spin = qdpt._spin(s)
            h = .3*spin[2]@spin[2]
            m = spin_model(s, np.diag(g), h, 15)
            p = aniso.pseudospin(m, 0, n, axes=np.eye(3))
            assert p.defined.all()
            close(p.moment, np.array(g)[:, None, None]*spin)
            close(p.g_matrix, np.diag(g))
            assert p.g_sign == np.sign(np.prod(g))


def test_stevens_tables():
    s = 3.5
    x, y, z = qdpt._spin(s)
    one, c = np.eye(8), s*(s+1)
    p, m = x + 1j*y, x - 1j*y

    def power(a, n):
        return np.linalg.matrix_power(a, n)

    def anti(a, b):
        return a @ b + b @ a

    # Abragam and Bleaney, table 16.
    table = {
        (2, 0): 3*z@z - c*one,
        (2, 1): anti(z, x)/2,
        (2, 2): x@x - y@y,
        (2, -2): x@y + y@x,
        (4, 0): 35*power(z, 4) - (30*c-25)*z@z + (3*c**2 - 6*c)*one,
        (4, 2): anti(7*z@z - (c+5)*one, power(p, 2) + power(m, 2))/4,
        (4, 3): anti(z, power(p, 3) + power(m, 3))/4,
        (4, -3): anti(z, power(p, 3) - power(m, 3))/4j,
        (4, 4): (power(p, 4) + power(m, 4))/2,
        (6, 0): (231*power(z, 6) - (315*c-735)*power(z, 4)
                 + (105*c**2-525*c+294)*z@z - (5*c**3-40*c**2+60*c)*one),
        (6, 3): anti(11*power(z, 3) - (3*c+59)*z, power(p, 3) + power(m, 3))/4,
        (6, 4): anti(11*z@z - (c+38)*one, power(p, 4) + power(m, 4))/4,
        (6, 6): (power(p, 6) + power(m, 6))/2,
    }
    for (k, q), ref in table.items():
        close(aniso.stevens(s, k, q), ref, 1e-10*np.linalg.norm(ref))
    # High ranks: matrix elements at large S against primitive polynomials.
    s, row = 400, 80
    for k, q, f in ((5, 3, lambda z: 9*z**2-1), (7, 3, lambda z: 143*z**4-66*z**2+3),
                    (9, 1, lambda z: 2431*z**8-4004*z**6+2002*z**4-308*z**2+7)):
        r = np.sqrt(s*(s+1))
        z = (s-row-q/2)/r
        close(aniso.stevens(s, k, q)[row, row+q] / (r**k*(1-z*z)**(q/2)*f(z)/2), 1, 1e-3)
    # Ratios printed by ORCA 7.0.0 as (Knm)^2.
    for (k, q), ref in {(2, 1): 6, (2, 2): 1.5, (3, 2): 7.5, (4, 3): 140, (6, 5): 693,
                        (6, -6): 57.75}.items():
        close(aniso.ito_ratio(k, q)**2, ref, 1e-10*ref)


@pytest.mark.parametrize('s', [1.5, 4., 7.5, 15.])
def test_stevens_ranks(s):
    # Rank k is an eigenvalue of the adjoint Casimir, q of [Sz, [Sz, .]].
    sp = qdpt._spin(s)
    n = int(2*s+1)
    ops = {(k, q): aniso.stevens(s, k, q) for k in range(n) for q in range(-k, k+1)}
    flat = np.array([o.ravel() / np.linalg.norm(o) for o in ops.values()])
    close(flat.conj() @ flat.T, np.eye(n*n), 1e-9)
    for (k, q), o in ops.items():
        o = o / np.linalg.norm(o)
        double = [a@(a@o - o@a) - (a@o - o@a)@a for a in sp]
        close(sum(double), k*(k+1)*o, 1e-9)
        close(double[2], q*q*o, 1e-9)
    # Norms inside a rank in the ITO normalization.
    for k in range(n):
        norm = [np.linalg.norm(ops[k, q])*aniso.ito_ratio(k, q)*(np.sqrt(2) if q else 1)
                for q in range(-k, k+1)]
        assert_allclose(norm, norm[k], rtol=1e-10)
    rng = np.random.default_rng(3)
    h = rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n))
    h = h + h.conj().T
    close(aniso.assemble(s, aniso.expand(h)), h, 1e-9)


def test_stevens_errors():
    for args in ((1, 3, 0), (1, 2, 3), (.7, 1, 0), (1, 1., 0)):
        with pytest.raises(ValueError):
            aniso.stevens(*args)
    with pytest.raises(ValueError):
        aniso.expand([[0, 1], [0, 0]])
    with pytest.raises(ValueError):
        aniso.expand(np.eye(2), normalization='wybourne')


# ---- pseudospin -----------------------------------------------------------------

@pytest.mark.parametrize('s', [1., 1.5, 2., 2.5, 7.5])
def test_recover_spin_hamiltonian(s):
    axes = aniso._orient(Rotation.from_rotvec([.7, -.3, .4]).as_matrix())
    gv = np.array([1.8, 2.1, 3.7])
    b = {(2, 0): -1.3, (2, 2): .4, (2, 1): .2, (2, -1): -.15}
    if s >= 2:
        b.update({(4, 0): .01, (4, 3): -.05, (4, -4): .02})
    if s > 3:
        b.update({(6, 0): 2e-5, (6, -5): 3e-5})
    # Quantize the operators along the rotated axes.
    w = standard_basis(np.einsum('ab,aij->bij', axes, qdpt._spin(s)))
    h = w @ aniso.assemble(s, b) @ w.conj().T
    m = spin_model(s, axes @ np.diag(gv) @ axes.T, h, seed=int(2*s))
    p = aniso.pseudospin(m, 0, int(2*s+1))
    close(p.main_values, gv, 1e-9)
    close(p.axes, axes, 1e-8)
    assert p.g_sign == 1 and p.defined.all() and p.deviation < 1e-9
    for kq, v in p.stevens().items():
        if kq[0]:
            close(v, b.get(kq, 0), 1e-8)
    close(p.rank_weights().sum(), 1)
    close(p.rank_levels(range(1, int(2*s)+1)), m.energies_cm, 1e-9)
    close(p.g_matrix, axes @ np.diag(gv), 1e-8)
    for (k, q), v in p.moment_stevens().items():
        if k != 1:
            close(v, 0, 1e-8)
    d = p.zfs()
    ref = np.array([[b[2, 2]-b[2, 0], 0, b[2, 1]/2], [0, -b[2, 2]-b[2, 0], b[2, -1]/2],
                    [b[2, 1]/2, b[2, -1]/2, 2*b[2, 0]]])
    close(d.tensor_cm, axes @ ref @ axes.T, 1e-8)
    main = d.axes.T @ d.tensor_cm @ d.axes
    close(main, np.diag(np.diag(main)), 1e-8)
    close([1.5*main[2, 2], .5*(main[0, 0]-main[1, 1])], [d.D_cm, d.E_cm], 1e-8)


def test_time_reversal():
    # T = exp(-i pi Sy) K in the |S,M> basis: T|M> = (-1)^(S-M)|-M>.
    for s in (1.5, 2., 3.5):
        n = int(2*s+1)
        sp = qdpt._spin(s)
        rng = np.random.default_rng(n)
        b = {(k, q): rng.normal()/10**k for k in range(2, n, 2) for q in range(-k, k+1)}
        # A moment with rank one and three parts is still odd.
        g = rng.normal(size=(3, 3))/3 + 2*np.eye(3)
        mom = np.einsum('ab,bij->aij', g, sp)
        mom = mom + np.array([.02*aniso.stevens(s, 3, q) for q in (0, 2, -3)])
        h = aniso.assemble(s, b)
        m = SpinOrbitModel.from_hamiltonian(h, sp, mom - GE*sp)
        p = aniso.pseudospin(m, 0, n)
        u = np.linalg.eigh(h)[1] @ p.basis
        flip = np.zeros((n, n))
        flip[np.arange(n)[::-1], np.arange(n)] = (-1.)**np.arange(n)
        over = u.conj().T @ flip @ u.conj()
        phase = over[-1, 0]
        close(abs(phase), 1)
        close(over, phase*flip, 1e-8)
        # Only even ranks in H and odd ranks in the moment.
        for (k, q), v in p.stevens().items():
            assert k % 2 == 0 or abs(v) < 1e-9
        for (k, q), v in p.moment_stevens().items():
            assert k % 2 or np.linalg.norm(v) < 1e-9


def test_doublets():
    # Kramers doublets of S = 3/2 with D only: g = (2g, 2g, g) and (0, 0, 3g).
    s, g = 1.5, 2.2
    sp = qdpt._spin(s)
    m = spin_model(s, g*np.eye(3), 50*sp[2]@sp[2], 1)
    p = aniso.pseudospin(m, 0, 2)
    close(p.main_values, [2*g, 2*g, g], 1e-9)          # Z is the distinct axis
    q = aniso.pseudospin(m, 2, 2)
    close(q.main_values, [0, 0, 3*g], 1e-7)
    assert not q.defined.any() and q.g_sign == 0 and p.g_sign == 1
    # A negative product of g.
    m = spin_model(.5, np.diag([-1., 1.3, 2.]), np.zeros((2, 2)), 5)
    p = aniso.pseudospin(m)
    assert p.g_sign == -1
    close(p.main_values, [1, 1.3, 2], 1e-9)
    close(np.linalg.det(p.g_matrix), -2.6, 1e-9)
    # Non-Kramers doublet of S = 2 with a tunnel splitting.
    sp = qdpt._spin(2)
    d, e = -5., .8
    h = d*sp[2]@sp[2] + e*(sp[0]@sp[0] - sp[1]@sp[1])
    m = spin_model(2, g*np.eye(3), h, 2)
    p = aniso.pseudospin(m, 0, 2)
    close(p.main_values[:2], 0, 1e-8)
    exact = np.linalg.eigvalsh(h)
    delta = exact[1] - exact[0]
    assert delta > .1
    close(p.hamiltonian_cm, delta/2*np.ones((2, 2)), 1e-9)
    assert p.defined.all() and 3.9*g < p.main_values[2] < 4*g
    for b in (2e-2, 1e-2):
        lev = m.levels([0, 0, b])[:2]
        close(lev[1]-lev[0], np.hypot(delta, p.main_values[2]*MUB_CM*b), .02*b**2)


def test_rotation_covariance():
    s = 2.5
    b = {(2, 0): 1., (2, 1): .3, (4, 2): .02, (4, 0): -.01}
    m = spin_model(s, np.diag([1.9, 2.2, 2.9]), aniso.assemble(s, b), 4)
    p = aniso.pseudospin(m, 0, 6)
    r = Rotation.from_rotvec([1.1, .2, -.8]).as_matrix()
    k = m.rotated(r)
    q = aniso.pseudospin(k, 0, 6)
    close(q.main_values, p.main_values)
    same_axes(q.axes, r @ p.axes)
    close(q.zfs().tensor_cm, r @ p.zfs().tensor_cm @ r.T, 1e-9)
    # Fixing the rotated axes reproduces all parameters with signs.
    q = aniso.pseudospin(k, 0, 6, axes=r @ p.axes)
    for kq, v in p.stevens().items():
        close(q.stevens()[kq], v, 1e-9)
    field = np.array([1., -2., .5])
    for zj in (0., -.3):
        u, v = m.response(3., field, zj=zj), k.response(3., r @ field, zj=zj)
        close(v.moment_mu_b, r @ u.moment_mu_b, 1e-9)
        close(v.susceptibility_cm3_mol, r @ u.susceptibility_cm3_mol @ r.T, 1e-9)
        close(v.torque, r @ u.torque, 1e-9)
    # Angular momenta do not change under inversion.
    close(m.rotated(-np.eye(3)).moment, m.moment)


def test_pseudospin_errors():
    sp = qdpt._spin(1.5)
    m = SpinOrbitModel.from_hamiltonian(5*sp[2]@sp[2], sp)
    for args in ((1, 2), (0, 3), (0, 5), (0, 1)):
        with pytest.raises(ValueError):
            aniso.pseudospin(m, *args)
    for options in (dict(operator='orbital'), dict(operator='g'),
                    dict(axes=np.diag([1, 1, -1]))):
        with pytest.raises(ValueError):
            aniso.pseudospin(m, 0, 2, **options)
    with pytest.raises(ValueError):
        aniso.pseudospin(m, 0, 2).zfs()
    zero = np.zeros((3, 2, 2))
    for args in (([1, 0], zero, zero), ([0, 1], zero[0], zero)):
        with pytest.raises(ValueError):
            SpinOrbitModel(*args)


# ---- crystal field ----------------------------------------------------------------

def test_stevens_factors():
    # H = sum A_kq f_kq(r/|r|) with the classical tesseral polynomials. Then
    # B_kq = theta_k A_kq with the known factors of l = 3 and of 2F5/2.
    from pyscf.dft.LebedevGrid import MakeAngularGrid
    from scipy import special
    x, y, z, weight = MakeAngularGrid(302).T
    theta, phi = np.arccos(np.clip(z, -1, 1)), np.arctan2(y, x)
    if hasattr(special, 'sph_harm_y'):
        ylm = np.array([special.sph_harm_y(3, m, theta, phi) for m in range(3, -4, -1)])
    else:
        # Earlier SciPy releases use the opposite order for both pairs.
        ylm = np.array([special.sph_harm(m, 3, phi, theta) for m in range(3, -4, -1)])
    w = x + 1j*y
    f = {(2, 0): 3*z**2-1, (2, 1): z*x, (2, -2): 2*x*y, (4, 0): 35*z**4-30*z**2+3,
         (4, 3): z*(w**3).real, (4, -1): (7*z**3-3*z)*y, (6, 0): 231*z**6-315*z**4+105*z**2-5,
         (6, -5): z*(w**5).imag, (6, 6): (w**6).real}
    a = {kq: 100./(i+2)/8**(kq[0]//2-1)*(-1)**i for i, kq in enumerate(f)}
    potential = sum(c*f[kq] for kq, c in a.items())
    v = 4*np.pi * np.einsum('ag,g,bg->ab', ylm.conj(), weight*potential, ylm)
    ell, frame = qdpt._spin(3), np.eye(3)
    # L multiplet, no spin.
    m = SpinOrbitModel.from_hamiltonian(v, np.zeros((3, 7, 7)), ell)
    p = aniso.crystal_field(m, 3, kind='L', axes=frame)
    factor = {2: -2/45, 4: 2/495, 6: -4/3861}
    for (k, q), b in p.stevens().items():
        if k:
            close(b, factor.get(k, 0)*a.get((k, q), 0), 1e-9)
    assert p.deviation < 1e-9
    # J = 5/2, the lower level of l.s.
    sp = np.array([np.kron(np.eye(7), t) for t in qdpt._spin(.5)])
    lo = np.array([np.kron(t, np.eye(2)) for t in ell])
    e, u = np.linalg.eigh(np.einsum('aij,ajk->ik', lo, sp))
    u = u[:, :6]
    close(e[:6], -2)
    m = SpinOrbitModel.from_hamiltonian(u.conj().T @ np.kron(v, np.eye(2)) @ u,
                                        u.conj().T @ sp @ u, u.conj().T @ lo @ u)
    p = aniso.crystal_field(m, 2.5, axes=frame)
    factor = {2: -2/35, 4: 2/315}
    for (k, q), b in p.stevens().items():
        if k:
            close(b, factor.get(k, 0)*a.get((k, q), 0), 1e-9)
    g_j = 1 + (GE-1) * (35/4 + 3/4 - 12) / (2*35/4)
    close(p.g_matrix, g_j*np.eye(3), 1e-9)
    for options in (dict(kind='S'), dict(kind='L')):
        with pytest.raises(ValueError):
            aniso.crystal_field(m, 2.5, **options)


# ---- magnetism --------------------------------------------------------------------

def test_response_limits():
    # Brillouin function for S = 5/2 and the Curie law.
    s, g, t = 2.5, 2., 3.
    m = spin_model(s, g*np.eye(3), np.zeros((6, 6)))
    b = 1.7
    x = g*MUB_CM*b/(KB_CM*t)
    brillouin = (s+.5)/np.tanh((s+.5)*x) - .5/np.tanh(.5*x)
    r = m.response(t, [0, 0, b])
    close(r.moment_mu_b, [0, 0, g*brillouin])
    close(r.free_energy_cm, -KB_CM*t*np.log(np.sinh((s+.5)*x)/np.sinh(.5*x)))
    close(m.chi_t([1., 300.]), CURIE*g*g*s*(s+1)/3)
    # Curie-Weiss law of the mean field, theta = zJ S(S+1)/(3k).
    zj = -.2
    theta = zj*s*(s+1)/3/KB_CM
    close(m.chi_t([5.], zj=zj)[0]/5, CURIE*g*g*s*(s+1)/3/(5-theta))
    # High temperature: chi T tends to the trace formula of the full manifold.
    d = spin_model(1.5, np.diag([2., 2.2, 2.6]), aniso.assemble(1.5, {(2, 0): 4., (2, 2): 1.}))
    limit = CURIE*np.mean(np.array([2, 2.2, 2.6])**2)*1.5*2.5/3
    dev = [abs(d.chi_t([t])[0]-limit) for t in (1e4, 2e4)]
    assert dev[0] < 1e-3*limit and dev[1] < .6*dev[0]
    # A ferromagnetic mean field above and below its ordering temperature.
    tc = .2*s*(s+1)/3/KB_CM
    close(m.chi_t([1.1*tc], zj=.2)[0], 11*CURIE*g*g*s*(s+1)/3, 1e-6)
    with pytest.raises(RuntimeError):
        m.response(.9*tc, zj=.2)
    assert m.response(.5*tc, [0, 0, .01], zj=.2).spin[2] < -1.5
    for bad in (dict(temperature=0.), dict(temperature=2., field=[1, 2]),
                dict(temperature=2., zj=np.nan)):
        with pytest.raises(ValueError):
            m.response(**bad)


@pytest.mark.parametrize('zj', [0., -.25, .05])
def test_field_derivatives(zj):
    m = spin_model(1.5, np.array([[2., .1, 0], [.2, 2.3, -.1], [0, .1, 3.]]),
                   aniso.assemble(1.5, {(2, 0): 1.5, (2, 1): .3, (2, -2): .4}), 8)
    t, field = 2.5, np.array([.8, -.4, 1.1])
    r = m.response(t, field, zj=zj)
    for h in (2e-3, 1e-3):
        up = [m.response(t, field+v, zj=zj) for v in h*np.eye(3)]
        dn = [m.response(t, field-v, zj=zj) for v in h*np.eye(3)]
        dm = np.array([(a.moment_mu_b-b.moment_mu_b)/(2*h) for a, b in zip(up, dn)]).T
        df = np.array([(a.free_energy_cm-b.free_energy_cm)/(2*h) for a, b in zip(up, dn)])
        close(MOLAR*dm, r.susceptibility_cm3_mol, 1e-6)
        close(-df/MUB_CM, r.moment_mu_b, 1e-6)
    close(r.susceptibility_cm3_mol, r.susceptibility_cm3_mol.T)
    mom, chi = m.powder(t, 1.3, zj=zj, order=23)
    close([mom, chi], m.powder(t, 1.3, zj=zj, order=29), 1e-7)
    h = 1e-3
    up, dn = (m.powder(t, 1.3+v, zj=zj, order=23)[0] for v in (h, -h))
    close(chi, MOLAR*(up-dn)/(2*h), 1e-6)


def test_blocking_barrier():
    # S = 5/2 easy axis with a small transverse term.
    sp = qdpt._spin(2.5)
    h = -3*sp[2]@sp[2] + .1*(sp[0]@sp[0]-sp[1]@sp[1])
    m = spin_model(2.5, 2*np.eye(3), h, 6)
    b = aniso.blocking_barrier(m, [2, 2, 2])
    close(b.gaps_cm, 0, 1e-9)
    close(b.moments_mu_b[::2], -b.moments_mu_b[1::2], 1e-9)
    assert_allclose(abs(b.moments_mu_b[::2]), [5, 3, 1], atol=.1)
    close(b.energies_cm, m.energies_cm[::2], 1e-9)
    rev = b.reversal()
    assert rev[0] < rev[1] < rev[2]
    # Reversal elements from g_X and g_Y of each doublet in the same frame.
    for i, v in enumerate(rev):
        g = aniso.pseudospin(m, 2*i, 2, axes=b.axes).main_values
        close(v, (g[0]+g[1])/6, 1e-8)
    c = aniso.blocking_barrier(m, [2, 1, 1, 2], axes=np.eye(3))
    assert len(c.labels) == 6 and c.reversal()[1] == 0
    for sizes in ([2, 2, 2, 2], [1, 1], [], [0]):
        with pytest.raises(ValueError):
            aniso.blocking_barrier(m, sizes)


# ---- several centers ----------------------------------------------------------------

def test_dimers():
    # Bleaney-Bowers equation for H = -J S1.S2.
    half = spin_model(.5, 2.1*np.eye(3), np.zeros((2, 2)))
    j, t = -30., 40.
    m = aniso.couple([Center(half, 2)]*2, [(0, 1, j)])
    close(m.energies_cm, [0, -j, -j, -j], 1e-9)
    close(m.chi_t([t])[0], CURIE*2.1**2*2/(3+np.exp(-j/(KB_CM*t))))
    # Lande intervals for S = 1 and 3/2.
    a, b = (spin_model(s, 2*np.eye(3), np.zeros((int(2*s+1),)*2), 3) for s in (1, 1.5))
    m = aniso.couple([Center(a, 3), Center(b, 4)], [(0, 1, 2.)])
    close(np.unique(m.energies_cm.round(8)), [0, 5, 8], 1e-7)
    # Point dipoles: the triplet has D = -3/2 (g mu_B)^2/r^3 along r.
    r = np.array([2., 4., -4.])
    m = aniso.couple([Center(half, 2, np.zeros(3)), Center(half, 2, r)], [(0, 1, 100.)],
                     dipolar=True)
    d = aniso.pseudospin(m, 0, 3).zfs()
    ref = -1.5*2.1**2*(nist.ALPHA/2)**2/6**3*nist.HARTREE2WAVENUMBER
    close([d.D_cm, d.E_cm], [ref, 0], 1e-9)
    same_axes(d.axes[:, 2:], r[:, None]/6)


def test_product_space():
    # Three centers with anisotropic, antisymmetric and Ising coupling
    # against explicit Kronecker products.
    s = (.5, 1., 1.5)
    dims = [int(2*x+1) for x in s]
    g = [np.diag([2, 2.1, 2.3]), 2.2*np.eye(3), np.diag([1.9, 2, 2.6])]
    h = [np.zeros((2, 2)), aniso.assemble(1, {(2, 0): 1.}), aniso.assemble(1.5, {(2, 2): .7})]
    local = [spin_model(x, a, b, i) for i, (x, a, b) in enumerate(zip(s, g, h))]
    dm, n1, n2 = [.4, -.7, .2], np.array([1, 1, 0])/np.sqrt(2), np.array([0, .6, .8])
    j01 = aniso.exchange_tensor(-1.2, dm=dm)
    j02 = aniso.exchange_tensor(diagonal=[.5, -.3, .8])
    j12 = aniso.exchange_tensor(ising=(2., n1, n2))
    centers = [Center(c, n) for c, n in zip(local, dims)]
    m = aniso.couple(centers, [(0, 1, j01), (2, 0, j02.T), (1, 2, j12)])

    def product(*mats):
        return np.kron(np.kron(mats[0], mats[1]), mats[2])

    one = [np.eye(n) for n in dims]
    sp = [np.array([product(*[t if k == i else one[k] for k in range(3)])
                    for t in qdpt._spin(s[i])]) for i in range(3)]
    full = sum(product(*[h[i] if k == i else one[k] for k in range(3)]) for i in range(3))
    full = full + 1.2*sum(a@b for a, b in zip(sp[0], sp[1]))
    for i in range(3):
        k, n = (i+1) % 3, (i+2) % 3
        full = full + dm[i]*(sp[0][k]@sp[1][n] - sp[0][n]@sp[1][k])
    full = full - sum(v*a@b for v, a, b in zip([.5, -.3, .8], sp[0], sp[2]))
    full = full - 2*np.einsum('a,aij->ij', n1, sp[1]) @ np.einsum('a,aij->ij', n2, sp[2])
    e = np.linalg.eigvalsh(full)
    close(m.energies_cm, e-e[0], 1e-9)

    def free(b):
        z = sum(np.einsum('a,ab,bij->ij', b, x, y) for x, y in zip(g, sp))
        lev = np.linalg.eigvalsh(full + MUB_CM*z)
        return lev[0] - KB_CM*2*np.log(np.exp(-(lev-lev[0])/(KB_CM*2)).sum())

    field = np.array([1., .5, -2.])
    for step in (2e-3, 1e-3):
        ref = [(free(field-v)-free(field+v))/(2*step*MUB_CM) for v in step*np.eye(3)]
        close(m.response(2., field).moment_mu_b, ref, 1e-6)
    for bad in ([(0, 0, 1.)], [(0, 1, 1.), (1, 0, 1.)], [(0, 3, 1.)], [(0, 1, [1, 2])]):
        with pytest.raises(ValueError):
            aniso.couple(centers, bad)
    for options in (dict(max_states=8), dict(dipolar=True)):
        with pytest.raises(ValueError):
            aniso.couple(centers, **options)


def two_centers():
    a = spin_model(1.5, np.diag([2., 2.2, 2.7]), aniso.assemble(1.5, {(2, 0): 8., (2, 1): 3.}), 1)
    b = spin_model(2., np.diag([2.1, 2.1, 1.9]), aniso.assemble(2, {(2, 0): -3., (2, 2): 1.}), 2)
    return a, b


def test_uncoupled_and_excited():
    a, b = two_centers()
    # No coupling: every response is the sum over centers, also when the
    # exchange basis is truncated, because excited states are added back.
    for na, nb in ((4, 5), (2, 2)):
        m = aniso.couple([Center(a, na), Center(b, nb)])
        for t, f in ((2., [1., 2, -1]), (100., [0, 0, 0])):
            u, v, w = (x.response(t, f) for x in (m, a, b))
            close(u.moment_mu_b, v.moment_mu_b + w.moment_mu_b, 1e-9)
            close(u.susceptibility_cm3_mol, v.susceptibility_cm3_mol + w.susceptibility_cm3_mol)
            close(u.free_energy_cm, v.free_energy_cm + w.free_energy_cm, 1e-9)
    # High temperature limit with coupling is again the sum of Curie constants.
    m = aniso.couple([Center(a, 4), Center(b, 5)], [(0, 1, -2.)])
    close(m.chi_t([1e5])[0], a.chi_t([1e5])[0]+b.chi_t([1e5])[0], 1e-3)


def test_cluster_rotation():
    a, b = two_centers()
    r = Rotation.from_rotvec([.3, 1.2, -.5]).as_matrix()
    x = np.array([[0, 0, 0], [3., 4., 5.]])
    j = aniso.exchange_tensor(1., diagonal=[.1, .2, -.5], dm=[.3, 0, .2])
    m = aniso.couple([Center(a, 4, x[0]), Center(b, 5, x[1])], [(0, 1, j)], dipolar=True)
    n = aniso.couple([Center(a.rotated(r), 4, r@x[0]), Center(b.rotated(r), 5, r@x[1])],
                     [(0, 1, r@j@r.T)], dipolar=True)
    close(m.energies_cm, n.energies_cm, 1e-9)
    f = np.array([.3, 1., -2.])
    close(r @ m.response(3., f).moment_mu_b, n.response(3., r@f).moment_mu_b, 1e-9)


def test_pseudospin_exchange():
    # Ising doublets coupled through pseudospins: H = -J s_z s_z.
    sp = qdpt._spin(2.5)
    m = spin_model(2.5, 2*np.eye(3), -40*sp[2]@sp[2], 9)
    p = aniso.pseudospin(m, 0, 2)
    ops = np.array([p.basis[:2] @ t @ p.basis[:2].conj().T for t in qdpt._spin(.5)])
    c = Center(m, 2, exchange=ops)
    close(aniso.couple([c, c], [(0, 1, [0, 0, 6.])]).energies_cm, [0, 0, 3, 3], 1e-8)
    # The same splitting from real spins: s_z = 5 s~_z, J_spin = J/25.
    e = aniso.couple([Center(m, 2)]*2, [(0, 1, [0, 0, 6/25])]).energies_cm
    close(e, [0, 0, 3, 3], 1e-8)


def test_fit_lines():
    a, b = two_centers()
    centers = [Center(a, 4), Center(b, 5)]
    t = np.array([2., 4, 8, 15, 30, 60, 120, 300])
    data = aniso.couple(centers, [(0, 1, -1.7)]).chi_t(t, zj=-.02)
    fit = aniso.fit_lines(centers, [(0, 1, 0)], t, data, [[-.5], [2.]], zj=0.)
    close(fit.couplings_cm, [-1.7], 1e-5)
    close(fit.zj_cm, -.02, 1e-5)
    assert fit.rms < 1e-7
    fit = aniso.fit_lines(centers, [(0, 1, 0)], t, data, [-.5])
    assert fit.zj_cm == 0 and fit.rms > 1e-4 and fit.stderr[0] > 0
    with pytest.raises(ValueError):
        aniso.fit_lines(centers, [(0, 1, 1)], t, data, [-.5])


# ---- QDPT and ORCA ----------------------------------------------------------------

def test_qdpt_molecules():
    data = json.loads((ROOT / 'benchmarks/data/qdpt_orca7.json').read_text())
    seen = set()
    for sample in data.values():
        if not isinstance(sample, dict) or 'orbitals' not in sample:
            continue
        n = sample['spin']
        seen.add(n)
        mol = gto.M(atom=sample['atom_bohr'], unit='Bohr', basis='def2-tzvp', spin=n, verbose=0)
        r = qdpt.casci(scf.ROHF(mol), n, n, {n/2: 1, n/2-1: 3},
                       mo_coeff=np.asarray(sample['orbitals']), method='1e')
        m = SpinOrbitModel.from_qdpt(r)
        close(m.moment, r.zeeman(), 1e-12)
        field = np.array([1., 2., .5])
        ref, got = r.magnetic_response(4., field), m.response(4., field)
        close(got.moment_mu_b, ref.moment_mu_b, 1e-9)
        close(got.susceptibility_cm3_mol, ref.susceptibility_cm3_mol, 1e-9)
        close(m.powder(4., 3., order=5)[0], r.powder_moment(4., 3., order=5), 1e-9)
        if n == 2:
            close(aniso.pseudospin(m, 0, 3).zfs().tensor_cm, r.zfs().tensor_cm, 1e-5)
        else:
            close(np.sort(aniso.pseudospin(m).main_values), r.kramers_g()[0], 1e-8)
    assert seen == {2, 3}


def test_qdpt_atom():
    # Carbon 3P: L = 1 of the spin-free term, and J = 0, 1, 2 with g_J = 1 + (g_e-1)/2.
    mol = gto.M(atom='C 0 0 0', basis='sto-3g', spin=2, verbose=0)
    ion = gto.M(atom='C 0 0 0', basis='sto-3g', charge=4, verbose=0)
    mo = scf.RHF(ion).run().mo_coeff               # spherical 2p orbitals
    r = qdpt.casci(scf.ROHF(mol), 3, 2, {1: 3}, mo_coeff=mo, method='1e')
    p = aniso.crystal_field(SpinOrbitModel.term_from_qdpt(r, 1.), 1, kind='L')
    assert p.deviation < 1e-8
    close(p.main_values, 1, 1e-8)
    m = SpinOrbitModel.from_qdpt(r)
    close(m.energies_cm[1:4], m.energies_cm[1], 1e-6)
    for first, j in ((1, 1), (4, 2)):
        p = aniso.crystal_field(m, j, first=first)
        assert p.deviation < 1e-6
        close(np.linalg.svd(p.g_matrix)[1], 1 + (GE-1)/2, 1e-6)
    with pytest.raises(ValueError):
        SpinOrbitModel.term_from_qdpt(r, 0)


def test_orca_ito():
    """Isolate errors in the printed ITO-to-Stevens conversion on CoH2."""
    from benchmarks import aniso as bench

    data = json.loads(bench.ITO.read_text())
    assert len(data['components']) == 36
    error, conversion, factors = bench.check_moment(data)
    assert set(error) == {1, 3, 5, 7}
    assert max(error.values()) < 1e-8
    assert conversion < 1e-12
    assert set(factors) == {(5, 3), (5, -3), (7, 7), (7, -7)}
    for sign in (-1, 1):
        close(factors[5, 3*sign], (3.75, 8.75))
        close(factors[7, 7*sign], (107.25, 53.625))


def test_orca_reference():
    # SINGLE_ANISO and POLY_ANISO on the same energies and matrices. The
    # susceptibility contains the rounding of the ORCA unit constants.
    spec = importlib.util.spec_from_file_location('bench', ROOT / 'benchmarks/aniso.py')
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    errors = bench.compare(json.loads(bench.DATA.read_text()))
    assert len(errors) == 42
    for name, error in errors.items():
        limit = 1e-5 if 'chi T' in name or 'torque' in name or 'powder' in name else 1e-7
        assert error < limit, (name, error)
    # ORCA multiplies each average spin component by the field direction in its
    # magnetization with zJ. Without zJ the moments agree.
    weights = bench.direction_weights(json.loads(bench.DATA.read_text()))
    assert max(w[1:].max() for w in weights.values()) < 1e-5
    assert max(weights[k][0] for k in ('co_zj0', 'ni_zj0')) < 1e-5
    assert weights['co_zj'][0] > .01
