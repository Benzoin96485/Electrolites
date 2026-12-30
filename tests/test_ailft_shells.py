"""Two-shell and extended-space AILFT against quadrature, dense algebra and limits.

Run from the repository root. The stored ORCA 7.0.0 comparison is
benchmarks/ailft_shells.py. See docs/M4_AILFT_SHELLS.md.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import ao2mo, fci, gto, lib, mcscf, scf
from pyscf.data import nist
from scipy.spatial.transform import Rotation

from electrolites import ailft, cas_xray, ormas
from electrolites import ailft_shells as shells

CM = nist.HARTREE2WAVENUMBER


def close(x, y, tol=1e-10):
    assert_allclose(x, y, rtol=0, atol=tol)


def radial_integral(k, ra, rb, rc, rd, r, w):
    """R^k(ab,cd) = int int r<^k/r>^(k+1) Ra Rb(1) Rc Rd(2) r1^2 r2^2.

    r, w: Gauss-Legendre panels (npanel, npoint). The inner integral is done
    in every panel with the interpolating polynomial, so the kink is exact.
    """
    x, _ = np.polynomial.legendre.leggauss(r.shape[1])
    vander = np.polynomial.legendre.legvander(x, len(x) - 1)
    upper = np.array([np.polynomial.legendre.legval(x, np.polynomial.legendre.legint(e, lbnd=-1))
                      for e in np.eye(len(x))]).T @ np.linalg.inv(vander)
    half = w.sum(1)[:, None]/2

    def inner(f):
        """int_0^r f at every point."""
        part = half*(f @ upper.T)
        return part + np.r_[0, np.cumsum((f*w).sum(1))[:-1]][:, None]
    p, q = ra*rb*r*r, rc*rd*r*r
    return float(np.sum(w*(p*r**(-k-1)*inner(q*r**k) + q*r**(-k-1)*inner(p*r**k))))


def radial_grid(rmax=40., npanel=200, n=12):
    x, w = np.polynomial.legendre.leggauss(n)
    edge = np.r_[0, np.geomspace(1e-5, rmax, npanel)]
    h = np.diff(edge)[:, None]/2
    return edge[:-1, None] + h*(x + 1), h*w


def radial_functions(mol, active, layout, r):
    """R(r) of each shell by angular projection of the orbitals."""
    xyz, wa = ailft._angular_grid(max(s.ell for s in layout))
    out = [np.zeros(r.size) for _ in layout]
    for ray, x in zip(xyz, wa):
        ao = mol.eval_gto('GTOval_sph', r.reshape(-1, 1)*ray, cutoff=1e-30).dot(active)
        for f, s in zip(out, layout):
            f += x*(ao[:, s.cut] @ ailft._ylm(ray[None], s.ell)[0])/s.size
    return [f.reshape(r.shape) for f in out]


def quadrature(mol, active, labels):
    layout = shells.layout(labels)
    r, w = radial_grid()
    f = radial_functions(mol, active, layout, r)
    names = list(shells.slater_operators(layout))
    keys = {s.label[1]: x for s, x in zip(layout, f)}
    out = {}
    for name in names:
        kind, k, z = name[0], int(name[1]), name[2:]
        z = {'F': z[0]*2 + z[1]*2, 'G': z*2, 'R': z}[kind]
        out[name] = radial_integral(k, *(keys[x] for x in z), r, w)
    return out


def test_slater_operators():
    names = {('1s', '3d'): ['F0ss', 'F0sd', 'G2sd', 'R2sddd', 'F0dd', 'F2dd', 'F4dd'],
             ('2p', '3d'): ['F0pp', 'F2pp', 'F0pd', 'F2pd', 'G1pd', 'G3pd', 'F0dd', 'F2dd',
                            'F4dd']}
    for pair in (('1s', '2p'), ('1s', '3d'), ('2p', '3d'), ('2p', '4f'), ('3d', '4f'),
                 ('2s', '4f')):
        ops = shells.slater_operators(shells.layout(pair))
        if pair in names:
            assert list(ops) == names[pair]
        # One Gaussian per shell: libcint integrals have exactly this form
        ell = [shells.LETTERS.index(x[1]) for x in pair]
        mol = gto.M(atom='He 0 0 0', basis={'He': [[ell[0], [2.1, 1.]], [ell[1], [.8, 1.]]]},
                    verbose=0)
        eri = mol.intor('int2e')
        x = shells.slater_integrals(eri, shells.layout(pair))
        close(sum(x[k]*t for k, t in ops.items()), eri, 1e-12)
        ref = quadrature(mol, np.eye(mol.nao), pair)
        close([x[k] for k in ref], [*ref.values()], 1e-9)
    # Two shells with the same l
    layout = shells.layout(('3d', '4d'))
    mol = gto.M(atom='He 0 0 0', basis={'He': [[2, [2.1, 1.]], [2, [.8, 1.]]]}, verbose=0)
    s = mol.intor('int1e_ovlp')
    c = np.linalg.inv(np.linalg.cholesky(s)).T
    eri = ao2mo.restore(1, ao2mo.full(mol, c), 10)
    x = shells.slater_integrals(eri, layout)
    ops = shells.slater_operators(layout)
    assert len(ops) == 18 and {'G03d4d', 'R23d3d3d4d'} <= set(ops)
    close(sum(x[k]*t for k, t in ops.items()), eri, 1e-12)


def random_model(labels, seed=1):
    rng = np.random.default_rng(seed)
    layout = shells.layout(labels)
    n = shells._norb(layout)
    v = .05*rng.normal(size=(n, n))
    v = v + v.T - 2*np.eye(n)
    v[layout[0].cut, layout[0].cut] -= 20*np.eye(layout[0].size)
    f = {k: (.9 if k[1] == '0' else .1 + .3*rng.random())
         for k in shells.slater_operators(layout)}
    return v, f


def test_terms_and_recovery():
    # s1 d1: 3D and 1D are split by 2 G2/5
    f = {'F0ss': .3, 'F0sd': .5, 'G2sd': .2, 'F0dd': .7}
    h = shells.model_integrals(np.zeros((6, 6)), f, ('4s', '3d'))
    r = shells.fit(*h, 2, ('3d', '4s'), limits={'4s': (1, 1), '3d': (1, 1)})
    close(r.energies[1.], [.5 - .2/5]*5)
    close(r.energies[0.], [.5 + .2/5]*5)
    # All parameters of random models, and of added matrices for two spins
    # whose traces cancel in the smaller projection
    for labels, n in ((('1s', '3d'), 5), (('2p', '3d'), 12), (('5d', '4f'), 2),
                      (('2s', '2p'), 4), (('3p', '4f'), 3)):
        v, f = random_model(labels)
        h1, h2 = shells.model_integrals(v, f, labels)
        spins = None if n != 3 else (.5,)
        r = shells.fit(h1, h2, n, labels, spins=spins, energies=False)
        assert not r.undetermined and r.rank == r.nparameter and r.residual < 1e-12
        close(r.v, v)
        close([r.slater[k] for k in f], [*f.values()])
        v2, f2 = random_model(labels, 7)
        f2 = {k: f[k] if k.startswith('F0') else x for k, x in f2.items()}
        g1, g2 = shells.model_integrals(v2, f2, labels)
        full = shells._limits(r.shells, None)[0]
        spins = spins or shells._spins(r.shells, (full,), n, None)
        add = {}
        for s in spins:
            sp = shells._space(full, n, s)
            t = cas_xray._spin_basis(sp, s)
            add[s] = [t @ (t.T @ (shells._operator(sp, g1, g2) - shells._operator(sp, h1, h2))
                           @ t) @ t.T]
        q = shells.fit(h1, h2, n, labels, spins=tuple(spins), corrections=add)
        assert q.residual < 1e-8 and q.energy_rms < 1e-10
        close(q.v, v2, 1e-9)
        close([q.slater[k] for k in f2], [*f2.values()], 1e-9)


@lru_cache(None)
def nickel():
    mol = gto.M(atom='Ni 0 0 0', basis='def2-svp', charge=2, spin=2, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    assert mf.converged
    # The ROHF state selects two holes out of a degenerate 3d shell.
    # Start the complete manifold optimization from angularly averaged
    # radial orbitals so that arbitrary hole rotations cannot split terms.
    from pyscf.scf.atom_hf import AtomSphAverageRHF
    e, c = AtomSphAverageRHF(mol).eig(mf.get_fock(), mf.get_ovlp())
    idx = e.argsort(kind='stable')
    assert np.ptp(e[idx[9:14]]) < 1.e-12
    return mf, ailft.ailft(mf, 8, soc='exact', mo_coeff=c[:, idx], conv_tol=1.e-11)


def test_free_ion():
    mf, one = nickel()
    for label, n in (('1s', 10), ('2p', 14), ('3s', 10), ('3p', 14), ('4s', 8), ('4p', 8)):
        mo, col, nelec = shells.add_shell(mf, one, label)
        assert nelec == n and set(col) == {label, '3d'}
        limits = {'4p': (0, 1)} if label == '4p' else None
        r = shells.two_shell(mf, mo, col, nelec, limits=limits, soc='1e')
        f = r.casci
        assert f.energy_rms < 1e-8 and f.residual < 1e-9
        ref = quadrature(mf.mol, r.active, (label, '3d'))
        for k, x in f.slater.items():
            if k not in f.undetermined:
                close(x, ref[k], 2e-8)
        assert (f.undetermined == ()) == (limits is None)
        assert set(r.zeta) == {'3d'} | ({label} if label[1] == 'p' else set())
        assert max(r.zeta_rms.values()) < 1e-9
        close(r.somf[:, f.shells[0].cut, f.shells[1].cut], 0, 1e-7)
        if label == '2p':
            orca = json.loads((Path(__file__).resolve().parents[1] /
                              'benchmarks/data/ailft_shells_orca7.json').read_text())['Ni_2p3d']
            close([f.integrals[k] for k in ('F0pp', 'F0pd', 'F0dd')], orca['integrals'], 4e-6)
            # ORCA's fitted F0dd differs from the printed underlying integral.
            assert abs(f.slater['F0dd'] - orca['casscf']['F0dd']) > .1
            assert set(r.occupations) == {'2p', '3d'}
            close(sum(r.occupations.values()), 14)
            # CASCI energies from PySCF
            mc = mcscf.CASCI(mf, 8, (8, 6))
            c = np.hstack([r.core, r.active])
            mc.fcisolver.nroots = 10
            close(mc.kernel(c)[0], f.energies[1.][:10] + r.ecore, 1e-8)
            # SOMF constants with the density of the one-shell calculation
            q = shells.two_shell(mf, mo, col, 14, soc='exact', occupations={'2p': 6, '3d': 8})
            close(q.zeta['3d'], one.zeta, 1e-9)
            assert q.zeta['2p'] > 50*q.zeta['3d']


@lru_cache(None)
def complex_(rotate=False):
    mol = gto.M(atom='Ni 0 0 0; F 1.85 .1 .2; F -.6 1.7 .1', basis={
        'Ni': 'def2-svp', 'F': '6-31g'}, spin=2, verbose=0)
    if rotate:
        rot = Rotation.from_rotvec([.4, -.7, .9]).as_matrix()
        mol.set_geom_(mol.atom_coords() @ rot.T, unit='Bohr')
    # Independent orbital optimizations are sensitive to the reduction
    # order in the augmented Hessian. Use a reproducible solver path and
    # a tighter CASSCF gradient than the default 1e-5.
    with lib.with_omp_threads(1):
        mf = scf.ROHF(mol).newton().run(conv_tol=1e-12)
        assert mf.converged
        return mf, ailft.ailft(mf, 8, conv_tol=1e-11, conv_tol_grad=2e-6)


def test_molecule():
    mf, one = complex_()
    mo, col, n = shells.add_shell(mf, one, '2p')
    r = shells.two_shell(mf, mo, col, n, soc='1e')
    f = r.casci
    assert 1e-4 < f.energy_rms < 1e-2 and not f.undetermined
    # One-shell limits: a filled 2p shell, and a single shell
    lf = one.casscf
    q = shells.two_shell(mf, mo, col, n, limits={'2p': (6, 6)}).casci
    close(q.levels['3d'], lf.orbital_energies, 1e-9)
    close([q.slater['F2dd'], q.slater['F4dd']], [lf.slater[2], lf.slater[4]], 1e-9)
    close(q.energy_rms, lf.energy_rms, 1e-9)
    q = shells.fit(one.h1, one.h2, 8, '3d')
    close(q.v, lf.v, 1e-9)
    close([*q.slater.values()], [*lf.slater.values()], 1e-9)
    close([q.residual, q.matrix_rms, q.energy_rms],
          [lf.residual, lf.matrix_rms, lf.energy_rms], 1e-9)
    # Least squares: the error grows quadratically around the solution
    rng = np.random.default_rng(3)
    ref = f.matrix_rms
    fixed = {f'V[{i},{j}]': f.v[i, j] for i in range(8) for j in range(i+1)} | f.slater
    keys = [k for k in fixed if not k.startswith('F0')]
    for _ in range(2):
        d = 1e-3*rng.normal(size=len(keys))
        e = [shells.fit(r.h1, r.h2, n, ('2p', '3d'), energies=False, fixed=fixed | {
            k: fixed[k] + t*x for k, x in zip(keys, d)}).matrix_rms**2 - ref**2
             for t in (1, -1, .5)]
        assert e[0] > 0
        close(e[1]/e[0], 1, 1e-6)
        close(e[2]/e[0], .25, 1e-6)
    # Any rotation and phases inside both shells and in the core
    u = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    w = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    mo2 = mo.copy()
    mo2[:, col['3d']] = mo[:, col['3d']] @ u
    mo2[:, col['2p']] = -mo[:, col['2p']] @ w
    q = shells.two_shell(mf, mo2, col, n).casci
    close(q.v, f.v, 1e-8)
    close([*q.slater.values()], [*f.slater.values()], 1e-9)
    # The fitted model in an independent CI solver
    h1, h2 = shells.model_integrals(f.v, f.slater, ('2p', '3d'))
    e = fci.direct_spin1.FCI().kernel(h1, h2, 8, (8, 6), nroots=5)[0]
    close(e, f.fitted_energies[1.][:5], 1e-8)

    # Rotation of the molecule
    mf2, one2 = complex_(True)
    mo2, col2, _ = shells.add_shell(mf2, one2, '2p')
    r2 = shells.two_shell(mf2, mo2, col2, n, soc='1e')
    rot = Rotation.from_rotvec([.4, -.7, .9]).as_matrix()
    grid = rng.normal(size=(20, 3))
    d = np.zeros((8, 8))
    for s in f.shells:
        y, y2 = (ailft._ylm(x, s.ell) for x in (grid, grid @ rot.T))
        d[s.cut, s.cut] = np.linalg.lstsq(y, y2, rcond=None)[0]
    # First rotate the converged orbitals analytically, keeping the
    # physical density fixed. This isolates integral and fit covariance
    # from the error in two independent orbital optimizations.
    # ao_rotation_matrix takes the axes of the coordinate frame.
    frame = gto.mole.ao_rotation_matrix(mf.mol, rot.T)
    close(frame @ mf.get_ovlp() @ frame.T, mf2.get_ovlp(), 1e-12)
    transported = frame @ mo
    paired = shells.two_shell(mf2, transported, col, n, soc='1e')
    close(paired.casci.v, d.T @ f.v @ d, 1e-9)
    close([*paired.casci.slater.values()], [*f.slater.values()], 1e-10)
    close([*paired.zeta.values()], [*r.zeta.values()], 1e-10)
    close(paired.casci.energy_rms, f.energy_rms, 1e-10)
    close(r2.casci.v, d.T @ f.v @ d, 1e-6)
    close([*r2.casci.slater.values()], [*f.slater.values()], 1e-6)
    close([*r2.zeta.values()], [*r.zeta.values()], 1e-7)
    close(r2.casci.energy_rms, f.energy_rms, 1e-7)


def test_core_hole_manifold():
    mf, one = complex_()
    mo, col, n = shells.add_shell(mf, one, '2p')
    u = np.linalg.qr(np.random.default_rng(1).normal(size=(5, 5)))[0]
    mo[:, col['3d']] = mo[:, col['3d']] @ u
    for space, limits in (('ras', {'2p': (5, 6)}),
                          ('cvs', [{'2p': (6, 6)}, {'2p': (5, 5)}])):
        m = cas_xray.states(mf, col['2p'], col['3d'], 8, {1.: None, 0.: None}, mo_coeff=mo,
                            space=space)
        f, act = shells.from_manifold(m, '2p', '3d')
        q = shells.two_shell(mf, mo, col, n, limits=limits)
        close(act, q.active, 1e-9)
        for s, sec in m.sectors.items():
            close(np.sort(sec['ci_energy']), np.sort(f.energies[s]) + m.integrals[2], 1e-8)
        known = [k for k in f.slater if k not in f.undetermined]
        assert set(f.slater) - set(known) == {'F2pp'}
        close([f.slater[k] for k in known], [q.casci.slater[k] for k in known], 1e-9)
        close(f.levels['3d'], q.casci.levels['3d'], 1e-9)
        # Shifts that depend only on the number of core holes move no F, G
        for sec in m.sectors.values():
            sec['shift'] = np.where(sec['kind'] == 'core', -.5, -.2)
        if space == 'cvs':
            g, _ = shells.from_manifold(m, '2p', '3d')
            close([g.slater[k] for k in known], [f.slater[k] for k in known], 1e-9)
            close(g.energy_rms, f.energy_rms, 1e-9)
    # The ORMAS solver with the model integrals, without coupling of the blocks
    h1, h2 = shells.model_integrals(np.nan_to_num(f.v), q.casci.slater | {'F2pp': 0.},
                                    ('2p', '3d'))
    e = ormas.ORMASSolver([(3, 6, 6), (5, 8, 8)]).kernel(h1, h2, 8, (8, 6), nroots=2)[0]
    ref = shells.fit(h1, h2, 14, ('2p', '3d'), limits={'2p': (6, 6)}).energies[1.]
    close(e, ref[:2], 1e-8)


def test_nevpt2():
    mf, one = nickel()
    mo, col, n = shells.add_shell(mf, one, '3s')
    r = shells.two_shell(mf, mo, col, n, pt2='sc-nevpt2')
    f = r.nevpt2
    for s, e in r.casci.energies.items():
        close(np.sort(e + r.shifts[s]), np.sort(f.energies[s]), 1e-9)
    # Averaged shifts keep the spherical symmetry
    close(f.levels['3d'], 0, 1e-7)
    assert abs(f.slater['F2dd']/r.casci.slater['F2dd'] - .94) < .04
    assert f.fixed == ('F0ss', 'F0dd') and r.casci.fixed == ('F0ss', 'F0sd', 'F0dd')
    close([f.slater[k] for k in f.fixed], [r.casci.slater[k] for k in f.fixed])
    assert shells._monopoles(shells.layout(('3d', '4d')), True) == ('F03d3d', 'F04d4d')


@lru_cache(None)
def vanadium():
    mol = gto.M(atom='V 0 0 0', basis='def2-svp', charge=2, spin=3, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    return mf, ailft.ailft(mf, 3)


def extended():
    """Orbitals with 3s | 3d | 4s as extended space of V2+."""
    mf, one = vanadium()
    mo, col, _ = shells.add_shell(mf, one, '3s')
    mo4, col4, _ = shells.add_shell(mf, one, '4s')
    act = np.hstack([mo[:, col['3s']], one.active, mo4[:, col4['4s']]])
    core = np.delete(mo[:, :9], col['3s'], axis=1)
    vir = np.delete(mo4[:, 14:], col4['4s'] - 14, axis=1)
    u = np.linalg.qr(np.random.default_rng(2).normal(size=(7, 7)))[0]
    return mf, one, np.hstack([core, act @ u, vir])


def test_extended_space():
    mf, one, mo = extended()
    out = {k: shells.esailft(mf, one, mo, 7, internal=1, method=k)
           for k in ('van-vleck', 'partition')}
    r = out['van-vleck']
    # The model space alone is the one-shell calculation
    close(r.bare.v, one.casscf.v, 1e-8)
    close([*r.bare.slater.values()], [*one.casscf.slater.values()], 1e-8)
    filled = 2*r.h1[0, 0] + r.h2[0, 0, 0, 0]
    for s, ne in ((1.5, (4, 1)), (.5, (3, 2))):
        # Dense algebra over all determinants of the extended space
        dim = np.prod([fci.cistring.num_strings(7, k) for k in ne])
        _, h = fci.direct_spin1.pspace(r.h1, r.h2, 7, ne, np=dim)
        a, b = (fci.cistring.make_strings(range(7), k) for k in ne)
        inside = np.array([(x & y & 1) == 1 and (x | y) < 64 for x in a for y in b])
        haa, hab, hbb = h[np.ix_(inside, inside)], h[np.ix_(inside, ~inside)], h[
            np.ix_(~inside, ~inside)]
        w, u = np.linalg.eigh(haa)
        full = np.zeros((len(w), dim))
        full[:, inside] = u.T
        ss = np.array([fci.spin_op.spin_square0(x.reshape(len(a), len(b)), 7, ne)[0]
                       for x in full])
        u, w = (x[..., abs(ss - s*(s + 1)) < 1e-6] for x in (u, w))
        close(w, r.bare.energies[s] + filled, 1e-8)
        ek, z = np.linalg.eigh(hbb)
        g = u.T @ hab @ z
        ref = np.diag(w) - .5*np.einsum('ik,jk,ijk->ij', g, g,
                                        1/(ek - w[:, None, None]) + 1/(ek - w[None, :, None]))
        close(np.linalg.eigvalsh(ref), np.linalg.eigvalsh(r.hamiltonians[s]) + filled, 1e-8)
        close(np.sort(r.field.energies[s]), np.linalg.eigvalsh(r.hamiltonians[s]), 1e-8)
        x = g/(ek - w[0])
        ref = np.diag(w) - x @ g.T - .5*(w[:, None] + w - 2*w[0])*(x @ x.T)
        close(np.linalg.eigvalsh(ref),
              np.linalg.eigvalsh(out['partition'].hamiltonians[s]) + filled, 1e-8)
        # Closer to the exact levels than the bare Hamiltonian
        exact = np.linalg.eigvalsh(h)
        if s == 1.5:
            for x in out.values():
                y = np.linalg.eigvalsh(x.hamiltonians[s]) + filled
                assert abs(y - exact[:10]).max() < .1*abs(w - exact[:10]).max()
    # Spherical symmetry
    for x in out.values():
        close(x.field.levels['3d'], 0, 1e-7)
        assert x.field.slater['F2dd'] < x.bare.slater['F2dd']
    # No outer space
    act = one.active
    q = shells.esailft(mf, one, np.hstack([one.core, act]), 5, internal=0)
    close([*q.field.slater.values()], [*one.casscf.slater.values()], 1e-8)


def test_decoupled_outer_preserves_close_levels():
    # Adjacent gaps below 1e-8 Eh do not justify replacing the model
    # eigenvalues by a common mean. Here H_AB = 0 exactly.
    levels = 8e-9 * np.arange(5)
    h1 = np.diag(np.r_[levels, 2.])
    for method in ('van-vleck', 'partition'):
        e, h, _, weight = shells.effective_hamiltonian(
            h1, np.zeros((6,) * 4), 0, 1, .5, method=method)
        close(e, levels, 1e-14)
        close(h, np.diag(levels), 1e-14)
        close(weight, 0., 1e-14)


def test_partition_response():
    """Differentiate the exact one-electron Schur complement with a dense outer block."""
    energy = np.array([-.43, -.1, .04, .17, .27])
    b = np.array([[1.4, .22], [.22, 1.8]])
    v = np.random.default_rng(105).normal(scale=.09, size=(5, 2))
    h = np.block([[np.diag(energy), v], [v.T, b]])
    eri = np.zeros((7,)*4)
    e, eff, u, weights = shells.effective_hamiltonian(h, eri, 0, 1, .5, method='partition')
    close(e, energy)

    def schur(x):
        return np.diag(energy) - v @ np.linalg.solve(b - x*np.eye(2), v.T)

    errors = []
    for step in (.01, .005):
        slope = (schur(e[0] + step) - schur(e[0] - step))/(2*step)
        # For B above the model space the derivative must be negative semidefinite.
        assert np.linalg.eigvalsh(slope).max() < 1e-12
        correction = .5*(e[:, None] + e - 2*e[0])*slope
        errors.append(np.linalg.norm(u @ eff @ u.T - schur(e[0]) - correction))
        close(weights, -np.diag(slope), 2e-6)
    assert errors[1] < 2e-7 and 3.9 < errors[0]/errors[1] < 4.1
    # Diagonalize only the outer space. Its exact resolvent is invariant
    # to this operation. Dropping off-diagonal elements before rotating is not.
    rot = np.eye(7)
    rot[5:, 5:] = np.linalg.eigh(b)[1]
    for method in ('partition', 'van-vleck'):
        def reduced(h1):
            _, x, c, _ = shells.effective_hamiltonian(h1, eri, 0, 1, .5, method=method)
            return c @ x @ c.T
        close(reduced(rot.T @ h @ rot), reduced(h), 1e-12)
    diagonal = np.diag(energy) - (v/(b.diagonal()-e[0])) @ v.T
    assert np.linalg.norm(diagonal-schur(e[0])) > 1e-4
    assert_raises(ValueError, shells.effective_hamiltonian, h, eri, 0, 1, .5, method='other')
    assert_raises(ValueError, shells.effective_hamiltonian, h, eri, 3, 1, .5)


def test_correction_validation():
    h1, h2 = np.eye(5), np.zeros((5,)*4)
    for bad in ({0: []}, {.5: []}, {.5: [np.zeros((2, 2))]}, {.5: [np.tri(5)]}):
        assert_raises(ValueError, shells.fit, h1, h2, 1, '3d', corrections=bad)
    assert_raises(NotImplementedError, shells.fit, h1.astype(complex), h2, 1, '3d')
    assert_raises(ValueError, shells.fit, h1, h2, 1, '3d', fixed={'F0dd': np.nan})


def test_input_errors():
    mf, one = nickel()
    mo, col, n = shells.add_shell(mf, one, '2p')
    for bad in ('3', '2d', '3x', '3d'):
        assert_raises(ValueError, shells.add_shell, mf, one, bad)
    assert_raises(ValueError, shells.add_shell, mf, one, '9s')
    for kw in ({'atom': 1}, {'spins': (3.,)}, {'spins': (.5,)}, {'spins': ()},
               {'limits': {'3p': (5, 6)}}, {'limits': [{'2p': (5, 6)}, {'2p': (6, 6)}]},
               {'fixed': ('F0',)}, {'pt2': 'caspt2'}, {'soc': 'x'}, {'backend': 'x'},
               {'pt2_single_cutoff': 1e-6}, {'dense_limit': 5},
               {'pt2': 'sc-nevpt2', 'pt2_single_cutoff': np.nan},
               {'pt2': 'sc-nevpt2', 'limits': {'2p': (5, 6)}},
               {'soc': '1e', 'occupations': {'2p': 6}}):
        assert_raises(ValueError, shells.two_shell, mf, mo, col, n, **kw)
    for c in ({'2p': col['2p']}, {'2p': [0, 1, 2], '3d': col['3d']},
              {'2p': col['3d'][:3], '3d': col['3d']}):
        assert_raises(ValueError, shells.two_shell, mf, mo, c, n)
    assert_raises(ValueError, shells.two_shell, mf, mo, col, 13)
    assert_raises(ValueError, shells.fit, np.eye(8), np.zeros((8,)*4), 16, ('2p', '3d'))
    assert_raises(ValueError, shells.fit, np.eye(7), np.zeros((8,)*4), 4, ('2p', '3d'))
    assert_raises(ValueError, shells.model_integrals, np.eye(8), {'F1pd': 1.}, ('2p', '3d'))
    for kw in ({'internal': 1}, {'internal': 0, 'method': 'x'}):
        assert_raises(ValueError, shells.esailft, mf, one, np.hstack([one.core, one.active]), 5,
                      **kw)
    m = cas_xray.states(mf, col['2p'], col['3d'], 8, {1.: (7, None)}, mo_coeff=mo)
    assert_raises(ValueError, shells.from_manifold, m, '2p', '3d')


if __name__ == '__main__':
    for key, func in list(globals().items()):
        if key.startswith('test_'):
            func()
            print(key)
