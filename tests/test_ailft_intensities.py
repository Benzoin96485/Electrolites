"""Independent oscillator sums, spinors, hole determinants and molecular RAS."""
from math import gamma

import numpy as np
import pytest
from pyscf import gto
from pyscf.data.nist import ALPHA

from electrolites import ailft_intensities as xas
from electrolites import ailft_three_soc as soc


def close(a, b, tol=1.e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0.)


V = np.diag(np.repeat([0., .4, 1.2], [1, 3, 5]))
D, Q = xas.radial_moments(dict(sp=.8, pd=-1.2), dict(ss=.9, pp=1.1, dd=3., sd=.4))


def test_radial_gaussian_ao_integrals():
    """Unit-normalized solid harmonics times exp(-a_l r^2), against libcint."""
    a = [.9, 1.1, .4]
    mol = gto.M(atom='H 0 0 0', spin=1, verbose=0, basis=[[i, [v, 1.]] for i, v in enumerate(a)])

    def moment(i, j, k):
        t = (i+j+k+3)/2
        norm = [np.sqrt(2*(2*v)**(ell+1.5)/gamma(ell+1.5)) for ell, v in enumerate(a)]
        return norm[i]*norm[j]*gamma(t)/(2*(a[i]+a[j])**t)

    r, rr = xas.radial_moments(dict(sp=moment(0, 1, 1), pd=moment(1, 2, 1)),
                               dict(ss=moment(0, 0, 2), pp=moment(1, 1, 2),
                                    dd=moment(2, 2, 2), sd=moment(0, 2, 2)))
    close(r, mol.intor('int1e_r'), 2.e-14)
    close(rr, mol.intor('int1e_rr').reshape(3, 3, 9, 9), 2.e-14)
    close(D[:, 0, 1:4], .8*np.eye(3)/np.sqrt(3))


def test_radial_sum_rules_and_translation():
    x = xas.model(V, {}, None, 1, D, quadrupole=Q)
    g = xas.group_lines(x)
    assert len(g['energy']) == 2
    close(g['energy'], [.4, 1.2])
    close(g['f_length'], [2*.4*.8**2/3, 0.])
    close(g['f_quadrupole_length'], [0., ALPHA**2*1.2**3*.4**2/30], 1.e-18)
    close(g['initial_occupations'], [[1., 0., 0.]]*2)
    close(g['final_occupations'], [[0., 1., 0.], [0., 0., 1.]])
    a = np.array([1.2, -.3, .79])
    off = np.einsum('a,bij->abij', a, D)
    r = D-a[:, None, None]*np.eye(9)
    rr = Q-off-off.swapaxes(0, 1)+np.outer(a, a)[:, :, None, None]*np.eye(9)
    y = xas.model(V, {}, None, 1, r, quadrupole=rr, origin=a)
    g2 = xas.group_lines(y)
    close(g2['f_length'], g['f_length'])
    close(g2['f_quadrupole_length'][1], g['f_quadrupole_length'][1], 1.e-18)
    assert g2['f_quadrupole_length'][0] > 1.e-8
    close(y['dipoles']-x['dipoles'], a[:, None, None]*np.eye(18))
    close(y['origin'], a)
    grid = np.linspace(0., 40., 2001)
    line = xas.spectrum(y, grid, model='electric', fwhm_ev=.3)
    close(line.sum()*.02, g2['f_electric_length'].sum())


def _spinor(h, z):
    sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    return np.kron(np.eye(2), h) + .5j*sum(np.kron(s, a) for s, a in zip(sigma, z))


def _blocks(energies, count, dip, quad):
    """Squares of Frobenius norms between two entire eigenspaces."""
    groups = np.split(np.arange(len(energies)), np.flatnonzero(np.diff(energies) > 1.e-9)+1)
    assert len(groups[0]) == count
    e, d, q = [], [], []
    for group in groups[1:]:
        gap = energies[group[0]]-energies[0]
        a, b = dip[:, :count, group], quad[:, :, :count, group]
        tr = b[0, 0]+b[1, 1]+b[2, 2]
        e.append(gap)
        d.append(2*gap*np.vdot(a, a).real/(3*count))
        q.append(ALPHA**2*gap**3*(np.vdot(b, b)-np.vdot(tr, tr)/3).real/(20*count))
    return e, d, q


@pytest.mark.parametrize('n', [1, 17])
def test_direct_spinors_and_particle_hole(n):
    zeta = {'2p': .61, '3d': .23}
    x = xas.model(V, {}, zeta, n, D, quadrupole=Q)
    f = _spinor(V, soc.model_integrals(zeta))
    e, u = np.linalg.eigh(f if n == 1 else f.trace()*np.eye(18)-f.T)

    def apply(op):
        op = -np.kron(np.eye(2), op)
        if n == 17:
            op = op.trace(axis1=-2, axis2=-1)[..., None, None]*np.eye(18)-op.swapaxes(-2, -1)
        return u.conj().T @ op @ u

    close(x['energies'], e)
    gaps, d, q = _blocks(e, 2 if n == 1 else 6, apply(D), apply(Q))
    g = xas.group_lines(x)
    close(g['energy'], gaps)
    close(g['f_length'], d)
    close(g['f_quadrupole_length'], q, 1.e-17)
    # The 3d_5/2 ground hole cannot absorb into 2p_1/2.
    if n == 17:
        assert g['f_length'][1] > .1 and g['f_length'][3] < 1.e-25


def random_input():
    rng = np.random.default_rng(323)
    h = rng.normal(size=(9, 9))*.04
    h = V+h+h.T
    b = rng.normal(size=(6, 9, 9))*.016
    b = b+b.transpose(0, 2, 1)
    z = rng.normal(size=(3, 9, 9))*.035
    z = z-z.transpose(0, 2, 1)
    return h, np.einsum('ipq,irs->pqrs', b, b), z


def test_two_hole_wedge_and_beam():
    """Explicit two-hole product basis, antisymmetrized with no spin adaptation."""
    h, g, z = random_input()
    x = xas.absorption(h, g, 16, D, quadrupole=Q, z=z, core_holes=1, initial=5,
                       temperature=1800.)
    # Close the full shell. Removing a particle transposes the spinor Fock term.
    j = 2*np.einsum('pqkk->pq', g) - np.einsum('pkkq->pq', g)
    e0 = 2*np.trace(h) + np.trace(j)
    f = -_spinor(h+j, z).T
    # Two holes in d or one core hole plus one d hole.
    a, b = np.triu_indices(18, 1)
    k = (a % 9 >= 4) | (b % 9 >= 4)
    a, b = a[k], b[k]
    w = np.zeros((18, 18, len(a)))
    w[a, b, np.arange(len(a))] = 1/np.sqrt(2)
    w[b, a, np.arange(len(a))] = -1/np.sqrt(2)
    a, b, c, d = np.ogrid[:18, :18, :18, :18]
    v = g[a % 9, c % 9, b % 9, d % 9]*(a//9 == c//9)*(b//9 == d//9)
    op = np.kron(f, np.eye(18))+np.kron(np.eye(18), f)+v.reshape(324, 324)
    w = w.reshape(324, -1)
    e, u = np.linalg.eigh(w.T @ op @ w)
    close(x['energies'], e0+e)
    assert min(np.diff(e)) > 1.e-6  # only phases are free in this example
    y = w @ u

    def moment(op):
        # Electronic moment relative to a closed shell.
        r = np.kron(np.eye(2), op)
        val = (r.T @ y.reshape(18, -1)).reshape(324, -1)
        return 2*y.conj().T @ val-np.eye(len(e))*r.trace()

    dip = np.array([moment(o) for o in D])
    quad = np.array([[moment(o) for o in row] for row in Q])
    close(abs(x['dipoles']), abs(dip), 1.e-10)
    close(abs(x['quadrupoles']), abs(quad), 2.e-10)
    initial, final = x['initial'], x['final']
    p = np.exp(-(e[:5]-e[0])/(3.16681156e-6*1800.))
    close(x['populations'], p/p.sum(), 2.e-8)
    beam = np.array([1., 1j, 0.])/np.sqrt(2.)
    lines = xas.polarized(x, [0., 0., 1.], beam)
    a = beam @ dip[:, final, initial]
    b = .5j*ALPHA*(e[final]-e[initial])*(beam @ quad[:, 2, final, initial])
    factor = 2*x['energy']*x['populations'][initial]
    close(lines['f_electric_length'], factor*abs(a+b)**2)
    close(lines['f_interference_length'], 2*factor*(a.conj()*b).real)
    assert abs(lines['f_interference_length']).max() > 1.e-8
    grouped = xas.group_lines(lines)
    close(grouped['f_electric_length'].sum(), lines['f_electric_length'].sum())


def test_basis_invariance_and_thermal_limit():
    """Mix degenerate states and rephase them, also rotate the orbital basis."""
    x = xas.model(V, {}, None, 1, D, quadrupole=Q)
    rng = np.random.default_rng(772)
    # Independent complex basis within each exact degeneracy.
    u = np.zeros((18, 18), dtype=complex)
    for i, j in [(0, 2), (2, 8), (8, 18)]:
        a = rng.normal(size=(2, j-i, j-i))
        u[i:j, i:j], _ = np.linalg.qr(a[0]+1j*a[1])
    i, j = x['initial'], x['final']
    d, q = (u.conj().T @ x[k] @ u for k in ('dipoles', 'quadrupoles'))
    y = dict(x, dipole=d[:, i, j].T, quadrupole_length=q[:, :, i, j].transpose(2, 0, 1))
    kwargs = dict(direction=np.ones(3)/np.sqrt(3), polarization=np.array([1., -1., 0.])/np.sqrt(2))
    a, b = (xas.group_lines(xas.polarized(t, **kwargs)) for t in (x, y))
    close(a['f_length'], b['f_length'])
    close(a['f_quadrupole_length'], b['f_quadrupole_length'], 1.e-18)
    # Finite and zero temperatures in a window containing s and p.
    for temp in (0., 1.e6):
        t = xas.model(V, {}, {}, 1, D, quadrupole=Q, initial=8, temperature=temp)
        p = t['populations']
        close(p.sum(), 1.)
        if temp == 0:
            close(p, [.5, .5]+[0.]*6)
        else:
            assert 0 < p[-1] < p[0]
            # Sum over the five d orbitals for one starting p orbital.
            close(t['f_length'].sum(), p[2:].sum()*(2/3)*.8*1.2**2*(2/3))
    # Rotate an arbitrary physical input within each shell. The AO frame
    # of the external tensor operators stays fixed.
    h, g, z = random_input()
    o = np.eye(9)
    for lo, hi in ((1, 4), (4, 9)):
        o[lo:hi, lo:hi], _ = np.linalg.qr(rng.normal(size=(hi-lo, hi-lo)))
    o[0, 0] *= -1
    gg = np.einsum('ijkl,ia,jb,kc,ld->abcd', g, o, o, o, o, optimize=True)
    a = xas.absorption(h, g, 16, D, z=z, quadrupole=Q, core_holes=1)
    b = xas.absorption(o.T @ h @ o, gg, 16, o.T @ D @ o, z=o.T @ z @ o,
                       quadrupole=o.T @ Q @ o, core_holes=1)
    close(a['energy'], b['energy'])
    close(a['occupations'], b['occupations'], 1.e-9)
    close(xas.polarized(a, **kwargs)['f_electric_length'],
          xas.polarized(b, **kwargs)['f_electric_length'])


def test_direction_average_and_coordinate_rotation():
    """Integrate the transverse projectors exactly for arbitrary electric moments."""
    h, g, z = random_input()
    x = xas.absorption(h, g, 17, D, z=z, quadrupole=Q)
    # Unit-sphere quadrature through degree four.
    nodes, weight = np.polynomial.legendre.leggauss(3)
    averaged = 0.
    for c, w in zip(nodes, weight):
        for t in np.arange(5)*2*np.pi/5:
            n = np.array([np.sin(t)*np.sqrt(1-c*c), np.cos(t)*np.sqrt(1-c*c), c])
            y = xas.polarized(x, n)
            averaged += w/10*y['f_electric_length']
    close(averaged, x['f_electric_length'], 1.e-14)
    # Rotate both Cartesian operators, propagation and polarization.
    r, _ = np.linalg.qr(np.random.default_rng(134).normal(size=(3, 3)))
    n, p = np.eye(3)[:2]
    d = np.einsum('ij,jab->iab', r, D)
    q = np.einsum('ij,kl,jlab->ikab', r, r, Q)
    y = xas.absorption(h, g, 17, d, z=z, quadrupole=q)
    a = xas.polarized(x, n, p)
    b = xas.polarized(y, r @ n, r @ p)
    close(a['f_electric_length'], b['f_electric_length'])


def test_input_and_resource_guards():
    def run(**kw):
        return xas.model(V, {}, None, 1, D, **kw)

    for key in (dict(initial=1), dict(initial=0), dict(initial=True), dict(initial=18),
                dict(temperature=1.), dict(temperature=-1.), dict(temperature=np.nan),
                dict(max_memory=-1), dict(origin=None), dict(origin=(1, 2)),
                dict(origin=(1, 2, np.nan)), dict(quadrupole=Q.reshape(9, 9, 9)),
                dict(quadrupole=D), dict(limits=[{'1s': (1, 1)}, {'1s': (0, 0)}])):
        with pytest.raises(ValueError):
            run(**key)
    with pytest.raises(ValueError, match='Cartesian'):
        q = Q.copy()
        q[2, 1, 0, 0] += .1
        run(quadrupole=q)
    with pytest.raises(ValueError, match='symmetric'):
        d = D.copy()
        d[2, 1, 0] += .1
        xas.model(V, {}, None, 1, d)
    with pytest.raises(ValueError, match='radial'):
        xas.radial_moments({'sp': 1})
    with pytest.raises(MemoryError, match='dimension'):
        xas.model(V, {}, None, 9, D, max_memory=20.)
    with pytest.raises(ValueError, match='dense_limit'):
        run(dense_limit=2)
    with pytest.raises(ValueError, match='degenerate'):
        xas.model(np.zeros((9, 9)), {}, None, 1, D)
    with pytest.raises(ValueError):
        xas.polarized(run(), [1., 1., 0.])
    with pytest.raises(ValueError):
        xas.polarized(run(), [0., 1., 0.], [0., 1., 0.])


@pytest.mark.parametrize('inner', [False, True])
@pytest.mark.parametrize('so', [False, True])
def test_ni_native_and_ras(inner, so):
    """Same MOs against independent ORCA tables and H15 transition densities."""
    import json
    from benchmarks.ailft_intensities import DATA, atom, compare, solve

    mf, mo, cols = atom(inner)
    field, data, delta = solve(mf, mo, cols, 'cpu', spin_orbit=so)
    assert delta[0] < 1.e-8 and delta[1] < 1.e-10 and delta[2] < 1.e-13
    native = json.loads(DATA.read_text())['inner' if inner else 'outer']
    rows = native['soc' if so else 'scalar']
    for key, t in data.items():
        assert t['ground_degeneracy'] == (9 if so else 21)
        close(t['occupations'].sum(axis=1), 16.)
        if so:
            b, = field.soc.blocks
            close(t['energies'], b.energies if key == 'reference' else b.fitted_energies)
        else:
            f = field.casci
            energy = f.energies if key == 'reference' else f.fitted_energies
            close(t['energies'], np.sort(np.r_[energy[0], np.repeat(energy[1], 3)]))
        err, d, q, spread = compare(t, rows, so)
        assert err < 2.e-6 and d < 2.e-8 and q < 2.e-11 and spread < 1.e-9
    if inner and so:
        t = data['reference']
        shift = np.array([.2, .7, -.45])
        shifted = xas.molecular(mf.mol, field, origin=shift, initial=45, temperature=300.)['reference']
        # Translation on the entire operator, including the +2 permanent moment.
        eye = np.eye(len(t['energies']))
        dx = np.einsum('a,bij->abij', shift, t['dipoles'])
        close(shifted['dipoles'], t['dipoles']-2*shift[:, None, None]*eye)
        close(shifted['quadrupoles'], t['quadrupoles']-dx-dx.swapaxes(0, 1)
              + 2*np.outer(shift, shift)[:, :, None, None]*eye)
        k = t['final'] >= 105
        close(shifted['f_quadrupole_length'][k], t['f_quadrupole_length'][k], 1.e-16)
        assert shifted['f_quadrupole_length'][~k].sum() > 1.e-6
        no_q = xas.molecular(mf.mol, field, quadrupole=False)['reference']
        assert 'quadrupoles' not in no_q and len(no_q['populations']) == 9
        with pytest.raises(ValueError, match='CSF'):
            b.states = b.states[::-1]
            xas.molecular(mf.mol, field)


def test_nonspherical_fit():
    """The fitted electric operator stays the same while the eigenstates change."""
    from test_ailft_orbital import molecule
    from electrolites import ailft_three as three

    mf, mo, cols = molecule()
    field = three.three_shell(mf, mo, cols, 16, core_holes=1, soc='1e')
    t = xas.molecular(mf.mol, field, origin=[0., 0., 0.], initial=45, temperature=300.)
    ref, fit = t['reference'], t['fitted']
    assert abs(ref['energy']-fit['energy']).max() > 1.e-5
    assert abs(ref['f_length']-fit['f_length']).max() > 1.e-6
    for key in ('dipoles', 'quadrupoles'):
        def undo(result):
            u = result['vectors']
            return u @ result[key] @ u.conj().T
        close(undo(ref), undo(fit))
    # The representative is valid within the fitted block only.
    c = field.active
    r = c.T @ mf.mol.intor('int1e_r') @ c
    h, g = field.casci.representative_integrals()
    z = soc.model_integrals(field.soc.representative)
    t2 = xas.absorption(h, g, 16, r, z=z, core_holes=1, initial=45, temperature=300.)
    close(fit['energy'], t2['energy'])
    close(fit['f_length'], t2['f_length'], 1.e-9)
