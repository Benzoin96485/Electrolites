"""Spin-block derivatives, independent determinants and UHF response limits."""
from copy import copy

import numpy as np
import pytest
from scipy.linalg import block_diag
from pyscf import scf

from benchmarks import ucis_d_grad as bench
from benchmarks.td_window_fci import determinants
from benchmarks.ucis_d import dense
from electrolites import cis_d, cis_d_grad, ucis_d_grad as grad
from electrolites._ucisd_pair_response import differentiate

AUX = bench.AUXBASIS
SCS = bench.SCALING['scs']


def _terms(factors, gaps, b, omega):
    """Explicit spin-resolved MP2 and the separate energy-only CIS(D) code."""
    mp2 = np.zeros(2)
    for s, g in enumerate(gaps):
        x = factors[s][:, :len(g), len(g):]
        for q in range(s, 2):
            h = gaps[q]
            y = factors[q][:, :len(h), len(h):]
            a = np.einsum('pia,pjb->ijab', x, y)
            den = g[:, None, :, None]+h[None, :, None, :]
            if s == q:
                mp2[0] -= .25*np.sum((a-a.swapaxes(2, 3))**2/den)
            else:
                mp2[1] -= np.sum(a*a/den)
    terms, closest = cis_d._spin_terms(factors, gaps, [omega], [a[None] for a in b], np, 1, 1.e-8)
    return mp2, np.r_[terms[0, :3].sum(axis=0), terms[0, 3]], closest[0]


@pytest.mark.parametrize('scale', [*np.eye(4), SCS])
@pytest.mark.parametrize('degenerate', [False, True])
def test_pair_derivatives(scale, degenerate):
    """Rediagonalize separately perturbed OO and VV blocks in each spin."""
    rng = np.random.default_rng(81)
    factors, gaps, b = [], [], []
    changes, fock = [], []
    omega, shift = .31, -.43

    def symmetric(shape):
        v = rng.normal(scale=.15, size=shape)
        return v+v.swapaxes(-1, -2)

    for o, v in ((3, 4), (2, 3)):
        eo, ev = np.linspace(-1., -.6, o), np.linspace(.15, .44, v)
        if degenerate:
            eo[0], ev[0] = eo[1], ev[1]
        fock.append((np.diag(eo), np.diag(ev)))
        gaps.append(ev[None, :]-eo[:, None])
        b.append(rng.normal(scale=.2, size=(o, v)))
        factors.append(symmetric((7, o+v, o+v)))
        changes.append((symmetric(factors[-1].shape), symmetric((o, o)), symmetric((v, v)),
                        rng.normal(size=(o, v))))
    mp, delta, close = _terms(factors, gaps, b, omega)
    p = differentiate(factors, gaps, omega, b, scale, scale[:2], 2, 1.e-8)
    np.testing.assert_allclose(p.mp2, mp, atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(p.components, delta, atol=1.e-13, rtol=0.)
    assert abs(p.closest-close) < 1.e-14
    derivative = p.shift*shift
    for s, displacements in enumerate(changes):
        bars = (p.factors[s], p.occupied[s], p.virtual[s], p.singles[s])
        derivative += sum(np.sum(a*d) for a, d in zip(bars, displacements))

    def energy(step):
        rotated, eig, vectors = [], [], []
        for s, (df, do, dv, db) in enumerate(changes):
            eo, u = np.linalg.eigh(fock[s][0]+step*do)
            ev, v = np.linalg.eigh(fock[s][1]+step*dv)
            a = block_diag(u, v)
            rotated.append(a.T @ (factors[s]+step*df) @ a)
            vectors.append(u.T @ (b[s]+step*db) @ v)
            eig.append(ev[None, :]-eo[:, None])
        emp, de, _ = _terms(rotated, eig, vectors, omega+step*shift)
        return emp @ scale[:2]+de @ scale

    a, b1 = [(energy(h)-energy(-h))/(2*h) for h in (2.e-4, 1.e-4)]
    assert abs(derivative-(4*b1-a)/3) < 2.e-9


@pytest.mark.parametrize('name, window, state', [
    ('nh2', 'full', 1), ('ch2', 'frozen', 2), ('nh2', 'both', 1),
    ('ch2', 'mask', 2), ('nh2', 'alpha', 2), ('ch2', 'beta', 3),
])
def test_determinants_and_traces(name, window, state):
    td = bench.solve(bench.molecule(name, 'sto-3g'), window)
    r = grad.analyze(td, state, auxbasis=AUX, scaling=SCS, block_size=1, decompose=True)
    expected = determinants(td, state-1, AUX)
    original = cis_d.analyze(td, auxbasis=AUX, scaling=SCS)
    np.testing.assert_allclose(r['components'], expected, atol=2.e-12, rtol=0.)
    np.testing.assert_allclose(r['mp2_components'], bench._mp2(td, AUX), atol=2.e-12, rtol=0.)
    assert abs(r['excitation']-original['excitation'][state-1]) < 2.e-12
    assert abs(r['s2']-original['s2'][state-1]) < 1.e-12
    assert r['reference'] == 'UHF' and r['singlet'] is None
    assert r['pair_count'] == td.pair_count
    assert r['rotation_residual'] < 1.e-10 and r['orbital_residual'] < 1.e-9
    for key in ('density', 'ground_density', 'difference'):
        d = r[key]
        np.testing.assert_allclose(d.swapaxes(1, 2), d, atol=1.e-12)
        nelec = 0 if key == 'difference' else td.mol.nelec
        np.testing.assert_allclose(np.einsum('sij,ji->s', d, td._scf.get_ovlp()), nelec, atol=2.e-11)
    assert np.max(abs(r['gradient'].sum(axis=0))) < 1.e-10
    for key in ('energy', 'gradient', 'density', 'dipole'):
        parts = sum(v[key] for v in r['parts'].values())
        np.testing.assert_allclose(parts, r[key], atol=2.e-12, rtol=0.)
    with pytest.raises(ValueError, match='recompute'):
        cis_d.rescale(r, [1.]*4)


@pytest.mark.parametrize('singlet', [True, False])
@pytest.mark.parametrize('window', ['full', 'mask'])
def test_closed_shell_limit(singlet, window):
    mol = bench.molecule('water', 'sto-3g')
    mf = scf.RHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    bench._polish(mf)
    uhf = scf.addons.convert_to_uhf(mf)
    mask = None
    if window == 'mask':
        mask = np.indices((5, 2)).sum(axis=0) % 3 != 0
    r = cis_d.solve_window(mf.TDA().set(singlet=singlet, nstates=2), pair_mask=mask)
    u = cis_d.solve_window(uhf.TDA().set(nstates=6), pair_mask=(mask, mask))
    root = int(abs(u.e-r.e[0]).argmin())
    assert abs(u.e[root]-r.e[0]) < 1.e-10
    opts = dict(auxbasis=AUX, scaling=SCS, decompose=True)
    restricted = cis_d_grad.analyze(r, 1, **opts)
    unrestricted = grad.analyze(u, root+1, **opts)
    assert abs(unrestricted['s2']-(0 if singlet else 2)) < 1.e-10
    for key in ('energy', 'components', 'mp2_components', 'gradient', 'dipole',
                'excitation_gradient', 'ground_gradient', 'ground_dipole', 'ri_gradient'):
        np.testing.assert_allclose(unrestricted[key], restricted[key], atol=2.e-9, rtol=0.)
    for key in ('density', 'ground_density', 'difference'):
        np.testing.assert_allclose(unrestricted[key][0], .5*restricted[key], atol=2.e-9, rtol=0.)
        np.testing.assert_allclose(unrestricted[key][1], .5*restricted[key], atol=2.e-9, rtol=0.)


def test_spin_mirror_and_phase():
    td = bench.solve(bench.molecule('ch2', 'sto-3g'), 'mask')
    mf = td._scf
    mol = mf.mol.copy()
    mol.spin *= -1
    mirror = scf.UHF(mol)
    mirror.mo_coeff, mirror.mo_energy, mirror.mo_occ = (
        np.array(x[::-1]) for x in (mf.mo_coeff, mf.mo_energy, mf.mo_occ))
    mirror.e_tot, mirror.converged = mf.e_tot, True
    reverse = cis_d.solve_window(mirror.TDA().set(nstates=3), pair_mask=td.pair_mask[::-1])
    reverse.xy = [((-x, -y), z) for (x, y), z in reverse.xy]
    a = grad.analyze(td, 2, auxbasis=AUX, block_size=1)
    b = grad.analyze(reverse, 2, auxbasis=AUX, block_size=40)
    for key in ('energy', 'components', 'gradient', 'ri_gradient', 'dipole', 's2'):
        np.testing.assert_allclose(b[key], a[key], atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(b['density'][::-1], a['density'], atol=2.e-10, rtol=0.)


def test_individual_channels():
    td = bench.solve(bench.molecule('nh2', 'sto-3g'), 'both')
    zero, scaled, *channels = [grad.analyze(td, 1, auxbasis=AUX, scaling=c, decompose=True)
                               for c in [np.zeros(4), SCS, *np.eye(4)]]
    for k in ('energy', 'density', 'dipole', 'gradient'):
        for part in ('mp2', 'correction'):
            np.testing.assert_allclose(zero['parts'][part][k], 0., atol=1.e-10)
            values = [row['parts'][part][k] for row in channels]
            expected = np.einsum('i,i...->...', SCS, np.array(values))
            np.testing.assert_allclose(scaled['parts'][part][k], expected, atol=5.e-10, rtol=0.)
        for direct in channels[2:]:
            np.testing.assert_allclose(direct['parts']['mp2'][k], 0., atol=1.e-10)


@pytest.mark.parametrize('nc', [0, 1])
def test_native_frozen_and_parent(nc):
    from electrolites import excited_population
    td = bench.solve(bench.molecule('nh2', 'sto-3g'), 'frozen' if nc else 'full')
    native = dense(td._scf, 3, frozen=nc or None)
    args = dict(auxbasis=AUX, decompose=True)
    a = grad.analyze(td, 1, **args)
    b = grad.analyze(native, 1, **args)
    if nc:
        c = cis_d.solve_frozen(td._scf.TDA().set(nstates=3), nc, solver='dense')
        np.testing.assert_allclose(cis_d_grad.kernel(c, 1, auxbasis=AUX), a['gradient'], atol=1.e-10)
    for k in ('gradient', 'density', 'dipole', 'energy'):
        np.testing.assert_allclose(b[k], a[k], atol=1.e-10, rtol=0.)
    parent = excited_population.densities(native, 1, relaxed=True)
    d = b['parts']['uhf']['density'] + b['parts']['cis']['density']
    np.testing.assert_allclose(d, parent['relaxed'], atol=2.e-9, rtol=0.)
    if not nc:
        bare = a['parts']['uhf']['gradient']+a['parts']['cis']['gradient']
        check = bench.parent_probe(native, bare)
        assert check['dense']['residual'] < 1.e-12
        assert check['dense']['error'] < 2.e-10
        assert check['tight']['error'] < 2.e-9


@pytest.mark.parametrize('case', ['nh2-full-1-full', 'ch2-mask-2-scs', 'nh2-both-1-scs'])
def test_reoptimized_determinant_derivatives(case):
    row = bench.check(case, basis='sto-3g', determinant=True)
    assert abs(np.asarray(row['energy_errors'])).max() < 1.e-10
    for point in row['checks']:
        assert point['min_overlap'] > .999
        assert max(map(abs, point['errors'])) < 1.e-7


def test_static_only_and_origin(monkeypatch):
    td = bench.solve(bench.molecule('nh2', 'sto-3g'), 'alpha')
    a = grad.analyze(td, 2, auxbasis=AUX)

    def forbid(*args, **kwargs):
        pytest.fail('nuclear derivatives requested in an electric field calculation')

    monkeypatch.setattr(grad, '_nuclear', forbid)
    monkeypatch.setattr(grad._cisd_ri, 'gradient', forbid)
    b = grad.analyze(td, 2, auxbasis=AUX, origin=[-.3, .1, .7], gradient=False, decompose=True)
    assert 'gradient' not in b and 'ri_gradient' not in b
    for k in ('dipole', 'density', 'ground_dipole', 'excitation_dipole'):
        np.testing.assert_allclose(a[k], b[k], atol=2.e-11, rtol=0.)
    np.testing.assert_allclose(cis_d_grad.dipole(td, 2, auxbasis=AUX), a['dipole'], atol=1.e-10)


def test_errors():
    td = bench.solve(bench.molecule('nh2', 'sto-3g'), 'mask')
    for opts in (dict(state=0), dict(state=True), dict(state=4), dict(max_cycle=0),
                 dict(origin=[0., 0.]), dict(gradient=2), dict(block_size=False),
                 dict(denom_tol=100.), dict(tol=0.), dict(max_memory=np.inf)):
        with pytest.raises(ValueError):
            grad.analyze(td, auxbasis=AUX, **opts)
    with pytest.raises(MemoryError):
        grad.analyze(td, auxbasis=AUX, max_memory=.001)
    with pytest.raises(NotImplementedError, match='degenerate CIS root'):
        grad.analyze(td, auxbasis=AUX, min_gap=10.)
    with pytest.raises(NotImplementedError, match='different pair'):
        grad.analyze(td, auxbasis=AUX, gap_tol=100.)
    other = copy(td)
    other.e = td.e+.01
    with pytest.raises(RuntimeError, match='residual'):
        grad.analyze(other, auxbasis=AUX)
    other = copy(td)
    other.xy = list(td.xy)
    (x, y), z = td.xy[0]
    other.xy[0] = ((x*2., y*2.), z)
    with pytest.raises(ValueError, match='normalization'):
        grad.analyze(other, auxbasis=AUX)
    other.xy[0] = ((x.astype(complex), y), z)
    with pytest.raises(NotImplementedError, match='real'):
        grad.analyze(other, auxbasis=AUX)
    mf = td._scf
    with pytest.raises(NotImplementedError, match='TDA'):
        grad.analyze(mf.TDHF())
    with pytest.raises(NotImplementedError, match='conventional'):
        grad.analyze(mf.density_fit().TDA())
    mf.mo_energy[0, 0] += .02
    with pytest.raises(ValueError, match='canonical'):
        grad.analyze(td, auxbasis=AUX)


def test_charged_origin():
    mol = bench.molecule('water', 'sto-3g')
    mol.charge, mol.spin = 1, 1
    td = bench.solve(mol)
    origin = np.array([.42, -.11, .57])
    a = grad.analyze(td, auxbasis=AUX, gradient=False)
    b = cis_d_grad.analyze(td, auxbasis=AUX, gradient=False, origin=origin)
    for k in ('dipole', 'ground_dipole'):
        np.testing.assert_allclose(b[k]-a[k], -mol.charge*origin, atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(b['excitation_dipole'], a['excitation_dipole'], atol=1.e-11, rtol=0.)


def test_one_pair():
    mol = bench.molecule('nh2', 'sto-3g')
    mf = bench.solve(mol)._scf
    masks = [np.zeros((n, mol.nao-n), dtype=bool) for n in mol.nelec]
    masks[0][-1, 0] = True
    td = cis_d.solve_window(mf.TDA().set(nstates=1), pair_mask=masks)
    out = grad.analyze(td, auxbasis=AUX)
    assert out['pair_count'] == 1 and out['root_gap'] is None
    assert out['cis_response_norm'] == 0.
    np.testing.assert_allclose(out['components'], determinants(td, 0, AUX), atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(out['mp2_components'], bench._mp2(td, AUX), atol=1.e-12, rtol=0.)


def test_orca_channels_and_derivatives():
    """Check independent one-channel inputs, then analytic derivatives on NH2."""
    import json
    from benchmarks import ucis_d_grad_orca as control
    data = json.loads(control.ARCHIVE.read_text())
    for case in data['cases'].values():
        for energies in case['energies'].values():
            e = dict(zip(data['columns'], energies))
            mp2 = np.array([e['pss'], e['pos']])-e['UHF']
            assert abs(mp2.sum()+e['UHF']-e['mp2']) < 2.e-11
            assert abs(mp2 @ SCS[:2]+e['UHF']-e['smp2']) < 2.e-11
            for k in ('1', '2', '3'):
                cis = e['bare'+k]
                delta = np.array([e[tag+k] for tag in control.CHANNELS])-cis
                assert abs(cis+delta.sum()-e['full'+k]) < 2.e-11
                assert abs(cis+delta @ SCS-e['scs'+k]) < 2.e-11
    data['cases'] = {'nh2': data['cases']['nh2']}
    rows = list(control.compare(data, states=(2,)))
    assert len(rows) == len({r['case'] for r in rows}) == 7
    for row in rows:
        if 'loose' in row['case']:
            continue
        for key, tol in (('energy', 1.e-8), ('gradient', 5.e-8), ('dipole', 5.e-7)):
            assert abs(np.array(row['errors'][key])).max() < tol
