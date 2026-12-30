"""Directional and elementwise checks for degenerate RHF and UHF ADC(2)."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks.adc_degenerate import Model, ORIGIN, first_group, molecule, probe
from benchmarks import radc_grad as rb, uadc_grad as ub
from electrolites import adc_degenerate as deg, radc_grad, uadc_grad


def solve(model):
    mf = model.reference(molecule(model.name))[0]
    a = model.solve(mf)
    indices = first_group(a._adc_es.E)
    return a, indices


def _rotated(q, x):
    return np.einsum('ia,ij...,jb->ab...', q, x, q)


@pytest.mark.parametrize('name', ['NH3', 'CH3'])
@pytest.mark.parametrize('sector', ['ip', 'ea', 'ee', 'cvs-ip'])
@pytest.mark.parametrize('fit', [False, True])
def test_derivative_blocks(name, sector, fit):
    model = Model(name, sector, fit, frozen=(1,) if sector == 'cvs-ip' else (0, 1))
    a, ids = solve(model)
    u = a._adc_es.U.copy()
    r = deg.kernel(a, ids, origin=ORIGIN)
    assert r.indices == ids and len(ids) >= 2
    assert r.spread < 1.e-9 and r.gap > 1.e-4
    assert r.sector == sector.upper()
    assert_allclose(r.left @ r.right.T, np.eye(len(ids)), atol=2.e-10, rtol=0.)
    for x in (r.dm1_matrix, r.gradient_matrix, r.dipole_matrix):
        assert_allclose(x, x.swapaxes(0, 1), atol=1.e-12)
    assert_allclose(r.gradient_matrix.sum(2), 0., atol=1.e-8)
    mol = a.mol
    assert_allclose(np.cross(mol.atom_coords(), r.gradient_matrix).sum(2), 0., atol=2.e-8)
    s = mol.intor_symmetric('int1e_ovlp')
    trace = np.tensordot(r.difference_dm1_matrix, s, axes=2)
    if model.uhf:
        trace = trace.sum(2)
    sign = {'ip': -1, 'ea': 1, 'ee': 0}[model.kind]
    assert_allclose(trace, sign*np.eye(len(ids)), atol=1.e-9)
    grad = uadc_grad if model.uhf else radc_grad
    centroid = grad.kernel(a, ids[0], group_degenerate=True, origin=ORIGIN)
    assert_allclose(r.reference_energy, centroid.reference_energy)
    assert_allclose(r.relative_mean_gradient, r.mean_gradient-r.reference_gradient)
    assert_allclose(r.mean_dipole, centroid.dipole, atol=4.e-9, rtol=0.)
    assert_allclose(r.mean_dm1-r.reference_dm1, centroid.difference_dm1, atol=4.e-9, rtol=0.)
    assert_allclose(-r.field_derivative_matrix, r.dipole_matrix)
    for key in ('dm1', 'dipole', 'gradient', 'relative_dipole', 'relative_gradient'):
        assert_allclose(getattr(r.centroid, key), getattr(centroid, key), atol=4.e-9, rtol=0.)
    d, f, v = probe(mol)
    target = model.derivative(a._scf, r, d, f, v, step=3.e-4)
    for j in (0, 1):
        kw = dict(field=f, potential=v, relative=bool(j))
        m = r.directional_matrix(d, **kw)
        assert_allclose(m, target[j], atol=3.e-8, rtol=0.)
        slopes = r.slopes(d, **kw)
        assert_allclose(slopes, target[j+2].diagonal(), atol=3.e-8, rtol=0.)
        neg = r.slopes(-d, field=-f, potential=-v, relative=bool(j))
        assert_allclose(slopes, -neg[::-1], atol=1.e-11, rtol=0.)
        groups = r.branches(d, group_degenerate=True, **kw)
        assert sum(g.multiplicity for g in groups) == len(ids)
        assert_allclose(sum(g.projector for g in groups), np.eye(len(ids)), atol=2.e-10)
        for g in groups:
            p = g.projector
            assert_allclose(p @ p, p, atol=2.e-10)
            assert_allclose(m @ p, g.slope*p, atol=2.e-8)
            contraction = np.vdot(g.gradient, d)-g.dipole @ f+np.vdot(g.dm1, v)
            assert_allclose(contraction, g.slope, atol=1.e-10, rtol=0.)
    assert np.array_equal(a._adc_es.U, u)


@pytest.mark.parametrize('name,sector', [('NH3', 'ip'), ('CH3', 'ee'), ('CH4', 'ip')])
def test_basis_covariance(name, sector):
    model = Model(name, sector)
    a, ids = solve(model)
    d, f, v = probe(a.mol)
    k = len(ids)
    assert k == (3 if name == 'CH4' else 2)
    q = np.linalg.qr(np.random.default_rng(402).normal(size=(k, k)))[0]
    r, t = deg.kernel(a, ids), deg.kernel(a, ids, basis=q)
    assert_allclose(t.right, q.T @ r.right, atol=1.e-10)
    assert_allclose(t.left, q.T @ r.left, atol=1.e-10)
    for key in ('gradient_matrix', 'dm1_matrix', 'relative_dipole_matrix'):
        assert_allclose(getattr(t, key), _rotated(q, getattr(r, key)), atol=4.e-9, rtol=0.)
    assert_allclose(r.slopes(d), t.slopes(d), atol=4.e-9, rtol=0.)
    assert_allclose(r.branch_gradients(d), t.branch_gradients(d), atol=4.e-9, rtol=0.)
    assert_allclose(np.einsum('kia,ia->k', r.branch_gradients(d), d), r.slopes(d), atol=1.e-10)
    # Recombine the original, possibly nonorthogonal PySCF columns.
    a._adc_es.U[:, list(ids)] = a._adc_es.U[:, list(ids)] @ q @ np.diag(np.arange(k)+1)
    other = deg.kernel(a, ids)
    assert_allclose(r.mean_gradient, other.mean_gradient, atol=4.e-9, rtol=0.)
    assert_allclose(r.slopes(d, field=f, potential=v), other.slopes(d, field=f, potential=v),
                    atol=4.e-9, rtol=0.)
    if k == 2:
        slopes, axes = r.branching_plane()
        w, v = other.squared_gap_modes()
        assert_allclose(slopes**2, w, atol=1.e-9, rtol=0.)
        u, v = axes.reshape(2, -1), v.reshape(2, -1)
        assert_allclose(u @ u.T, np.eye(2), atol=1.e-12)
        assert_allclose(u.T @ u, v.T @ v, atol=1.e-8)
        assert_allclose(w @ (v @ d.ravel())**2, np.ptp(r.slopes(d))**2, atol=2.e-9)
    else:
        with pytest.raises(ValueError, match='two roots'):
            r.squared_gap_modes()


@pytest.mark.parametrize('kind,sign', [('ip', -1), ('ea', 1)])
def test_spin_pair(kind, sign):
    """A common potential preserves a pair, but opposite spin shifts split it."""
    mf = rb.reference(rb.water())[0].to_uhf()
    a = ub.solver(mf, kind, fit=True)
    overlap = mf.get_ovlp()
    v = np.stack([overlap, -overlap])
    # A Davidson solver may return any initial mixture of the two spins.
    base = deg.kernel(a, (0, 1), gradient=False)
    _, spin = np.linalg.eigh(base.directional_matrix(potential=v))
    p = np.array([[1., 1.], [1., -1.]])/np.sqrt(2.)
    r = deg.kernel(a, (0, 1), basis=spin @ p)
    d = probe(mf.mol)[0]
    assert_allclose(r.slopes(potential=overlap, relative=True), sign, atol=1.e-10)
    b = r.branches(d, group_degenerate=True)
    assert len(b) == 1 and b[0].multiplicity == 2
    assert_allclose(b[0].dm1, r.mean_dm1, atol=1.e-10)
    with pytest.raises(ValueError, match='split'):
        r.branch_gradients(d)
    assert len(r.squared_gap_modes()[0]) == 0
    with pytest.raises(ValueError, match='independent'):
        r.branching_plane()
    assert_allclose(r.slopes(potential=v), [-1., 1.], atol=2.e-10)
    assert_allclose(abs(r.directional_matrix(potential=v)[0, 1]), 1., atol=1.e-10)
    for line in r.branches(potential=v, relative=True):
        counts = np.einsum('spq,pq->s', line.dm1, overlap)
        assert_allclose(counts.sum(), sign, atol=1.e-10)
        assert_allclose(counts[0]-counts[1], line.slope, atol=1.e-10)


def test_selection_and_directions():
    a, ids = solve(Model('NH3', 'ip'))
    r = deg.kernel(a, ids, gradient=False)
    assert r.gradient_matrix is r.relative_gradient_matrix is None
    shifted = deg.kernel(a, ids, gradient=False, origin=ORIGIN)
    assert_allclose(shifted.dipole_matrix-r.dipole_matrix,
                    -np.eye(2)[:, :, None]*ORIGIN, atol=2.e-10)
    with pytest.raises(ValueError, match='gradient=True'):
        r.slopes(np.zeros((4, 3)))
    with pytest.raises(ValueError, match='gradient=True'):
        r.branch_gradients(field=ORIGIN)
    for bad in ((1,), 1, (1, 1), (True, 2), (2, 1), (0, 1, 2), (2, 3), (-1, 2)):
        with pytest.raises(ValueError):
            deg.kernel(a, bad)
    for bad in (np.zeros((2, 2)), np.eye(3), np.eye(2)*1j, np.eye(2)*np.nan):
        with pytest.raises(ValueError):
            deg.kernel(a, ids, basis=bad)
    for kw in ({}, dict(field=[0., 2.]), dict(field=[1j, 0., 0.]),
               dict(field=[np.nan, 0., 0.]), dict(potential=np.eye(3)),
               dict(potential=np.triu(a._scf.get_ovlp())), dict(field=ORIGIN, relative=1)):
        with pytest.raises(ValueError):
            r.slopes(**kw)
    assert r.branches(field=ORIGIN)[0].gradient is None
    assert r.centroid.analyze()['indices'] == ids


@pytest.mark.parametrize('name,sector', [('NH3', 'ip'), ('CH3', 'ea')])
def test_limiting_branch_properties(name, sector):
    """Differentiate the sorted determinant slopes as functions of the tangent.

    An independent transverse direction changes nuclear positions, field
    and AO potentials. Never call the derivative routine at a displaced point.
    """
    model = Model(name, sector, frozen=(0, 1))
    a, ids = solve(model)
    mol = a.mol
    d, field, op = probe(mol)
    r = deg.kernel(a, ids, origin=ORIGIN)
    transverse = np.roll(d, 1, axis=1)

    def slopes(angle):
        def energy(h):
            disp = h*(d+angle*transverse)
            geom = mol.set_geom_(mol.atom_coords()+disp, unit='Bohr', inplace=False)
            mf, shift = model.reference(geom, field=h*angle*field, potential=h*angle*op)
            ref, w = model.independent(mf, nroots=ids[-1]+1)
            selected = w[list(ids if h > 0 else ids[::-1])]
            assert abs(selected[0]-selected[1]) > 1.e-6
            return np.stack([ref+shift+selected, selected])
        return rb.central(energy, 3.e-4)

    numbers = rb.central(slopes, 4.e-3)
    for j in (0, 1):
        branches = r.branches(d, relative=bool(j))
        predicted = [np.vdot(b.gradient, transverse)-b.dipole @ field+np.vdot(b.dm1, op)
                     for b in branches]
        assert_allclose(predicted, numbers[j], atol=2.e-7, rtol=0.)


def test_partial_ties():
    model = Model('NH3', 'cvs-ip', frozen=(1,))
    a, ids = solve(model)
    assert len(ids) == 4
    r = deg.kernel(a, ids)
    d = probe(a.mol)[0]
    with pytest.raises(ValueError, match='split'):
        r.branches(d)
    b = r.branches(d, group_degenerate=True)
    assert [row.multiplicity for row in b] == [2, 2]
    assert_allclose(.5*(b[0].dm1+b[1].dm1), r.mean_dm1, atol=1.e-10)
    assert_allclose(np.vdot(d, b[1].gradient-b[0].gradient), np.ptp(r.slopes(d)),
                    atol=1.e-10, rtol=0.)


@pytest.mark.parametrize('name,sector', [('NH3', 'ee'), ('CH3', 'ip')])
def test_frames(name, sector):
    """Rotate degenerate canonical MOs, then physically move the molecule."""
    model = Model(name, sector, fit=name == 'CH3', frozen=(0, 1))
    a, ids = solve(model)
    d, f, op = probe(a.mol)
    r = deg.kernel(a, ids, origin=ORIGIN)
    mf = a._scf.copy()
    mf.mo_coeff = a._scf.mo_coeff.copy()
    rng = np.random.default_rng(293)
    for c, e in zip(mf.mo_coeff.reshape(-1, a.mol.nao, a.mol.nao),
                    mf.mo_energy.reshape(-1, a.mol.nao)):
        for pair in ([2, 3], [6, 7]):
            assert np.ptp(e[pair]) < 1.e-10
            c[:, pair] = c[:, pair] @ np.linalg.qr(rng.normal(size=(2, 2)))[0]
    q = deg.kernel(model.solve(mf), ids, origin=ORIGIN)
    args = dict(field=f, potential=op)
    assert_allclose(q.slopes(d, **args), r.slopes(d, **args), atol=1.e-8, rtol=0.)
    for b, t in zip(r.branches(d, **args), q.branches(d, **args)):
        assert_allclose(t.dm1, b.dm1, atol=1.e-8, rtol=0.)
        assert_allclose(t.gradient, b.gradient, atol=1.e-8, rtol=0.)

    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    shift = np.array([.2, .1, -.3])
    xyz = a.mol.atom_coords() @ rotation+shift
    moved = a.mol.set_geom_(xyz, unit='Bohr', inplace=False)
    origin = ORIGIN @ rotation+shift
    t = deg.kernel(model.solve(model.reference(moved)[0]), ids, origin=origin)
    ref = r.branches(d, field=f)
    new = t.branches(d @ rotation, field=f @ rotation)
    for u, v in zip(ref, new):
        assert_allclose(v.slope, u.slope, atol=2.e-8, rtol=0.)
        assert_allclose(v.gradient, u.gradient @ rotation, atol=2.e-8, rtol=0.)
        assert_allclose(v.dipole, u.dipole @ rotation, atol=2.e-8, rtol=0.)
    # The two gap slopes at a C3-symmetric E pair coincide.
    w = t.branching_plane()[0]
    assert_allclose(w[0], w[1], atol=2.e-8, rtol=0.)


@pytest.mark.parametrize('name', ['NH3', 'CH3'])
def test_hidden_residual(name):
    """Small individual residuals can mask an inaccurate subspace."""
    a, (i, j) = solve(Model(name, 'ip', frozen=(0, 1)))
    es = a._adc_es
    assert i > 0
    # These vectors are still linearly independent above the rank cutoff.
    # Subtraction and normalization reveal 1e-5 of the unrelated lower state.
    es.U[:, j] = es.U[:, i]+1.e-3*es.U[:, j]+1.e-8*es.U[:, 0]
    with pytest.raises(RuntimeError, match='block residual'):
        deg.kernel(a, (i, j), gradient=False)


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_spin_and_orbital_quartet(sector):
    """At the RHF limit a UHF E doublet has four spatial/spin components."""
    model = Model('NH3', sector, frozen=(0, 1))
    a, ids = solve(model)
    r = deg.kernel(a, ids)
    b = ub.solver(a._scf.to_uhf(), sector, frozen=(model.frozen,)*2, nroots=8)
    q = np.linalg.qr(np.random.default_rng(453).normal(size=(4, 4)))[0]
    u = deg.kernel(b, (2, 3, 4, 5), basis=q)
    d = probe(a.mol)[0]
    assert_allclose(r.energy, u.energy, atol=1.e-10, rtol=0.)
    assert_allclose(np.repeat(r.slopes(d), 2), u.slopes(d), atol=2.e-8, rtol=0.)
    branches = u.branches(d, group_degenerate=True)
    assert [t.multiplicity for t in branches] == [2, 2]
    for x, y in zip(r.branches(d), branches):
        assert_allclose(y.gradient, x.gradient, atol=2.e-8, rtol=0.)
        assert_allclose(y.dm1.sum(0), x.dm1, atol=2.e-8, rtol=0.)
        assert_allclose(y.dm1[0], y.dm1[1], atol=2.e-8, rtol=0.)
    s = a._scf.get_ovlp()
    magnetic = .01*np.stack([s, -s])
    expected = np.sort((r.slopes(d)[:, None]+[-.01, .01]).ravel())
    assert_allclose(u.slopes(d, potential=magnetic), expected, atol=2.e-8, rtol=0.)
    assert len(u.branches(d, potential=magnetic)) == 4
    with pytest.raises(ValueError, match='every member'):
        deg.kernel(b, (2, 3), gradient=False)


def test_uncertain_window():
    """A broad user tolerance cannot turn a resolved pair into a degeneracy."""
    a, ids = solve(Model('NH3', 'ip', frozen=(0, 1)))
    original = a._adc_es.E.copy()
    a._adc_es.E[ids[1]] += 3.e-7
    with pytest.raises(ValueError, match='full energy spread'):
        deg.kernel(a, ids, degeneracy_tol=1.e-6, root_tol=1.e-5)
    # Mimic a Ritz cluster whose nearest buffer is too close to distinguish.
    a._adc_es.E[1:4] = original[1]+np.array([-2.e-9, 2.e-9, 2.e-8])
    with pytest.raises(ValueError, match='not resolved'):
        deg.kernel(a, ids)
    a._adc_es.E = original
    r = deg.kernel(a, ids)
    with pytest.raises(ValueError, match='tolerances'):
        r.squared_gap_modes(atol=-1.)
    (tied,) = r.branches(field=np.zeros(3), group_degenerate=True)
    assert tied.slope == 0. and tied.multiplicity == 2
    assert_allclose(tied.gradient, r.mean_gradient)


def test_orca_records():
    """Replay printed property data without requiring ORCA, adcc or a GPU."""
    import json
    from benchmarks.adc_degenerate_orca import ARCHIVE, POINTS, STEP, _difference

    data = json.loads(ARCHIVE.read_text())
    assert data['version'] == '7.0.0'
    records = [data['cases'][f'point{k:+d}'] for k in POINTS]
    assert len(records) == len(data['cases']) == 7
    assert all(not x['exit'] and x['normal'] and x['converged'] for x in records)
    # Recover the property-file conversion independently from the total
    # and first excited energies. A displayed six-decimal root is too coarse.
    ratios = np.array([x['ev'][0]/(x['final']-x['total']) for x in records])
    assert np.ptp(ratios) < 1.e-8
    spectra = np.stack([np.r_[x['total'], np.sort(x['ev'])/ratios.mean()] for x in records])
    assert_allclose(spectra[0, 2:4], .361391594, atol=1.e-9, rtol=0.)
    for i in (1, 2):
        slopes = _difference(spectra[2*i-1:2*i+3], i*STEP)
        assert_allclose(slopes, [[-.11029656, -.03460413], [-.10597484, -.03028241]],
                        atol=3.e-8, rtol=0.)
    with pytest.raises(ValueError, match='no complete'):
        first_group(spectra[0, 1:4])
