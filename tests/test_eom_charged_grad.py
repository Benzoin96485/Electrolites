"""CPU tests for the analytic charged EOM gradients and tracking."""

from copy import copy
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose
from pyscf import cc, gto, lib, scf
import pytest

from electrolites import _charged_host as host
from electrolites import _charged_roots as roots
from electrolites import _charged_space as space
from electrolites import eom_charged_grad as grad

H4 = 'H 0 0 0; H .02 .1 .74; H 0 1.6 0; H .12 1.7 .82'
WATER = 'O 0 0 0; H .01 .71 -.60; H .05 -.77 -.58'


def _cc(mol, u=False, *, frozen=0, fit=False, field=0.0):
    mf = (scf.UHF if u else scf.RHF)(mol)
    if fit:
        mf = mf.density_fit(auxbasis='cc-pvdz-jkfit')
    if field:
        h = mf.get_hcore() + field * mol.intor_symmetric('int1e_r', comp=3)[2]
        mf.get_hcore = lambda *args, **kwargs: h
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-10, 180
    mf.kernel()
    mc = (cc.UCCSD if u else cc.CCSD)(mf, frozen=frozen)
    if fit:
        mc = mc.density_fit(auxbasis='cc-pvdz-ri')
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 2e-10, 150
    mc.kernel()
    assert mf.converged and mc.converged
    return mc


@pytest.fixture(scope='module', autouse=True)
def _threads():
    with lib.with_omp_threads(1):
        yield


@pytest.fixture(scope='module', params=(False, True), ids=('RHF', 'UHF'))
def reference(request):
    u = request.param
    atom = (
        'H 0 0 0; H 0 .1 .70; H .2 .1 2; H 0 0 2.8; H .5 1.5 1'
        if u
        else H4 + '; H 1.8 .7 .15; H 1.82 .6 .9'
    )
    mol = gto.M(atom=atom, basis='sto-3g', spin=int(u), verbose=0)
    return u, _cc(mol, u)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
@pytest.mark.parametrize('noise', (0.0, 0.026))
def test_spectator_algebra(reference, sector, noise):
    """Test away from an eigenpair and even away from the CC solution."""
    u, original = reference
    mc = copy(original)
    rng = np.random.default_rng(434)
    ip = sector == 'IP'
    initial = mc.amplitudes_to_vector(mc.t1, mc.t2)

    def unpack(v):
        return space.flat(mc.vector_to_amplitudes(v), u)

    def dot(x, y):
        if u:
            return np.vdot(
                mc.amplitudes_to_vector(*space.parts(x)), mc.amplitudes_to_vector(*space.parts(y))
            )
        return 2 * np.vdot(x[0], y[0]) + np.vdot(x[1], 2 * y[1] - y[1].swapaxes(2, 3))

    t = unpack(initial + noise * rng.normal(size=len(initial)))
    mc.t1, mc.t2 = space.parts(t)
    m, eris = host.spectator(mc, sector, u)
    obj = mc.EOMIP() if ip else mc.EOMEA()
    r, dual = rng.normal(size=(2, obj.vector_size()))
    sigma = obj.matvec(r, imds=obj.make_imds())
    x = space.extend(t, sector, obj.vector_to_amplitudes(r))
    left = space.extend(t, sector, obj.vector_to_amplitudes(dual), dual=True)
    jr = space.extend(tuple(np.zeros_like(a) for a in t), sector, obj.vector_to_amplitudes(sigma))
    den = host.denominators(m, eris, u)
    y = space.flat(m.update_amps(*space.parts(x), eris), u)
    raw = tuple(d * (a - b) for a, b, d in zip(y, x, den))
    assert_allclose(dot(left, x), dual @ r, atol=1e-12, rtol=0)
    assert_allclose(dot(left, raw), dual @ sigma, atol=1e-12, rtol=0)

    p = unpack(rng.normal(size=len(initial)))
    src = space.source(
        t, x, left, lambda a, b: host.action(m, eris, u, a, b), np.einsum, jr1=jr[: 2 if u else 1]
    )

    def f(a):
        mc.t1, mc.t2 = space.parts(tuple(b + a * c for b, c in zip(t, p)))
        return dual @ obj.matvec(r, imds=obj.make_imds())

    # The connected action is polynomial through degree four. At unit
    # steps these weights give its exact linear coefficient.
    expected = (8 * (f(1) - f(-1)) - f(2) + f(-2)) / 12
    assert_allclose(dot(src, p), expected, atol=5e-11, rtol=0)


@pytest.mark.parametrize('sector,delta', [('IP', 1), ('EA', -1)])
def test_two_orbital_exact_limit(sector, delta):
    # In two spatial orbitals all one- and three-electron doublets are
    # determinants. Optimize the charged HF states independently.
    geom = dict(atom='He 0 0 0; H .25 .1 .92', basis='sto-3g', verbose=0)
    mc = _cc(gto.M(**geom, charge=1))
    target = scf.UHF(gto.M(**geom, charge=1 + delta, spin=1))
    target.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert target.converged
    mc.l1, mc.l2 = np.full_like(mc.t1, 7.0), np.full_like(mc.t2, -8.0)
    mc._lambda_kind = 'ccsd_t'
    q = grad.kernel(mc, sector, z_tol=1e-11)
    d = mc.mo_coeff @ q.dm1 @ mc.mo_coeff.T
    assert_allclose(q.energy, target.e_tot, atol=1e-9, rtol=0)
    assert_allclose(q.gradient, target.nuc_grad_method().kernel(), atol=1e-8, rtol=0)
    assert_allclose(d, target.make_rdm1().sum(0), atol=1e-8, rtol=0)
    assert_allclose(q.omega, target.e_tot - mc.e_tot, atol=1e-9, rtol=0)
    assert_allclose(q.difference_dm1.trace(), -delta, atol=1e-12)
    assert np.all(mc.l1 == 7.0) and np.all(mc.l2 == -8.0) and mc._lambda_kind == 'ccsd_t'


def _energy(mc, sector, spin, index):
    """Independent dense right action. Select spin by the singles amplitudes."""
    obj = mc.EOMIP() if sector == 'IP' else mc.EOMEA()
    imds = obj.make_imds()
    cols = [obj.matvec(v, imds=imds) for v in np.eye(obj.vector_size())]
    w, r = np.linalg.eig(np.column_stack(cols))
    vals = []
    for j in np.argsort(w.real):
        if abs(w[j].imag) > 1e-10:
            continue
        if spin:
            a, b = obj.vector_to_amplitudes(r[:, j])[0]
            s = 'alpha' if np.linalg.norm(a) > np.linalg.norm(b) else 'beta'
            if s != spin:
                continue
        vals.append(w[j].real)
    return np.array([mc.e_tot + vals[index], vals[index]])


@pytest.mark.parametrize('u,fit,frozen,index', [(False, False, 0, 1), (True, True, 1, 0)])
def test_finite_differences(u, fit, frozen, index):
    # The two independent fits also exercise their auxiliary responses.
    mol = gto.M(atom=WATER if frozen else H4, basis='sto-3g', spin=int(u), charge=int(u), verbose=0)
    opts = dict(u=u, fit=fit, frozen=frozen)
    mc = _cc(mol, **opts)
    cases = [(s, k) for s in ('IP', 'EA') for k in (('alpha', 'beta') if u else (None,))]
    states = [grad.kernel(mc, s, index, spin=k) for s, k in cases]
    if u:
        # The unrestricted default merges both spin projections. Its
        # lowest energy and density must coincide with the lower pole.
        for sector in ('IP', 'EA'):
            low = min((r for r in states if r.sector == sector), key=lambda r: r.omega)
            merged = grad.kernel(mc, sector, relative=False)
            assert_allclose(merged.energy, low.energy, atol=1e-10, rtol=0)
            assert_allclose(merged.gradient, low.gradient, atol=1e-8, rtol=0)
            assert_allclose(merged.dm1, low.dm1, atol=1e-8, rtol=0)
    coords = mol.atom_coords()
    op = mol.intor_symmetric('int1e_r', comp=3)[2]

    def values(dx=0.0, field=0.0):
        xyz = coords.copy()
        xyz[1, 2] += dx
        m = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        ref = _cc(m, **opts, field=field)
        return np.array([_energy(ref, s, k, index) for s, k in cases])

    def field_derivative(dm):
        coeff = mc.mo_coeff if u else (mc.mo_coeff,)
        return sum(np.einsum('ij,ji', c @ d @ c.T, op) for c, d in zip(coeff, dm if u else (dm,)))

    h = 2e-4
    dx = (values(dx=h) - values(dx=-h)) / (2 * h)
    h = 1e-5
    df = (values(field=h) - values(field=-h)) / (2 * h)
    for r, d, f in zip(states, dx, df):
        assert_allclose([r.gradient[1, 2], r.relative_gradient[1, 2]], d, atol=2e-6, rtol=0)
        assert_allclose(
            [field_derivative(r.dm1), field_derivative(r.difference_dm1)], f, atol=2e-6, rtol=0
        )
        assert_allclose(r.gradient.sum(0), 0.0, atol=1e-9)
        assert_allclose(np.cross(coords, r.gradient).sum(0), 0.0, atol=1e-8)
        assert max(abs(r.density_error), r.left_residual, r.right_residual) < 1e-8
        if u:
            t = [1.0, 0.0] if r.spin == 'alpha' else [0.0, 1.0]
            assert_allclose(
                np.trace(r.difference_dm1, axis1=-1, axis2=-2),
                np.asarray(t) * (-1 if r.sector == 'IP' else 1),
                atol=1e-10,
            )


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_tracking_gauge_and_rollback(reference, sector, monkeypatch):
    u, mc = reference
    spin = 'beta' if u else None
    track = grad.ChargedTracker(1, threshold=0.95)
    pairs = roots.solve(mc, u, False, sector, spin, 2, 1e-12, mc.ao2mo())
    pick, ref = track._propose(mc, u, sector, spin, pairs, 2)
    assert pick.scores is None and pick.index == 1
    track._commit(pick, ref)

    # Exchange the roots and renormalize reciprocally, including a sign.
    order = [1, 0, 2]
    new = replace(
        pairs,
        energy=pairs.energy[order],
        right=-2 * pairs.right[order],
        left=-0.5 * pairs.left[order],
    )
    pick, _ = track._propose(mc, u, sector, spin, new, 2)
    assert pick.accepted and pick.index == 0
    assert_allclose(pick.scores[0], 1.0, atol=1e-12)
    tie = replace(new, right=new.right[[0, 0, 2]], left=new.left[[0, 0, 2]])
    reject, _ = track._propose(mc, u, sector, spin, tie, 2)
    assert not reject.accepted and reject.index == 1
    monkeypatch.setattr(roots, 'solve', lambda *args: new)

    def failed(*args):
        raise RuntimeError('forced failure')

    monkeypatch.setattr(host, 'response', failed)
    with pytest.raises(RuntimeError, match='forced failure'):
        grad.kernel(mc, sector, nroots=2, spin=spin, tracker=track)
    assert track.index == 1 and track._reference is ref


def test_scanner():
    mol = gto.M(atom=H4, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    scan = grad.Scanner(mf, 'EA', nroots=2, relative=False)
    e, g = scan(mol)
    assert scan.converged and scan.e_tot == e
    assert scan.result.relative_gradient is None and scan.result.difference_dm1 is None
    xyz = mol.atom_coords()
    xyz[1, 2] += 0.001
    scan.atmlst = [1]
    e1, g1 = scan(mol.set_geom_(xyz, unit='Bohr', inplace=False))
    assert g1.shape == (1, 3)
    assert scan.result.selection.scores[0] > 0.999
    assert abs((e1 - e) / 0.001 - 0.5 * (g1[0, 2] + g[1, 2])) < 2e-6
    old = scan.result
    with pytest.raises(ValueError, match='keep atoms'):
        scan(gto.M(atom=H4, basis='sto-3g', charge=1, spin=1, verbose=0))
    assert not scan.converged and scan.result is old


def test_isolation_and_options():
    mol = gto.M(atom='H 0 0 0; H 0 0 .73', basis='sto-3g', verbose=0)
    rhf, uhf = _cc(mol), _cc(mol, True)
    for sector in ('IP', 'EA'):
        with pytest.raises(ValueError, match='isolated'):
            grad.kernel(uhf, sector, nroots=1)
        a = grad.kernel(uhf, sector, spin='alpha')
        b = grad.kernel(rhf, sector)
        assert_allclose(a.energy, b.energy, atol=1e-9, rtol=0)
        assert_allclose(a.gradient, b.gradient, atol=1e-8, rtol=0)
    for kwargs in [
        dict(index=True),
        dict(nroots=1, index=1),
        dict(z_tol=0),
        dict(conv_tol=np.nan),
        dict(spin='alpha'),
        dict(sector='EE'),
        dict(nroots=3),
        dict(tracker=grad.ChargedTracker()),
        dict(tracker=grad.ChargedTracker(), nroots=1, index=0),
    ]:
        with pytest.raises(ValueError):
            grad.kernel(rhf, **kwargs)
    bad = copy(rhf)
    bad.frozen = [1]
    with pytest.raises(NotImplementedError, match='frozen'):
        grad.kernel(bad)
    bad = copy(rhf)
    bad.converged = False
    with pytest.raises(RuntimeError, match='converge'):
        grad.kernel(bad)
    bad = copy(rhf)
    bad.max_memory = 1e-5
    with pytest.raises(MemoryError, match='max_memory'):
        grad.kernel(bad)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_tracking_rotated_satellites(reference, sector):
    """No singles survive. Rotate full spin-orbital holes and particles."""
    from scipy.linalg import block_diag
    from pyscf.cc import eom_uccsd

    u, mc = reference
    rng = np.random.default_rng(672)
    o, v = zip(*(t.shape for t in (mc.t1 if u else (mc.t1,))))
    occ, vir = [tuple(np.linalg.qr(rng.normal(size=(n, n)))[0] for n in sizes) for sizes in (o, v)]
    rotated = copy(mc)
    c = [a @ block_diag(p, q) for a, p, q in zip(mc.mo_coeff if u else (mc.mo_coeff,), occ, vir)]
    rotated.mo_coeff = np.array(c) if u else c[0]
    h, p = block_diag(*occ), block_diag(*vir)
    ip = sector == 'IP'
    m = h if ip else p
    obj = mc.EOMIP() if ip else mc.EOMEA()
    if u:
        spins = np.repeat([0, 1, 0, 1], o + v)
        to_spin = eom_uccsd.spatial2spin_ip if ip else eom_uccsd.spatial2spin_ea
        to_spatial = eom_uccsd.spin2spatial_ip if ip else eom_uccsd.spin2spatial_ea

    def rotate(x):
        a, b = obj.vector_to_amplitudes(x)
        if u:
            b = to_spin(b, spins)
        y = np.einsum('ijk,ia,jb,kc->abc', b, h, m, p, optimize=True)
        if u:
            y = to_spatial(y, spins)
        return obj.amplitudes_to_vector(a, y)

    r, d = rng.normal(size=(2, 2, obj.vector_size()))
    r[:, : len(m)] = d[:, : len(m)] = 0.0
    x = roots.Roots(np.array([0.1, 0.3]), r, d, np.zeros(2), np.zeros(2))
    tracker = grad.ChargedTracker(0, threshold=0.99)
    sel, ref = tracker._propose(mc, u, sector, None, x, 2)
    tracker._commit(sel, ref)
    changed = replace(
        x,
        right=np.stack([rotate(row) for row in r[::-1]]),
        left=np.stack([rotate(row) for row in d[::-1]]),
    )
    sel, _ = tracker._propose(rotated, u, sector, None, changed, 2)
    assert sel.index == 1 and sel.accepted
    assert_allclose(sel.scores[1], 1.0, atol=1e-12, rtol=0)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_dimer_reordering(sector):
    """A physical root switch. Follow the charge on the fixed H2 molecule."""

    def mol(x):
        return gto.M(atom=f'H 0 0 0; H 0 0 {x}; H 8 0 0; H 8 0 .78', basis='sto-3g', verbose=0)

    mf = scf.RHF(mol(0.775)).set(conv_tol=1e-13, conv_tol_grad=1e-9)
    scan = grad.Scanner(mf, sector, nroots=2, threshold=0.85)
    for i, x in enumerate((0.775, 0.785)):
        scan(mol(x))
        r = scan.result
        assert r.index == i
        assert abs(r.relative_gradient[1, 2]) < 1e-4
        assert abs(r.relative_gradient[3, 2]) > 0.15
    assert r.selection.scores[1] > 0.999
    assert r.selection.scores[0] < 1e-4
    # An independent right-only diagonalization at the second point.
    m = _cc(mol(0.785))
    assert_allclose(r.energy, _energy(m, sector, None, 1)[0], atol=1e-9, rtol=0)


@pytest.mark.parametrize('sector', ('IP', 'EA'))
def test_optimizer(sector, tmp_path, monkeypatch):
    pytest.importorskip('geometric')
    from pyscf.geomopt import geometric_solver

    monkeypatch.chdir(tmp_path)
    m = gto.M(atom='H 0 0 0; H 0 0 .8', basis='sto-3g', verbose=0)
    mf = scf.RHF(m).set(conv_tol=1e-13)
    scan = grad.Scanner(mf, sector, nroots=2, relative=False)
    ok, mol = geometric_solver.kernel(scan, maxsteps=25)
    energy, g = scan(mol)
    assert ok and np.max(abs(g)) < 1e-5 and scan.result.index == 0
    # As in the two-orbital limit test the charged determinant is exact.
    target = gto.M(
        atom=list(zip('HH', mol.atom_coords())),
        unit='Bohr',
        basis='sto-3g',
        spin=1,
        charge=1 if sector == 'IP' else -1,
        verbose=0,
    )
    ref = scf.UHF(target).run(conv_tol=1e-12)
    assert ref.converged
    assert_allclose(energy, ref.e_tot, atol=1e-9, rtol=0)
    assert_allclose(g, ref.nuc_grad_method().kernel(), atol=1e-8, rtol=0)


def test_preconditioner_invariance(reference):
    """A virtual level shift changes Jacobi denominators only."""
    u, mc = reference
    shifted = copy(mc)
    shifted.level_shift = 0.2
    opts = dict(spin='beta' if u else None, relative=False)
    r = grad.kernel(mc, 'EA', **opts)
    s = grad.kernel(shifted, 'EA', **opts)
    assert_allclose(r.energy, s.energy, atol=1e-11, rtol=0)
    assert_allclose(r.gradient, s.gradient, atol=1e-8, rtol=0)
    assert_allclose(r.dm1, s.dm1, atol=1e-8, rtol=0)


def test_conventional_water_archive():
    """All Cartesian components from the archived ORCA energy stencils."""
    import json
    from benchmarks import eom_charged_orca as oracle

    data = json.loads(oracle.DATA.read_text())
    mc = oracle._reference('water', False, None)
    for sector in ('IP', 'EA'):
        key = 'water_' + sector
        base, energy = data['cases'][key]['center']
        total, relative = oracle.gradients(data, key)
        q = grad.kernel(mc, sector)
        assert_allclose(q.reference_energy, base, atol=1e-8, rtol=0)
        assert_allclose(q.energy, energy, atol=1e-7, rtol=0)
        assert_allclose(q.gradient, total, atol=5e-7, rtol=0)
        assert_allclose(q.relative_gradient, relative, atol=5e-7, rtol=0)
        uhf = 'water_uhf_' + sector
        assert_allclose(
            data['cases'][uhf]['center'], data['controls'][uhf + '_beta'], atol=1e-11, rtol=0
        )


def test_open_shell_attachment_regression():
    """Independent determinant values from the documented --gradient check."""
    from benchmarks import eom_charged_orca as oracle

    mc = oracle._reference('nh2_beta', False, None)
    q = grad.kernel(mc, 'EA', spin='beta')
    assert_allclose(q.omega, 0.050893903264, atol=2e-9, rtol=0)
    assert_allclose(q.gradient[0, 2], -0.13043581554, atol=2e-8, rtol=0)
