"""Local STEOM, IH-FSMR and EE-EOM-CCSD in a continuum: explicit fields and limits."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf
from pyscf.cc import eom_rccsd

from electrolites import dlpno_pcm, local_ee_pair, local_eom as le, local_eom_pair as pair
from electrolites import local_excited_pcm as lx, local_steom, local_steom_pair, steom_pcm
from electrolites._local_ee_pair_density import differences
from electrolites.dlpno.reference_cpu import CPUDLPNO
from test_dlpno_pcm import FULL, TIGHT, WATER, external, solvated
import test_steom
from test_local_steom_pair import _exact

fock_space = test_steom.fock_space
AUX = 'def2-svp-ri'
ACTIVE = dict(active=(3, 2), conv_tol=1e-9)
PNO = dict(TIGHT, T_CUT_PNO=1e-5)
OPTICAL = 1.776


@pytest.fixture(scope='module')
def water():
    return solvated('RHF', WATER)


@pytest.fixture(scope='module')
def canonical(water):
    c = steom_pcm.CCSD(water, 'ptes-half', frozen=1, auxbasis=AUX)
    c.conv_tol, c.conv_tol_normt = 1e-12, 1e-10
    c.run()
    assert c.converged
    return c


@pytest.fixture(scope='module')
def full(water):
    """DLPNO-CCSD with every truncation off."""
    return dlpno_pcm.kernel(water, 'ptes-half', auxbasis=AUX, **FULL)


@pytest.fixture(scope='module')
def truncated(water):
    return dlpno_pcm.kernel(water, 'pte', auxbasis=AUX, **PNO)


def test_canonical_limit(canonical, full):
    """Energies and both shifts of STEOM and IH-FSMR, singlets and triplets."""
    ref = steom_pcm.prepare(canonical, **ACTIVE)
    models = [lx.prepare(full, **ACTIVE), lx.prepare(full, form='expanded', **ACTIVE),
              lx.prepare(canonical, form='expanded', cutoff=0., **ACTIVE)]
    for method in ('steom', 'ih-fsmr'):
        for triplet in (False, True):
            kw = dict(method=method, triplet=triplet)
            r = ref.solve(4, **kw)
            want = [steom_pcm.shifts(ref, r, eps) for eps in (None, OPTICAL)]
            assert np.all(np.diff(r.energies) > 1e-3) and np.all(want[0] < -1e-3)
            for m in models:
                x = m.solve(4, **kw)
                assert_allclose(x.energies, r.energies, atol=2e-8, rtol=0)
                assert_allclose([m.shifts(x), m.shifts(x, OPTICAL)], want, atol=2e-8, rtol=0)


def test_field_as_external_operator(water, truncated):
    """Truncated spaces: gas-phase local methods with h + V[D0], and the field is not small."""
    plain, _ = external(water)
    opts = dict(PNO, auxbasis=AUX, triples=None, c_lmo=truncated.solver.orb.C_lmo)
    s = CPUDLPNO(plain, **opts)
    s.kernel()
    ref = pair.from_dlpno(s)
    a, b = lx.prepare(truncated, **ACTIVE), local_steom_pair.prepare(ref, **ACTIVE)
    assert a.model.ip.space.size < a.model.ip.space.full_size
    gas = scf.RHF(water.mol).run(conv_tol=1e-12)
    g = CPUDLPNO(gas, auxbasis=AUX, triples=None, **PNO)
    g.kernel()
    g = local_steom_pair.prepare(pair.from_dlpno(g), **ACTIVE)
    for triplet in (False, True):
        x, y = (m.solve(3, triplet=triplet).energies for m in (a, b))
        assert_allclose(x, y, atol=1e-8, rtol=0)
        assert np.max(abs(x-g.solve(3, triplet=triplet).energies)) > 5e-3
        p = lx.excitations(truncated, triplet=triplet)
        q = local_ee_pair.Problem(ref, triplet=triplet)
        x, y = (m.solve(n.local_space(), 2).energies for m, n in ((p, p.model), (q, q)))
        assert_allclose(x, y, atol=1e-8, rtol=0)
    # a solver run on the solvated SCF is the scheme PTE
    d = CPUDLPNO(water, **opts)
    d.kernel()
    m = lx.prepare(d, **ACTIVE)
    r, t = a.solve(3), m.solve(3)
    assert_allclose(t.energies, r.energies, atol=1e-8, rtol=0)
    assert_allclose(m.shifts(t, OPTICAL), a.shifts(r, OPTICAL), atol=1e-8, rtol=0)


def test_shift_is_the_quadratic_part(water, truncated):
    """G[D0 + P] - G[D0] - Tr V[D0] P, with P summed over singly excited determinants."""
    m = lx.prepare(truncated, **ACTIVE)
    r = m.solve(3)
    mo, d0 = water.mo_coeff[:, 1:], water.make_rdm1()
    no = r.vectors.shape[1]
    e0, v0 = water.with_solvent._get_vind(d0)
    static = m.shifts(r)
    for v, x in zip(r.vectors, static):
        p = np.zeros((mo.shape[1],)*2)
        for (i, a), y in np.ndenumerate(v):
            for (j, b), w in np.ndenumerate(v):
                p[no+a, no+b] += y*w*(i == j)
                p[i, j] -= y*w*(a == b)
        p = mo @ p @ mo.T
        e = water.with_solvent._get_vind(d0+p)[0]-e0-np.sum(v0*p)
        assert abs(e-x) < 1e-10
    ratio = (OPTICAL-1)/OPTICAL/(77.3553/78.3553)           # C-PCM
    assert_allclose(m.shifts(r, OPTICAL)/static, ratio, atol=1e-9)
    assert_allclose(m.shifts(r, 1.), 0., atol=1e-14)


def test_vacuum_limit(water):
    """eps = 1 in truncated spaces."""
    mf = solvated('RHF', WATER, eps=1.)
    r = dlpno_pcm.kernel(mf, 'ptes', auxbasis=AUX, **PNO)
    gas = scf.RHF(water.mol).run(conv_tol=1e-13, conv_tol_grad=1e-8)
    s = CPUDLPNO(gas, auxbasis=AUX, triples=None, c_lmo=r.solver.orb.C_lmo, **PNO)
    s.kernel()
    m, n = lx.prepare(r, **ACTIVE), local_steom_pair.prepare(pair.from_dlpno(s), **ACTIVE)
    for triplet in (False, True):
        x = m.solve(3, triplet=triplet)
        assert_allclose(x.energies, n.solve(3, triplet=triplet).energies, atol=1e-8, rtol=0)
        assert_allclose(m.shifts(x), 0., atol=1e-14)


def test_ee_canonical_limit(canonical, full):
    """EOM-EE of PySCF on the amplitudes in the field."""
    cc = canonical.cc
    for triplet in (False, True):
        m = lx.excitations(full, triplet=triplet, mode='projected')
        x = m.solve(m.model.full_space(), 3, properties=False if triplet else 'fixed_t_bra')
        eom = (eom_rccsd.EOMEETriplet if triplet else eom_rccsd.EOMEESinglet)(cc)
        eom.conv_tol = 1e-12
        e = eom.kernel(5, eris=canonical.eris)[0]
        assert_allclose(x.energies, e[:3], atol=2e-7, rtol=0)
        no, nv = cc.t1.shape
        static = m.shifts(x)
        for k, v in enumerate(eom.kernel(5, eris=canonical.eris)[1][:3]):
            one = eom.vector_to_amplitudes(v)[0]
            one = one/np.linalg.norm(one)
            p = np.block([[-one @ one.T, np.zeros((no, nv))], [np.zeros((nv, no)), one.T @ one]])
            p = canonical._c @ p @ canonical._c.T
            assert abs(static[k]-.5*np.sum(canonical.field.linear(p)*p)) < 2e-7
        if triplet:
            with pytest.raises(NotImplementedError, match='singlets'):
                m.shifts(x, density='unrelaxed')
        else:
            s = m.shifts(x, OPTICAL, 'unrelaxed')
            print('EE shifts, singles and unrelaxed', m.shifts(x, OPTICAL), s)
            assert np.all(s < -1e-3)


@pytest.mark.parametrize('scale', [1., .8])
def test_ee_difference_density(fock_space, scale):
    """Every element against operators in the 256 determinants of H4."""
    from copy import copy
    from scipy.linalg import expm
    cc, a, _, ref = fock_space
    cc = copy(cc)
    o, v = cc.t1.shape
    n = o+v
    op = [[sum(a[2*p+s].T @ a[2*q+s] for s in (0, 1)) for q in range(n)] for p in range(n)]
    ov = np.array([[op[o+b][i] for b in range(v)] for i in range(o)])

    def operator(x, y):
        return (np.einsum('ia,iaxy->xy', x, ov)
                + .5*np.einsum('ijab,iaxy,jbyz->xz', y, ov, ov, optimize=True))

    cc.t1, cc.t2 = scale*cc.t1, scale*cc.t2
    problem = local_ee_pair.Problem(_exact(cc))
    roots = problem.solve(problem.full_space(), 3, method='dense', properties='fixed_t_bra')
    got = differences(problem, roots)
    t = operator(cc.t1, cc.t2)
    basis = np.eye(cc.vector_size())
    ops = np.array([operator(*cc.vector_to_amplitudes(u)) for u in basis])
    b = (ops @ ref).T

    # lift right and left rows through the spatial amplitudes
    from electrolites._local_ee_pair_density import _strip

    def lift(row):
        x, y = _strip(roots.space, row)
        u = problem._h.u
        d = np.stack([y(i) for i in range(o)])
        d = np.einsum('ijab,Ii,Jj->IJab', d, u, u)
        return cc.amplitudes_to_vector(u @ x, d)

    ab = roots.absorption
    l0 = (ref+b @ lift(ab.lam)) @ expm(-t)
    for k in range(3):
        bra = (b @ lift(ab.left[k])) @ expm(-t)
        ket = expm(t) @ (ab.r0[k]*ref+b @ lift(roots.right[k]))
        assert abs(bra @ ket-1) < 1e-10
        for p, q in np.ndindex(n, n):
            want = bra @ op[q][p] @ ket-l0 @ op[q][p] @ expm(t) @ ref
            assert abs(got[k, p, q]-want) < 1e-10
    assert_allclose(np.trace(got, axis1=1, axis2=2), 0., atol=1e-11)


def test_smd():
    """CDS is in the reference energy once and in no excitation energy or shift."""
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).SMD()
    mf.with_solvent.solvent = 'water'
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    cds = float(np.ravel(mf.with_solvent.get_cds())[0])
    assert abs(cds) > 1e-4
    r = dlpno_pcm.kernel(mf, 'pte', auxbasis=AUX, **PNO)
    m = lx.prepare(r, **ACTIVE)
    plain, _ = external(mf_without_cds(mf))
    s = CPUDLPNO(plain, auxbasis=AUX, triples=None, c_lmo=r.solver.orb.C_lmo, **PNO)
    s.kernel()
    n = local_steom_pair.prepare(pair.from_dlpno(s), **ACTIVE)
    x = m.solve(3)
    assert_allclose(x.energies, n.solve(3).energies, atol=1e-8, rtol=0)
    assert_allclose(m.model.total_energies(x)-n.total_energies(x), cds, atol=1e-8, rtol=0)
    d0, static, fast = mf.make_rdm1(), m.shifts(x), m.shifts(x, OPTICAL)
    e0, v0 = mf.with_solvent._get_vind(d0)
    for p, y in zip(m.differences(x), static):
        assert abs(mf.with_solvent._get_vind(d0+p)[0]-e0-np.sum(v0*p)-y) < 1e-10
    # the same solvent object with the optical constant, same cavity
    other = mf.with_solvent.copy()
    other.eps = OPTICAL
    other.build()
    assert np.array_equal(other.surface['grid_coords'], mf.with_solvent.surface['grid_coords'])
    for p, y in zip(m.differences(x), fast):
        e = [other._get_vind(d0+z*p)[0] for z in (-1, 0, 1)]
        assert abs((e[0]+e[2])/2-e[1]-y) < 1e-10


def mf_without_cds(mf):
    """The electrostatic part only: same density, energy without the CDS term."""
    new = mf.copy()
    new.e_tot = mf.e_tot-float(np.ravel(mf.with_solvent.get_cds())[0])
    return new


def test_input_checks(water, truncated, canonical):
    gas = scf.RHF(water.mol).run()
    s = CPUDLPNO(gas, auxbasis=AUX, triples=None)
    with pytest.raises(TypeError, match='solvated'):
        lx.prepare(s)
    with pytest.raises(ValueError, match='form'):
        lx.prepare(truncated, form='direct')
    with pytest.raises(ValueError, match='expanded'):
        lx.prepare(canonical)
    m = lx.prepare(truncated, **ACTIVE)
    with pytest.raises(ValueError, match='dielectric'):
        m.shifts(m.solve(1), .5)
    # a reference that lost its field must not pass
    h = truncated.solver.mf.get_hcore
    try:
        truncated.solver.mf.get_hcore = lambda *args: scf.hf.get_hcore(water.mol)
        with pytest.raises(RuntimeError, match='reaction field'):
            lx.prepare(truncated, **ACTIVE)
    finally:
        truncated.solver.mf.get_hcore = h
    nh2 = solvated('ROHF', 'N 0 0 0; H 0 .8 .6; H 0 -.8 .6', 1)
    with pytest.raises(ValueError, match='restricted'):
        lx.prepare(dlpno_pcm.kernel(nh2, 'pte', auxbasis=AUX))
    assert isinstance(le.back_transform(truncated), le.BackTransformed)
    assert isinstance(lx.prepare(truncated, form='expanded', **ACTIVE).model, local_steom.Model)
    with pytest.raises(NotImplementedError, match='EE only'):
        m.shifts(m.solve(1), density='unrelaxed')
