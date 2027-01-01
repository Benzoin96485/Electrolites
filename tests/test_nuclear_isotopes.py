"""An explicit isotope carries its spin, signed g and Q to each property."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from electrolites import efg_hfc as eh, epr_response as epr, magnetizability, nmr
from electrolites import nuclear_isotopes as ni, spinor_doublet, x2c_spinor


@pytest.mark.parametrize('label,mass,spin,g,q', [
    ('H', 1, .5, 5.58569468, 0.),
    ('H', 2, 1., .8574382, .00286),
    ('He', 4, 0., 0., 0.),
    ('Li', 7, 1.5, 2.170951, -.0400),
    ('C', 12, 0., 0., 0.),
    ('C', 13, .5, 1.4048236, 0.),
    ('C', 14, 0., 0., 0.),  # ENSDF parent record, 0+.
    ('N', 14, 1., .403761, .02044),
    ('N', 15, .5, -.56637768, 0.),
    ('O', 17, 2.5, -.757516, -.0256),
])
def test_tabulated(label, mass, spin, g, q):
    r = ni.lookup(label, mass)
    assert r.A == mass and r.I == spin
    assert_allclose([r.g_N, r.Q, r.moment], [g, q, g*spin], atol=1.e-12)
    assert ni.lookup(r.Z, np.int64(mass)) == r


def test_all_records():
    assert len(ni._table()) >= 300
    for key in ni._table():
        obj = ni.lookup(*key)
        assert obj.moment == obj.g_N*obj.I
        assert (obj.I*2-obj.A) % 2 == 0
        if obj.I < 1:
            assert obj.Q == 0.


@pytest.mark.parametrize('args', [
    ('H', True), (0, 0), (1., 2), ('He', 81), ('H', .2), ('C', 0), ('X', 2),
])
def test_unknown(args):
    with pytest.raises(ValueError):
        ni.lookup(*args)


@pytest.mark.parametrize('args', [
    (0, 1, .5, 1.), (1, 0, 1., 1.), (1, 1, 1., 1.), (1, 2, .5, 1.),
    (1, 1, .5, np.nan), (6, 14, 3., .273), (6, 12, 0., 1.), (7, 15, .5, 1., .2),
    (1, 2, 1., .8, np.inf), (7, 14, 1., True),
])
def test_bad_record(args):
    with pytest.raises(ValueError):
        ni.Isotope(*args)


@pytest.fixture(scope='module')
def ammonia():
    m = gto.M(atom='N 0 0 .1; H .8 .3 -.3; H -.2 .9 -.2; H -.5 -.7 -.4',
              basis='sto-3g', verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-12)
    assert mf.converged
    return mf


def test_selector(ammonia):
    m = ammonia.mol
    n = ni.Isotope(7, 15, .5, -.566)
    sites = ni.select(m, {'N': n, 'H': 2, 2: 1}, atoms=[3, 2, 0])
    assert list(sites) == [3, 2, 0]
    assert sites[0] == n and sites[2].A == 1 and sites[3].A == 2
    assert ni.select(m)[0].A == 14
    assert ni.select(m, atoms=[]) == {}
    for key in (True, -1, 6, 'F', 'h'):
        with pytest.raises(ValueError):
            ni.select(m, {key: 1})
    with pytest.raises(TypeError):
        ni.select(m, [1, 2, 3])
    with pytest.raises(ValueError, match='match'):
        ni.select(m, {'H': n})
    for atoms in ([1, 1], [True], [4]):
        with pytest.raises(ValueError):
            ni.select(m, atoms=atoms)


def test_ghosts_and_ecp():
    m = gto.M(atom='Na 0 0 0; H 0 .2 1.1; ghost-H .7 .4 .3',
              basis={'Na': 'lanl2dz', 'H': 'sto-3g'}, ecp={'Na': 'lanl2dz'}, verbose=0)
    a = ni.select(m)
    assert list(a) == [0, 1] and a[0].Z == 11
    assert ni._check_site(m, 0, a[0]).A == 23
    with pytest.raises(ValueError):
        ni.select(m, atoms=[2])


def test_efg(ammonia):
    m = ammonia.mol
    data = ni.select(m, {'N': 15, 1: 2})
    n14 = eh.efg(ammonia, [0], quad_moments={0: ni.lookup('N', 14)})[0]
    n15, d, h, _ = eh.efg(ammonia, quad_moments=data)
    assert n14['isotope'] == 14 and n14['I'] == 1. and n14['C_Q_MHz'] != 0.
    assert n15['isotope'] == 15 and n15['I'] == .5 and n15['C_Q_MHz'] is None
    assert_allclose(n15['V'], n14['V'])
    assert d['isotope'] == 2 and d['Q'] > 0.
    assert_allclose(d['C_Q_MHz'], d['principal'][2]*.00286*eh.AU_BARN_TO_MHZ)
    assert h['isotope'] == 1 and h['C_Q_MHz'] is None
    with pytest.raises(ValueError, match='unknown quadrupole'):
        eh.efg(ammonia, [0], quad_moments={0: ni.Isotope(7, 14, 1., .4)})
    with pytest.raises(ValueError, match='match'):
        eh.efg(ammonia, [1], quad_moments={1: data[0]})


def test_hydrogen_hyperfine():
    m = gto.M(atom='H .2 .1 .3', basis='def2-svp', spin=1, verbose=0)
    mf = scf.UHF(m).run(conv_tol=1.e-12)
    a, b = ni.select(m), ni.select(m, {0: 2})
    ratio = b[0].g_N/a[0].g_N
    x, y = [eh.hfc(mf, g_factors=g)[0] for g in (a, b)]
    assert y['isotope'] == 2 and y['g_N'] == b[0].g_N
    assert_allclose(y['A'], x['A']*ratio, atol=1.e-11)
    assert epr._nuclei(m, [0], b)[1] == [2]
    assert magnetizability._g_factors(m, [0], b)[0] == [2]
    u, v = [spinor_doublet.one_electron(m, g_factors=g).hyperfine[0] for g in (a, b)]
    assert (u.isotope, v.isotope) == (1, 2)
    assert_allclose(v.A, u.A*ratio, atol=1.e-11)
    with pytest.raises(ValueError, match='match'):
        eh.hfc(mf, g_factors={0: ni.lookup('N', 15)})


def test_hydrogen_coupling():
    m = gto.M(atom='H 0 0 0; H .2 .1 .7', basis='6-31g', verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-12)
    data = ni.select(m, {0: 2})
    x, y = [nmr.spin_spin(mf, terms=['fc'], g_factors=g) for g in (None, data)]
    assert_allclose(y['J_iso']['total'], x['J_iso']['total']*data[0].g_N/data[1].g_N)
    assert_allclose(y['K_iso']['total'], x['K_iso']['total'])
    m.nucprop = {'H': {'mass': 2}}
    assert_allclose(nmr.atom_gyro_list(m), data[0].g_N)
    with pytest.raises(ValueError):
        nmr.spin_spin(mf, terms=['fc'], g_factors={0: ni.lookup('C', 13)})


def test_spinor_efg_gradient():
    m = gto.M(atom='He 0 0 0; H .3 .2 .87', charge=1, basis='sto-3g', verbose=0)
    state = x2c_spinor.solve(m, conv_tol=1.e-13, conv_tol_grad=1.e-11)
    params = ni.select(m, {1: 2})
    a, b = [state.efg_grad([1], quad_moments=q)[0] for q in (params, ni.select(m))]
    assert_allclose(a['dV'], b['dV'])
    assert b['dC_Q_MHz'] is None
    assert_allclose(a['dC_Q_MHz'], a['dVzz']*params[1].Q*eh.AU_BARN_TO_MHZ)

def test_quadrupole_choice():
    from dataclasses import replace
    m = gto.M(atom='O 0 0 0; H .8 0 .5; H -.7 .3 .5', basis='sto-3g', verbose=0)
    mf = scf.RHF(m).run(conv_tol=1.e-12)
    a = ni.lookup('O', 17)
    b = replace(a, Q=-.02558)
    x, y = [eh.efg(mf, [0], quad_moments={'O': row})[0] for row in (a, b)]
    assert x['I'] == y['I'] == 2.5 and x['isotope'] == y['isotope'] == 17
    assert_allclose(x['V'], y['V'])
    assert abs(x['C_Q_MHz']) > .001
    assert_allclose(x['C_Q_MHz']*b.Q/a.Q, y['C_Q_MHz'], atol=1.e-13)


def test_wrong_site_label():
    m = gto.M(atom='H .1 .2 .3', basis='sto-3g', spin=1, verbose=0)
    n = ni.lookup('N', 15)
    with pytest.raises(ValueError, match='match'):
        spinor_doublet.one_electron(m, g_factors={0: n})
    with pytest.raises(ValueError, match='match'):
        magnetizability._g_factors(m, [0], {0: n})
    with pytest.raises(ValueError, match='match'):
        epr._nuclei(m, [0], {0: n})

def test_nitrogen_sign(ammonia):
    mol = ammonia.mol
    light, heavy = [ni.select(mol, {'N': a}) for a in (14, 15)]
    kwargs = dict(pairs=[(0, 1)], terms=['fc'])
    a, b = [nmr.spin_spin(ammonia, g_factors=g, **kwargs) for g in (light, heavy)]
    assert a['J_iso']['total'][0]*b['J_iso']['total'][0] < 0.
    assert_allclose(b['J_iso']['total'], a['J_iso']['total'] * heavy[0].g_N/light[0].g_N)
    assert_allclose(b['K']['total'], a['K']['total'])


def test_spinless_carbon():
    m = gto.M(atom='C 0 0 0; H 0 0 1.2', spin=1, basis='sto-3g', verbose=0)
    mf = scf.UHF(m).run(conv_tol=1.e-11)
    assert mf.converged
    a, b = [eh.hfc(mf, [0], g_factors=ni.select(m, {0: mass}))[0] for mass in (13, 14)]
    assert np.max(abs(a['A'])) > 1.
    assert b['isotope'] == 14 and b['g_N'] == 0.
    assert_allclose(b['A'], 0.)
