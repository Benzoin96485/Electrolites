"""Circular dichroism of ROCIS states: determinants, CAS route, atoms, limits, symmetry, ORCA."""
from dataclasses import replace
import json

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data import nist
from scipy.sparse import csr_matrix

from benchmarks.rocis_mcd import DATA, compare
from electrolites import csf_rohf, gs_rocis, gs_rocis_soc, mcd, qdpt, rocis, rocis_soc, somf
from tests.test_gs_rocis_soc import CH2, ROT, SIH2, peak, solve, states

MU = nist.BOHR_MAGNETON/nist.HARTREE2J
KB = nist.BOLTZMANN/nist.HARTREE2J
SPIN = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])/2
N = np.array([1., -2., 2.])/3


@pytest.fixture(scope='module')
def refs():
    return {'ch2': solve(CH2, 2, '+-'), 'ch2t': solve(CH2, 2, '++'),
            'ch': solve('C 0 0 0; H 0 .3 1.1', 3, '++-'),
            'h2o': solve('O 0 0 0; H 0 .76 .59; H .1 -.76 .59', 0, '', converge=False)}


class Determinants:
    """One-body operators on all determinants with fixed electron number."""

    def __init__(self, dets, n):
        ne = dets[0].bit_count()
        self.n, space = n, [d for d in range(1 << 2*n) if d.bit_count() == ne]
        self.index = {d: k for k, d in enumerate(space)}
        rows = []
        for k, d in enumerate(space):
            for q in (q for q in range(2*n) if d >> q & 1):
                hole = d ^ (1 << q)
                left = (d & ((1 << q)-1)).bit_count()
                for p in (p for p in range(2*n) if not hole >> p & 1):
                    sign = (-1)**(left+(hole & ((1 << p)-1)).bit_count())
                    rows.append((self.index[hole | 1 << p], k, p, q, sign))
        self.rows = np.array(rows).T

    def __call__(self, spin, orbital):
        i, k, p, q, sign = self.rows
        h = np.kron(spin, orbital)
        return csr_matrix((h[p, q]*sign, (i, k)), shape=(len(self.index),)*2)


def explicit(mf, ref, result, field, temperature, direction, matrices=None, **kw):
    """Left and right absorption with SOC and field as operators on all M components."""
    mol, c = mf.mol, ref['mo_coeff']
    n, top = c.shape[1], []
    for change, block in result['sectors'].items():
        m = (matrices(change) if matrices else
             gs_rocis.matrices(mf, ref, spin_change=change, **kw))
        if not top:
            space = Determinants(m['determinants'], n)
            lower = space(np.array([[0., 0.], [1., 0.]]), np.eye(n))
        v = np.zeros((len(space.index), len(block['coeff'])))
        v[[space.index[d] for d in m['determinants']]] = m['transform'] @ block['coeff'].T
        top.append((v, m['multiplicity']))
    basis, energy, k = [], [], 0
    for v, mult in top:
        for x in v.T:
            for _ in range(mult):
                basis.append(x/np.linalg.norm(x))
                energy.append(result['root_energy'][k])
                x = lower @ x
            k += 1
    basis = np.array(basis).T
    assert peak(basis.conj().T @ basis-np.eye(len(energy))) < 1.e-10
    nc = (mol.nelectron-len(ref['csf']))//2
    occ = np.array([2.]*nc+[1.]*len(ref['csf'])+[0.]*(n-nc-len(ref['csf'])))
    z = c.T @ somf.somf_integrals(mol, (c*occ) @ c.T, 'exact') @ c*result['soc_scale']
    with mol.with_common_orig(result['magnetic'].origin):
        r = -(c.T @ mol.intor('int1e_r') @ c)
        ang = -1j*(c.T @ mol.intor('int1e_cg_irxp', comp=3) @ c)
    h = sum(space(SPIN[a], 1j*z[a]) for a in range(3))
    h = h+field*MU*sum(direction[a]*(space(np.eye(2), ang[a])
                                     + nist.G_ELECTRON*space(SPIN[a], np.eye(n))) for a in range(3))
    e, u = np.linalg.eigh(basis.conj().T @ (h @ basis)+np.diag(energy))
    u = basis @ u
    p = np.exp(-(e-e[0])/(KB*temperature))
    p /= p.sum()
    x = np.cross(direction, [1., 0., 0.])
    x /= np.linalg.norm(x)
    y = np.cross(direction, x)
    gap = e-e[:, None]
    out = []
    # Left circular light carries +1 unit of angular momentum along its direction.
    for helicity in (1, -1):
        mu = space(np.eye(2), np.einsum('a,apq->pq', x+1j*helicity*y, r)/np.sqrt(2.))
        out.append(2*np.maximum(gap, 0.)*abs(u.conj().T @ (mu @ u)).T**2*p[:, None])
    return gap, out


@pytest.mark.parametrize('name,lower,space', [
    ('h2o', 0, 'published'), ('ch2', 0, 'complete'), ('ch', 0, 'published'), ('ch2t', 5, 'published')])
def test_explicit_field(refs, name, lower, space):
    """Field and SOC as one-body operators on determinants, and the CAS route."""
    mf, ref = refs[name]
    r = gs_rocis_soc.analyze(mf, ref, 7, higher=6, lower=lower, space=space, magnetic=True,
                             complete_multiplets=True, soc_scale=20.)
    model = mcd.from_rocis(r)
    kw = dict(temperature=30., direction=N)
    out = mcd.analyze(model, 40., semiclassical=True, **kw)
    gap, (left, right) = explicit(mf, ref, r, 40., 30., N, space=space)
    i, j = out['initial'], out['final']
    grid = np.linspace(0., 40., 1601)

    def curve(strength):
        x = (grid[:, None]-gap[i, j]*nist.HARTREE2EV)/.1
        return np.exp(-.5*x*x) @ strength[i, j]/(.1*np.sqrt(2*np.pi))
    s = mcd.spectrum(out, grid, fwhm_ev=.1*np.sqrt(8*np.log(2.)))
    assert peak(s['cd']) > 1.e-5
    assert peak(s['left']-curve(left)) < 1.e-9
    assert peak(s['right']-curve(right)) < 1.e-9
    assert peak(s['left']+s['right']-2*s['absorption']) < 1.e-15
    # The same states with the densities, operators and plane waves of the CAS driver.
    c, nc = ref['mo_coeff'], (mf.mol.nelectron-len(ref['csf']))//2
    occ = np.array([2.]*nc+[1.]*len(ref['csf'])+[0.]*(c.shape[1]-nc-len(ref['csf'])))
    st = states(mf, ref, r, space=space)
    for x, e in zip(st, r['root_energy']):
        x.energy = e
    z = 20.*(c.T @ somf.somf_integrals(mf.mol, (c*occ) @ c.T, 'exact') @ c)
    cas = replace(qdpt.state_interaction(st, z), mol=mf.mol, active=c, core=c[:, :0])
    # Traces of the squared operator do not depend on the phases of the eigenvectors.
    a, b_ = (route(x, origin=[1., -2., .5]).zeeman for route, x in
             ((mcd.from_rocis, r), (mcd.from_cas, cas)))
    assert peak(np.einsum('aij,bji->ab', a, a)-np.einsum('aij,bji->ab', b_, b_)) < 1.e-8
    cas = mcd.from_cas(cas)
    for b in (40., 0.):
        rows = [mcd.analyze(m, b, semiclassical=True, **kw) for m in (model, cas)]
        for gauge in ('length', 'velocity', 'semiclassical'):
            a, b_ = (mcd.spectrum(x, grid, gauge=gauge) for x in rows)
            for key in ('absorption', 'cd', 'mcd'):
                assert peak(a[key]-b_[key]) < 1.e-8


def test_explicit_field_core_window(refs):
    """The S-1 space of rocis_soc.l_edge, for three closed donors of CH2."""
    mf, ref = refs['ch2t'][0], dict(csf='++', mo_coeff=refs['ch2t'][0].mo_coeff)
    r = rocis_soc.l_edge(mf, (0, 2), 7, higher=4, lower=6, magnetic=True, resolve_core=False,
                         complete_multiplets=True, soc_scale=20.)
    out = mcd.analyze(mcd.from_rocis(r), 40., temperature=30., direction=N)
    gap, (left, right) = explicit(mf, ref, r, 40., 30., N, lambda change: rocis.matrices(
        mf, spin_change=change, lower_space='core', orbwin=(0, 2, 0, mf.mol.nao-1)))
    i, j = out['initial'], out['final']
    assert peak(out['energy'][0]-gap[i, j]) < 1.e-10
    assert peak(out['f_length'][0]+out['df_length'][0]-left[i, j]) < 1.e-9
    assert peak(out['f_length'][0]-out['df_length'][0]-right[i, j]) < 1.e-9
    assert peak(out['df_length']) > 1.e-5


def test_both_modules(refs):
    """High-spin references give the same spectra through both modules."""
    mf, ref = refs['ch2t']
    kw = dict(higher=4, lower=5, magnetic=True)
    grid = np.linspace(0., 40., 801)
    curves = [mcd.spectrum(mcd.analyze(mcd.from_rocis(r), 7., temperature=4., semiclassical=True),
                           grid, gauge='semiclassical')
              for r in (rocis_soc.analyze(mf, 6, **kw), gs_rocis_soc.analyze(mf, ref, 6, **kw))]
    assert peak(curves[0]['absorption']-curves[1]['absorption']) < 1.e-7
    assert peak(curves[0]['mcd']-curves[1]['mcd']) < 1.e-8 < .01*peak(curves[0]['mcd'])


@pytest.fixture(scope='module')
def sodium():
    mf = scf.ROHF(gto.M(atom='Na', basis='def2-svp', spin=1, verbose=0))
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    return {k: f(magnetic=True, acceptor_stop=5) for k, f in (
        ('hs', lambda **kw: rocis_soc.l_edge(mf, (2, 4), **kw)),
        ('gs', lambda **kw: gs_rocis_soc.l_edge(mf, ('+', mf.mo_coeff), (2, 4), **kw)))}


@pytest.mark.parametrize('kind', ['hs', 'gs'])
def test_doublet_p_shell(sodium, kind):
    """2p -> 3s of an atom. Angular momentum alone fixes (L-R)/(L+R) per edge:
    -P/2 at L3 and +P at L2, with P = tanh(g mu_B B/2kT) from linear to saturated."""
    r = sodium[kind]
    model = mcd.from_rocis(r)
    assert peak(r['l3_hole'][2:]-np.r_[1., 1., 1., 1., 0., 0.]) < 1.e-3
    l3 = r['l3_hole'] > .5
    b = .1
    for t in (.02, .1, 1., 300.):
        out = mcd.analyze(model, b, temperature=t, direction=N, ninitial=2)
        core = out['final'] > 1
        p = np.tanh(nist.G_ELECTRON*MU*b/(2*KB*t))
        for edge, value in ((l3, -.5), (~l3, 1.)):
            k = core & edge[out['final']]
            f, df = out['f_length'][0, k].sum(), out['df_length'][0, k].sum()
            assert f > 1.e-3 and df/f == pytest.approx(value*p, abs=3.e-5)
        # No orbital moment in the ground state: the two edges cancel.
        df, f = ((out[k]/out['energy'])[0, core].sum() for k in ('df_length', 'f_length'))
        assert abs(df) < 1.e-8*f
    assert np.tanh(nist.G_ELECTRON*MU*b/(2*KB*.02)) > .99


def test_a_term():
    """1S -> 1P of an atom: opposite lines at +-mu_B B, independent of temperature."""
    mf = scf.ROHF(gto.M(atom='Be', basis='def2-svp', verbose=0)).run(conv_tol=1.e-12)
    r = gs_rocis_soc.analyze(mf, ('', mf.mo_coeff), 3, magnetic=True, soc_scale=0.)
    model = mcd.from_rocis(r)
    for t in (2., 300.):
        out = mcd.analyze(model, 10., temperature=t, direction=N, ninitial=1)
        f, df, e = out['f_length'][0], out['df_length'][0], out['energy'][0]
        bright = f > 1.e-6
        assert peak(e[bright]-r['energies'][1]-10.*MU*np.array([-1, 1])) < 1.e-10
        assert peak(df[bright]/f[bright]-[-1., 1.]) < 1.e-8
        grid = np.linspace(-1., 1., 4001)+e[1]*nist.HARTREE2EV
        s = mcd.spectrum(out, grid)
        # First order in the splitting. The gap factor of the strength adds the last term.
        shape = np.gradient(s['absorption'], grid)-s['absorption']/(e[1]*nist.HARTREE2EV)
        shape *= -10.*MU*nist.HARTREE2EV
        assert peak(s['mcd']-shape) < 1.e-4*peak(shape)


def test_b_and_c_terms(refs):
    """Closed shell: linear in B, constant in T. Doublet: linear in B/T, then saturated."""
    grid = np.linspace(2., 30., 1401)
    model = mcd.from_rocis(gs_rocis_soc.analyze(*refs['h2o'], 8, higher=8, magnetic=True))
    a, b, c = (mcd.spectrum(mcd.analyze(model, *x), grid)['mcd'] for x in ((5.,), (10.,), (5.,)))
    low = mcd.spectrum(mcd.analyze(model, 5., temperature=3.), grid)['mcd']
    assert peak(a) > 1.e-6
    assert peak(b-2*a) < 1.e-4*peak(a) and peak(a-low) < 1.e-8*peak(a) and peak(a-c) == 0.

    mf, ref = refs['ch']
    model = mcd.from_rocis(gs_rocis_soc.analyze(mf, ref, 8, higher=8, magnetic=True, soc_scale=5.))

    def curve(b, t):
        return mcd.spectrum(mcd.analyze(model, b, temperature=t, direction=N), grid)['mcd']
    # A constant from the A and B terms and a C term proportional to 1/T.
    x = [curve(.5, t) for t in (20., 40., 80.)]
    assert peak(x[0]-x[1]) > .3*peak(x[0])
    assert peak(x[0]-x[1]-2*(x[1]-x[2])) < 1.e-3*peak(x[0]-x[1])
    assert peak(curve(1., 20.)-2*x[0]) < 1.e-2*peak(x[0])
    assert peak(curve(.5, .05)-curve(.5, .025)) < 1.e-3*peak(curve(.5, .05)) > 1.e-2*peak(x[0])


def test_limits(refs):
    mf, ref = refs['ch']
    grid = np.linspace(2., 30., 701)
    kw = dict(temperature=5., angular_points=50)
    model = mcd.from_rocis(gs_rocis_soc.analyze(mf, ref, 6, higher=6, magnetic=True))
    plus, minus = (mcd.spectrum(mcd.analyze(model, b, **kw), grid) for b in (3., -3.))
    assert peak(plus['mcd']) > 1.e-5
    assert peak(plus['mcd']+minus['mcd']) < 1.e-12
    assert peak(plus['absorption']-minus['absorption']) < 1.e-12
    zero = mcd.spectrum(mcd.analyze(model, 0., **kw), grid)
    assert peak(zero['cd']) < 1.e-12
    # At zero field the absorption is that of the thermal driver.
    r = gs_rocis_soc.analyze(mf, ref, 6, higher=6, initial=2, temperature=5.)
    x = (grid[:, None]-r['energy_ev'])*np.sqrt(8*np.log(2.))/.2
    f = np.exp(-.5*x*x) @ r['f_length']*np.sqrt(8*np.log(2.))/(.2*np.sqrt(2*np.pi))
    assert peak(f-zero['absorption']) < 1.e-10
    # Without SOC the spin polarization is invisible. Without L as well nothing remains.
    free = mcd.from_rocis(gs_rocis_soc.analyze(mf, ref, 6, higher=6, magnetic=True, soc_scale=0.))
    cold, hot = (mcd.spectrum(mcd.analyze(free, 3., temperature=t), grid)['mcd'] for t in (2., 200.))
    assert peak(cold-hot) < 1.e-6*peak(cold) < 1.e-3*peak(plus['mcd'])
    r = gs_rocis_soc.analyze(mf, ref, 6, higher=6, magnetic=True, soc_scale=0.)
    free.zeeman = nist.G_ELECTRON*r['vectors'].conj().T @ r['magnetic'].spin @ r['vectors']
    assert peak(mcd.analyze(free, 3., **kw)['weights']
                @ mcd.analyze(free, 3., **kw)['df_length']) < 1.e-12


def test_rotation_and_grid():
    grid = np.linspace(2., 30., 701)
    args = ('B 0 0 0; H 0 0 1.5; H 0 1.6 .2', 3, '++-')
    models = [mcd.from_rocis(gs_rocis_soc.analyze(*solve(*args, rotation=x), 6, higher=6,
                                                  magnetic=True, soc_scale=20.))
              for x in (None, ROT)]
    kw = dict(temperature=5., semiclassical=True)
    for gauge in ('length', 'semiclassical'):
        a, b = (mcd.spectrum(mcd.analyze(m, 5., direction=d, **kw), grid, gauge=gauge)['mcd']
                for m, d in zip(models, (N, ROT @ N)))
        assert peak(a-b) < 1.e-5*peak(a)
    a, b, coarse = (mcd.spectrum(mcd.analyze(m, 5., temperature=5., angular_points=n), grid)['mcd']
                    for m, n in ((models[0], 194), (models[1], 194), (models[0], 50)))
    assert peak(a-b) < 1.e-5*peak(a)
    assert peak(a-coarse) < 1.e-3*peak(a)


def test_molecular_l_edge():
    """L edge of SiH2+ from both modules, and sum over polarizations."""
    mf = scf.ROHF(gto.M(atom=SIH2, spin=1, charge=1, basis='sto-3g', verbose=0))
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    kw = dict(nroots=8, higher=6, magnetic=True, complete_multiplets=True)
    ref = csf_rohf.scf(mf, '+', conv_tol_grad=1.e-8)
    grid = np.linspace(80., 140., 3001)
    curves = [mcd.spectrum(mcd.analyze(mcd.from_rocis(r), 3., temperature=2.), grid)
              for r in (rocis_soc.l_edge(mf, (2, 4), **kw), gs_rocis_soc.l_edge(mf, ref, (2, 4), **kw))]
    assert peak(curves[0]['mcd']) > .01*peak(curves[0]['absorption']) > 0.
    for key in ('absorption', 'mcd'):
        assert peak(curves[0][key]-curves[1][key]) < 1.e-5*peak(curves[0]['absorption'])


def test_invalid(refs):
    mf, ref = refs['ch2t']
    for bad in (None, {}, rocis_soc.analyze(mf, 2), gs_rocis_soc.analyze(mf, ref, 2)):
        with pytest.raises(ValueError):
            mcd.from_rocis(bad)
    r = rocis_soc.analyze(mf, 2, magnetic=True)
    with pytest.raises(ValueError):
        mcd.from_rocis(r, origin='nowhere')
    with pytest.raises(ValueError):
        rocis_soc.analyze(mf, 2, magnetic=1)


@pytest.fixture(scope='module')
def stored():
    return json.loads(DATA.read_text())


@pytest.mark.parametrize('name,gauges', [
    ('na_gs', ('length', 'velocity', 'semiclassical')), ('vf_is', ('velocity', 'semiclassical')),
    ('cuf2_gs', ('length', 'velocity', 'semiclassical')), ('nh2_gs_1e', ('semiclassical',)),
    ('gehm_hi', ('velocity', 'semiclassical')), ('ge2_noia_1e', ('semiclassical',))])
def test_orca(stored, name, gauges):
    """General-spin driver of ORCA with its orbitals, origin and offset of S+1 roots."""
    row, = compare(name, stored, fields=slice(0, 1))['fields']
    for gauge in gauges:
        assert row[gauge]['curve_df'] < 5.e-6 and row[gauge]['curve_f'] < 1.e-6


def test_orca_high_spin(stored):
    """The high-spin driver of ORCA has no orbital Zeeman term."""
    full, spin = (compare('na_hs', stored, fields=slice(0, 1), spin_only=x)['fields'][0]['length']
                  for x in (False, True))
    assert spin['curve_df'] < 5.e-6 < 1.e-3 < full['curve_df']
    # Splitting of the two L3 lines over 2 mu_B B is g of 2P3/2, 4/3 with and 2/3 without L.
    unit = 2*20.*MU*nist.HARTREE2WAVENUMBER
    for name, g in (('na_gs', 4/3), ('na_hs', nist.G_ELECTRON/3)):
        lines = stored['runs'][name]['lines']
        assert (lines[1][0]-lines[0][0])/unit == pytest.approx(g, abs=5.e-3)
