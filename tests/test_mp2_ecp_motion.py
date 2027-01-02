"""Moving-plane observables and valence MP2 density derivatives with ECPs."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest

from benchmarks import mp2_ecp_motion as native
from benchmarks import mp2_ri_motion as ri
from benchmarks.spinor_hessian import _diff
from electrolites import displacement_motion, mp2_density_motion as md
from electrolites import mp2_hyper_raman, mp2_ir, mp2_raman, mp2_spatial_raman as mr
from test_mp2_ecp_magnetizability import cluster
from test_mp2_ecp_raman import MODELS

FIELD = native.motion.FIELD
CUTS = [-.1, .3, .7, 1.15]


def _cluster(label):
    assert label == 'cluster'
    return cluster()


@pytest.mark.parametrize('method,aux,frozen,os,ss', MODELS)
def test_energy_probe(method, aux, frozen, os, ss):
    result = ri.energy('cluster', method, frozen, auxbasis=aux, c_os=os, c_ss=ss,
                       make_mol=_cluster)
    for key in ('total', 'correlation'):
        print(method, frozen, key, result[key])
        assert result[key]['error'] < 2.e-7


@pytest.mark.parametrize('method,aux,frozen,os,ss', MODELS[1:])
@pytest.mark.parametrize('corr', [False, True])
def test_independent_three_center(method, aux, frozen, os, ss, corr):
    out = ri.check('cluster', method, frozen, c_os=os, c_ss=ss, corr=corr, make_mol=_cluster)
    print(out)
    assert max(out[k] for k in ('density', 'alpha', 'electrons', 'residual')) < 1.e-9
    assert max(out['density_derivative'], out['dipole_derivative'], out['raman']) < 3.e-7


@pytest.mark.parametrize('method,aux,frozen,os,ss', MODELS)
def test_observed_moments(method, aux, frozen, os, ss):
    m = cluster()
    mf = ri.solve(m, method=method)
    opts = dict(auxbasis=aux, frozen=frozen, c_os=os, c_ss=ss)
    v = ri.direction(m)
    axis = np.array([.6, -.48, .64])
    geom = md.kernel(mf, CUTS, v, axis=axis, **opts)
    e = md.electric(mf, CUTS, order=3, axis=axis, **opts)
    p = mr.kernel(mf, CUTS, v, order=2, axis=axis, **opts)
    apt = mp2_ir.kernel(mf, **opts)['apt']
    a = mp2_raman.kernel(mf, **opts)
    b = mp2_hyper_raman.kernel(mf, **opts)
    assert_allclose(geom.dipole[0], np.sum(v*(apt @ axis)), atol=1.e-9, rtol=0.)
    assert_allclose(e.reference.electrons, 4., atol=1.e-10)
    assert_allclose(geom.reference.charge, e.reference.charge, atol=1.e-10)
    for profile in (geom.derivative, e.first, e.second, e.third,
                    p.first.derivative, p.second.derivative):
        assert_allclose(profile.electrons, 0., atol=2.e-8, rtol=0.)
    for key in ('alpha', 'beta', 'gamma'):
        assert_allclose(getattr(e, key), np.tensordot(axis, b[key], axes=1), atol=1.e-8, rtol=1.e-10)
    assert_allclose(p.alpha_derivative[0], np.einsum('ax,axij,i->j', v, a['derivative'], axis),
                    atol=1.e-9, rtol=0.)
    assert_allclose(p.beta_derivative[0], np.einsum('ax,axijk,i->jk', v, b['derivative'], axis),
                    atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('method,aux,frozen,os,ss', MODELS)
@pytest.mark.parametrize('corr', [False, True])
def test_moving_plane(method, aux, frozen, os, ss, corr):
    m = cluster()
    mf = ri.solve(m, method=method)
    v = ri.direction(m)
    opts = dict(auxbasis=aux, frozen=frozen, c_os=os, c_ss=ss, correlation_only=corr)
    frame = dict(bond=(0, 1), fractional=True)
    move = np.tile([.1, -.4, .8], (m.natm, 1))
    before = m._env.copy()
    p = mr.kernel(mf, CUTS, [v, move], order=2, polarization=FIELD, **opts, **frame)
    nuclear = md.nuclear(mf, [v, move], **opts)
    geom = nuclear.project(CUTS, **frame)
    np.testing.assert_array_equal(m._env, before)
    if corr:
        assert abs(geom.reference.electrons) < 1.e-11

    def displaced(t):
        mol = m.set_geom_(m.atom_coords()+t*v, unit='bohr', inplace=False)
        x = ri.solve(mol, method=method, seed=mf.make_rdm1())
        q = md.nuclear(x, v*0., **opts)
        f = mr.kernel(x, CUTS, v*0., order=2, polarization=FIELD, **opts, **frame)
        return q.density, *[getattr(profile, key)
                            for profile in (q.project(CUTS, **frame).reference,
                                            f.first.reference, f.second.reference)
                            for key in ('charge', 'density', 'first_moment')]

    ddm, *fd = _diff(displaced, .0005)
    assert_allclose(nuclear.derivative[0], ddm, atol=1.e-7, rtol=0.)
    for j, response in enumerate((geom, p.first, p.second)):
        for i, key in enumerate(('charge', 'density', 'first_moment')):
            r = getattr(response.derivative, key)
            assert_allclose(r[1], 0., atol=1.e-8, rtol=0.)
            assert_allclose(r[0], fd[3*j+i], atol=3.e-7, rtol=1.e-9)


def test_hf_subtraction():
    m = cluster()
    mf = ri.solve(m, method='exact')
    opts = dict(bond=(0, 1), fractional=True, directions=ri.direction(m))
    total = md.kernel(mf, CUTS, **opts)
    corr = md.kernel(mf, CUTS, correlation_only=True, **opts)
    ref = displacement_motion.kernel(mf, CUTS, **opts)
    assert_allclose(total.dipole-corr.dipole, ref.dipole, atol=1.e-9, rtol=0.)
    for key in ('charge', 'density', 'first_moment'):
        a, b, c = [getattr(r.derivative, key) for r in (total, corr, ref)]
        assert_allclose(a-b, c, atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('method', [md.kernel, md.electric, mr.kernel])
def test_spin_orbit_guard(monkeypatch, method):
    mf = ri.solve(cluster(), method='exact')
    monkeypatch.setattr(mf.mol, 'has_ecp_soc', lambda: True)
    with pytest.raises(NotImplementedError, match='spin-orbit'):
        method(mf, CUTS)


def _primitive_planes(mol, fraction):
    """Closed-form matrix elements for this uncontracted s-only test."""
    from scipy.special import erf

    assert mol.nao == mol.nbas and all(mol.bas_angular(i) == 0 for i in range(mol.nbas))
    a = np.array([mol.bas_exp(i).item() for i in range(mol.nbas)])
    r = mol.atom_coords()
    bond = r[1]-r[0]
    length = np.linalg.norm(bond)
    centers = r[[mol.bas_atom(i) for i in range(mol.nbas)]]
    t = (centers-r[0]) @ bond/length
    exponent = a[:, None]+a
    offset = fraction*length-((a*t)[:, None]+a*t)/exponent
    rr = np.linalg.norm(centers[:, None]-centers, axis=-1)**2
    pair = a[:, None]*a
    s = (2*np.sqrt(pair)/exponent)**1.5*np.exp(-pair/exponent*rr)
    return (s*.5*(1+erf(np.sqrt(exponent)*offset)),
            s*np.sqrt(exponent/np.pi)*np.exp(-exponent*offset**2))


def test_mixed_probe_energies():
    """Third and fourth mixed derivatives of fresh SCS-MP2 energies."""
    from pyscf import mp, scf
    from benchmarks.mp2_density_motion import _weights

    m = cluster()
    mf = ri.solve(m, method='exact')
    v, seed = ri.direction(m), mf.make_rdm1()
    scale = dict(c_os=1.2, c_ss=1/3)
    dt, df, dq, fraction = .008, .008, .004, .43
    results = np.empty((5, 7, 2, 2))
    for i in range(-2, 3):
        mol = m.set_geom_(m.atom_coords()+i*dt*v, unit='bohr', inplace=False)
        op = _primitive_planes(mol, fraction)
        h = scf.hf.get_hcore(mol)
        field = np.einsum('i,ipq->pq', FIELD, mol.intor('int1e_r', comp=3))
        for j in range(-3, 4):
            for k, probe in enumerate(op):
                def energy(q):
                    core = h+j*df*field+q*probe
                    f = ri.solve(mol, method='exact', seed=seed, hcore=core)
                    pt = mp.MP2(f).run()
                    return f.e_tot, scale['c_os']*pt.e_corr_os+scale['c_ss']*pt.e_corr_ss

                results[i+2, j+3, k] = _diff(energy, dq)

    for corr in (False, True):
        r = mr.kernel(mf, [fraction], v, order=2, bond=(0, 1), fractional=True,
                      polarization=FIELD, correlation_only=corr, **scale)
        rows = results[..., 1] if corr else results.sum(axis=-1)
        for degree, part in enumerate((r.first, r.second), 1):
            mixed = np.einsum('i,j,ijk->k', _weights(2, 1)/dt,
                              _weights(3, degree)/df**degree, rows)
            direct = np.array([part.derivative.charge[0, 0], part.derivative.density[0, 0]])
            print('energy', corr, degree, direct, direct-mixed)
            assert_allclose(direct, mixed, rtol=0, atol=5.e-7 if degree == 1 else 3.e-5)


def test_large_derivative_symmetry():
    rng = np.random.default_rng(7)
    c = rng.normal(size=(23, 23))
    x = rng.normal(size=(3, 23, 23))*1.e5
    ao = md._ao(c, x)
    assert_allclose(ao, ao.swapaxes(-1, -2), rtol=0, atol=0.)
    assert_allclose(ao, c @ (.5*(x+x.swapaxes(-1, -2))) @ c.T, rtol=1.e-12, atol=2.e-9)


@pytest.mark.parametrize('key,explicit', [('rbh', 10), ('hi', 26)])
def test_orca_stencils(key, explicit):
    data = json.loads(native.DATA.read_text())[key]
    mol, _, _ = native.reference(key)
    assert mol.nelectron == explicit
    assert mol.atom_nelec_core(0) == 28
    assert sum(len(group) for group in data.values()) == 61
    for tag, study in native.STUDIES.items():
        native.motion.validate(data[tag], key, stencil=study.steps, make_input=native.geometry)
        for row in data[tag].values():
            assert row['check'] < 1.e-9
            assert row['trace'] < 3.e-10
    base = data['motion']['base0']
    assert np.max(abs(np.array(base['pmp2ur'])-base['pmp2re'])) > .01


@pytest.mark.parametrize('key', ['rbh', 'hi'])
def test_relaxed_profiles(key):
    from pathlib import Path
    import sys

    aux = Path(sys.prefix)/'share/psi4/basis/def2-svp-ri.gbs'
    if key == 'rbh' and not aux.is_file():
        pytest.skip('Rb requires the full def2-SVP/C auxiliary file')
    data = json.loads(native.DATA.read_text())
    result = native.compare(key, data, aux)
    m, r = result['motion'], result['raman']
    assert m['static'] < 1.e-9
    assert m['motion']['small'] < 2.e-8
    assert m['first']['small'] < 5.e-8
    assert m['second']['large'] < 2.e-5
    # Strong cubic response of RbH, test relative to the largest component.
    assert m['third']['small'] < 1.e-5*m['third']['size']
    assert r['first']['large'] < 3.e-5
    assert r['second']['large'] < 2.e-4*r['second']['scale']
    for component in (r['first'], r['second']):
        assert component['trace'] < 1.e-9
