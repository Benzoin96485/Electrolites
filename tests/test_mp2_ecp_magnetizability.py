"""Independent angular projection and complex MP2 energies with a scalar ECP."""
from functools import partial

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto
from scipy.spatial.transform import Rotation

from benchmarks.mp2_london_magnetizability import POINT, differentiate, london, mag, ri
from electrolites import _magnetic_ecp, magnetizability as hf
from test_magnetic_ecp import LOCAL, CHANNELS, SMALL, field_ecp, molecule


def cluster():
    """Two explicit pairs and a synthetic Li ECP, with no symmetry."""
    return gto.M(atom='Li .12 -.2 .31; H .23 1.45 -.63; H -1.51 .17 .9; H -1.33 .12 2.31',
                 unit='bohr', basis={'Li': SMALL, 'H': SMALL},
                 ecp={'Li': [2, [LOCAL]+CHANNELS]}, verbose=0)


@pytest.mark.parametrize('path', ['center', 'straight'])
@pytest.mark.parametrize('method,aux,frozen,os,ss', [
    ('exact', None, 0, 1., 1.), ('exact', ri.PAIR, 1, 1., 1.),
    ('j', ri.PAIR, 0, 1.2, 1./3.), ('jk', ri.PAIR, 1, 1.3, 0.)])
def test_complex_fields(path, method, aux, frozen, os, ss):
    mf = ri.solve(cluster(), method=method)
    calc = mag.kernel(mf, gauge='london', ecp_path=path, auxbasis=aux, frozen=frozen,
                      origin=POINT, c_os=os, c_ss=ss)
    # The entire nonlocal matrix, including orbital phases, comes from
    # angular projection at finite field. No analytic ECP integrals enter.
    perturb = london(mf, aux, frozen, field_ecp=partial(field_ecp, path=path, nrad=72, nang=170))
    zero, v, y = differentiate(perturb, .003)
    assert abs(zero[0]-mf.e_tot) < 2.e-9
    assert abs(os*zero[1]+ss*zero[2]-calc['e_corr']) < 1.e-10
    assert calc['ecp_path'] == path and calc['response_residual'] < 1.e-10
    corr = os*y[1]+ss*y[2]
    for key, target in [('scf', y[0]), ('corr', corr), ('total', y[0]+corr)]:
        proj = np.einsum('vi,ij,vj->v', v, calc[key], v)
        print(path, method, aux, frozen, key, abs(proj-target).max())
        assert_allclose(proj, target, rtol=0, atol=5.e-9 if key == 'corr' else 3.e-7)


@pytest.mark.parametrize('path', ['center', 'straight'])
@pytest.mark.parametrize('method,aux,frozen', [('exact', None, 0), ('jk', ri.PAIR, 1)])
def test_frame_origin(path, method, aux, frozen):
    m = cluster()
    mf = ri.solve(m, method=method)
    opts = dict(gauge='london', ecp_path=path, auxbasis=aux, frozen=frozen)
    a = mag.kernel(mf, **opts)
    with m.with_common_orig(-POINT):
        before = m._env.copy()
        b = mag.kernel(mf, origin=POINT, **opts)
        np.testing.assert_array_equal(m._env, before)
    rotation = -Rotation.from_rotvec([.17, -.31, .26]).as_matrix()
    moved = m.set_geom_(m.atom_coords() @ rotation+POINT, unit='Bohr', inplace=False)
    c = mag.kernel(ri.solve(moved, method=method), **opts)
    assert abs(a['diamagnetic']-b['diamagnetic']).max() > .1
    assert_allclose(a['total'], a['explicit']+a['response'], atol=1.e-10, rtol=0.)
    for key in ('scf', 'corr', 'total'):
        assert_allclose(a[key], b[key], atol=1.e-10, rtol=0.)
        assert_allclose(c[key], rotation.T @ a[key] @ rotation, atol=2.e-9, rtol=0.)


@pytest.mark.parametrize('cart', [True, False])
@pytest.mark.parametrize('path', ['center', 'straight'])
def test_hf_and_density_stack(cart, path):
    mf = ri.solve(molecule(cart=cart), method='exact')
    ref = hf.magnetizability(mf, origin=POINT, ecp_path=path)
    val = mag.kernel(mf, origin=POINT, gauge='london', ecp_path=path, c_os=0., c_ss=0.)
    for key in ('total', 'diamagnetic', 'paramagnetic', 'explicit', 'response'):
        assert_allclose(val[key], ref[key], atol=2.e-9, rtol=0.)
    assert_allclose(val['corr'], 0., atol=1.e-11, rtol=0.)
    densities = np.random.default_rng(321).normal(size=(3, mf.mol.nao, mf.mol.nao))
    _, batch = _magnetic_ecp.derivatives(mf.mol, densities, path)
    single = [_magnetic_ecp.derivatives(mf.mol, d, path)[1] for d in densities]
    assert_allclose(batch, single, atol=1.e-12, rtol=0.)


def test_guards_and_paths():
    for local in (False, True):
        mf = ri.solve(molecule(small=True, local=local), method='exact')
        a, b = (mag.kernel(mf, gauge='london', ecp_path=p) for p in ('center', 'straight'))
        delta = abs(a['corr']-b['corr']).max()
        assert delta < 1.e-10 if local else delta > 1.e-6
    with pytest.raises(NotImplementedError, match='ecp_path'):
        mag.kernel(mf, gauge='london')
    with pytest.raises(ValueError, match='london'):
        mag.kernel(mf, ecp_path='center')
    with pytest.raises(ValueError, match='ecp_path'):
        mag.kernel(mf, gauge='london', ecp_path='auto')
    with pytest.raises(ValueError, match='requires a scalar'):
        mag.kernel(ri.solve(ri.molecule('water'), method='exact'),
                   gauge='london', ecp_path='center')
    mf.mol._ecpbas[0, gto.SO_TYPE_OF] = 1
    with pytest.raises(NotImplementedError, match='spin-orbit'):
        mag.kernel(mf, gauge='london', ecp_path='straight')


def test_native_property_level():
    import json
    from benchmarks import mp2_ecp_magnetizability as study

    records = json.loads(study.DATA.read_text())
    scf = json.loads(study.scf.DATA.read_text())['cases']
    for key, deck in study.inputs():
        row = records[key]
        ref = scf[key.removesuffix('-london')]
        assert row['input'] == deck and row['normal'] and row['printed']
        assert row['method'] == 'SCF'
        assert row['energy'] < ref['energy']-.01
        assert_allclose(row['tensor'], ref['magnetizability'], atol=1.e-7, rtol=0.)
