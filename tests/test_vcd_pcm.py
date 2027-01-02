"""Moving equilibrium dielectrics for both nuclear and adjoint VCD paths."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import vcd_pcm as bench
from electrolites import _vcd, vibrations as vib
from test_vcd_response import _probe


@pytest.mark.parametrize('label', bench.CASES)
def test_fields_and_forces(label):
    row = bench.check(**bench.CASES[label])
    assert max(row['apt'], row.get('aat', 0.), row['hessian']) < 1.e-6
    assert row['energy'] < 5.e-6
    assert max(row['adjoint'], row['symmetry']) < 2.e-8


@pytest.mark.parametrize('model,xc,spin,surface,moving', [
    ('COSMO', 'pbe0', 0, 'ISWIG', True), ('SS(V)PE', 'tpss', 1, 'SWIG', True),
    ('IEFPCM', 'cam-b3lyp', 1, 'ISWIG', False)])
def test_ks_determinants(model, xc, spin, surface, moving):
    e, d, a, b = _probe(xc, spin, surface, model=model, moving=moving)
    print(model, abs(e-d).max(), abs(a-b))
    assert_allclose(e, d, atol=2.e-6, rtol=0.)
    assert_allclose(a, b, atol=2.e-6, rtol=0.)


@pytest.mark.parametrize('name', ['COSMO-ri-j', 'IEF-PCM-ri-jk', 'SS(V)PE-direct', 'tpssh'])
def test_modes_and_state(name):
    cfg = dict(bench.CASES[name])
    moving = cfg.pop('moving', False)
    mol = bench._molecule(cfg.pop('label'))
    mf = bench.solve(mol, **cfg)
    pcm = mf.with_solvent
    before = pcm._intermediates
    cached = {key: before[key].copy() for key in ('q', 'q_sym', 'v_grids')}
    eq = pcm.equilibrium_solvation
    direct, h = _vcd.response(mf, True, 1.e-10, 100, grid_response=moving)
    ref = vib.vcd(mf, grid_response=moving)
    ext = vib.vcd(mf, h, grid_response=moving)
    for key in ('apt', 'aat'):
        assert_allclose(direct[key], ext[key], atol=2.e-8, rtol=0.)
    assert_allclose(h.sum(axis=0), 0., atol=2.e-8, rtol=0.)
    for key in ('frequency', 'rotatory_strength', 'ir_intensity'):
        assert_allclose(ref[key], ext[key], atol=5.e-6, rtol=1.e-8)
    assert pcm._intermediates is before and eq == pcm.equilibrium_solvation
    for key, value in cached.items():
        np.testing.assert_array_equal(value, before[key])


@pytest.mark.parametrize('model', bench.METHODS)
def test_mirror(model):
    """Use a nonplanar geometry with a nonzero chiral signal."""
    from test_vcd_response import _molecule

    m = _molecule(0)
    other = m.set_geom_(-m.atom_coords(), unit='Bohr', inplace=False)
    left, right = [vib.vcd(bench.solve(mol, model, 'ri-jk')) for mol in (m, other)]
    assert abs(left['rotatory_strength']).max() > 1.e-3
    for key in ('frequency', 'ir_intensity'):
        assert_allclose(left[key], right[key], atol=2.e-6, rtol=1.e-8)
    assert_allclose(left['rotatory_strength'], -right['rotatory_strength'],
                    atol=2.e-6, rtol=1.e-8)
