"""Control the angular rule before SCF and on counterpoise centers."""
import pickle

import numpy as np
import pytest
from pyscf import dft, gto, scf

from benchmarks.eda_ghost_grid import electrostatic
from electrolites import eda_nocv as eda


def molecule():
    return gto.M(atom='Li 0 0 0; H 0.1 0 1.65; H .3 .08 2.39', basis='6-31g*',
                 charge=1, verbose=0, parse_arg=False)


def test_selective_and_accumulated():
    f = dft.RKS(molecule(), xc='PBE0')
    f.grids.level = 1
    f.grids.atom_grid = {'H': (35, 146)}
    f.grids.build()
    previous = f.grids.prune
    assert f.grids.coords is not None
    assert eda.refine_grid(f, 'Li') is f
    assert f.grids.coords is None and f.grids.weights is None
    assert f.grids.level == 1 and f.grids.atom_grid == {'H': (35, 146)}
    radii = np.geomspace(.001, 15., 100)
    p = pickle.loads(pickle.dumps(f.grids.prune))
    assert (previous(3, radii, 302) != 302).any()
    np.testing.assert_array_equal(p(3, radii, 302), 302)
    np.testing.assert_array_equal(p(1, radii, 146), previous(1, radii, 146))
    eda.refine_grid(f, [np.int64(1), 'H'])
    assert f.grids.prune.elements == {1, 3}
    assert f.grids.prune.original is previous
    np.testing.assert_array_equal(f.grids.prune(1, radii, 146), 146)
    f.grids.prune = None
    eda.refine_grid(f, 'Li')
    assert f.grids.prune is None


@pytest.mark.parametrize('element', [False, 0, [], -1, 'C', ['Li', 'C'], None, 1.5, 'Invalid'])
def test_bad_input(element):
    mf = dft.RKS(molecule())
    old = mf.grids.prune
    with pytest.raises(ValueError, match='element'):
        eda.refine_grid(mf, element)
    assert mf.grids.prune is old


def test_hf_and_stale():
    with pytest.raises(ValueError, match='KS'):
        eda.refine_grid(scf.RHF(molecule()), 'Li')
    mf = dft.RKS(molecule())
    mf.mo_coeff = np.eye(mf.mol.nao)
    with pytest.raises(ValueError, match='initial SCF'):
        eda.refine_grid(mf, 3)


def run(mode, gpu=False):
    m = molecule()
    mf = dft.RKS(m, xc='PBE0')
    mf.grids.level = 1
    if gpu:
        mf = mf.to_gpu()
    if mode == 'selected':
        eda.refine_grid(mf, 'Li')
    elif mode == 'all':
        eda.refine_grid(mf, [1, 3])
    elif mode == 'manual':
        mf.grids.prune = None
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-8
    mf.kernel()
    before = mf.grids.coords
    r = eda.eda(mf, [[0], [1, 2]], charges=[1, 0], counterpoise=True)
    assert mf.grids.coords is before
    return r


def test_explicit_reference():
    all_atoms, manual = run('all'), run('manual')
    for k in ('interaction', 'electrostatic', 'orbital_ts', 'pauli'):
        assert abs(all_atoms[k]-manual[k]) < 1.e-10


def test_ghost_basis():
    r = run('selected')
    mol = r['mol']
    left, right = [f['mf'] for f in r['fragments']]
    assert right.mol.atom_charge(0) == 0
    assert right.mol.atom_symbol(0) == 'Li'
    assert right.grids.prune.elements == left.grids.prune.elements == {3}
    dms = left.make_rdm1(), right.make_rdm1()
    energy = electrostatic(mol, [left.mol, right.mol], dms)
    assert abs(energy-r['electrostatic']) < 1.e-10
    assert abs(electrostatic(mol, [right.mol, left.mol], dms[::-1])-energy) < 1.e-10


def test_all_angular_controls():
    import json

    from benchmarks.eda_ghost_orientation import ARCHIVE, diagnostics
    rows = json.loads(ARCHIVE.read_text())
    out = diagnostics(rows)
    assert out['nominal']['rms'] > 4.e-6
    assert out['reduced']['rms'] < 1.7e-7
    assert out['reduced']['density'] < 8.e-6
    assert out['4334']['spread'] < 3.e-10
    assert out['590']['spread'] > 2.e-6
    with pytest.raises(ValueError, match='incomplete'):
        diagnostics(rows[:-1])
    rows[0]['nominal']['density'] = -1.
    with pytest.raises(ValueError, match='invalid'):
        diagnostics(rows)


def test_angular_frames():
    from benchmarks.eda_ghost_orientation import ROTATIONS, rotated
    from benchmarks.eda_multifragment import molecule as metal
    m = metal('three')
    x = np.random.default_rng(1512).normal(size=(35, 3))
    before = m.eval_gto('GTOval_sph', x)
    for label, transform in ROTATIONS.items():
        ghost, u = rotated(m, label)
        assert ghost.atom_charge(0) == 0 and ghost.atom_symbol(0) == 'Li'
        after = ghost.eval_gto('GTOval_sph', x@transform.T)
        np.testing.assert_allclose(after, before@u.T, rtol=0., atol=3.e-13)
