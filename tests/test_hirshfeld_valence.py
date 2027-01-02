"""Independent reference densities and numerical limits for explicit valence sites."""
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf
from pyscf.data.elements import CONFIGURATION
from pyscf.dft.gen_grid import Grids
from pyscf.scf.atom_hf import get_atm_nrhf
from scipy.linalg import eigh

from benchmarks.hirshfeld_heavy import converge, molecule
from benchmarks.hirshfeld_valence import HEAVY, probe, product
from electrolites import stockholder
from electrolites._hirshfeld_valence import ValenceHF, _configuration


@pytest.mark.parametrize('name', ['rbcl', 'srf', 'hi', 'lao', 'auh', 'hgcl2'])
def test_independent_population(name):
    m = molecule(name)
    mf = converge(m)
    dm = mf.make_rdm1()
    if dm.ndim == 2:
        dm = np.stack([dm, dm])*.5
    grid = Grids(m)
    grid.level = 1
    grid.build(with_non0tab=False)
    # Reference forms full site densities with PySCF's standard atom driver
    # and integrates directly without blocking or orbital rescaling.
    atm = get_atm_nrhf(m, atomic_configuration=CONFIGURATION)
    ao = m.eval_gto('GTOval_sph', grid.coords)
    rho = []
    for i, (_, _, a, b) in enumerate(m.aoslice_by_atom()):
        _, _, c, occ = atm[m.atom_symbol(i)]
        d = (c*occ) @ c.T
        rho.append(((ao[:, a:b] @ d)*ao[:, a:b]).sum(axis=1))
    promol = np.sum(rho, axis=0)
    weight = rho/np.where(promol > 0., promol, 1.)
    a, b = ((ao @ dm)*ao).sum(axis=2)*grid.weights
    vals = stockholder.hirshfeld(mf, dm=dm, grids=grid, proatoms='valence_hf', block_size=2051)
    assert_allclose(vals['charges'], m.atom_charges()-weight @ (a+b), atol=3.e-6, rtol=0.)
    assert_allclose(vals['spin'], weight @ (a-b), atol=1.e-6, rtol=0.)
    assert_allclose(vals['proatom_electrons'], m.atom_charges(), atol=1.e-11, rtol=0.)
    assert_allclose(vals['proatom_angular'].sum(axis=1), m.atom_charges())
    assert vals['proatom_residual'].max() < 5.e-8
    assert stockholder.hirshfeld(mf, grids=grid)['proatoms'] == 'orca7'


def test_mixed_site_labels_pure_one_electron_and_rotation():
    m = gto.M(atom='Na1 1 0 0; Na2 0 0 1', basis='def2-svp',
              ecp={'Na1': 'lanl2dz'}, spin=0, verbose=0)
    old_env = m._env.copy()
    v = ValenceHF(m, np)
    assert_allclose(m._env, old_env, atol=0., rtol=0.)
    diag = v.diagnostics
    assert_allclose(diag['proatom_electrons'], [1., 11.], atol=1.e-12)
    assert_allclose(diag['proatom_angular'], [[1, 0, 0, 0], [5, 6, 0, 0]])
    ref = gto.M(atom='Na 0 0 0', spin=1, basis='def2-svp', ecp='lanl2dz', verbose=0)
    h = ref.intor('int1e_kin')+ref.intor('int1e_nuc')+ref.intor('ECPscalar')
    e, c = eigh(h, ref.intor('int1e_ovlp'))
    a = v.sites[0][1]
    assert_allclose(diag['proatom_energy'][0], e[0], atol=5.e-12, rtol=0)
    assert_allclose(a @ a.T, np.outer(c[:, 0], c[:, 0]), atol=5.e-12)
    for i, (rows, factor) in enumerate(v.sites):
        pts = m.atom_coord(i)+np.r_[np.eye(3), -np.eye(3), [[.6, .8, 0.]]]
        dens = ((m.eval_gto('GTOval_sph', pts)[:, rows] @ factor)**2).sum(axis=1)
        assert_allclose(dens, dens[0], atol=1.e-14)


@pytest.mark.parametrize('symbol', HEAVY)
def test_neutral_reconstruction_and_auto(symbol):
    m = probe(symbol)
    dm = product(m)
    with pytest.warns(RuntimeWarning, match='valence_hf.*entire molecule'):
        a = stockholder.hirshfeld(scf.UHF(m), dm=dm, level=1)
    assert a['proatoms'] == 'valence_hf'
    assert_allclose(a['charges'], 0., atol=6.e-5)
    assert_allclose(a['proatom_electrons'], [m.atom_charge(0), 1.], atol=1.e-11)
    assert_allclose(a['spin'].sum(), 1., atol=5.e-9)
    assert 0. < a['spin'][0] < 1.
    with pytest.raises(NotImplementedError, match='Mt–Cn'):
        stockholder.hirshfeld(scf.UHF(m), dm=dm, level=0, proatoms='orca7')


def test_zero_or_tiny_values_and_signed_grid():
    m = probe('Og')
    dm = product(m)
    v = ValenceHF(m, np)
    grid = SimpleNamespace(coords=np.array([[0., 0., .8], [1., .3, 2.1], [0., 0., 3.5]]),
                           weights=np.array([3., -1., .6]))
    ao = m.eval_gto('GTOval_sph', grid.coords)
    assert_allclose(v(ao*1.e-200, grid.coords), v(ao, grid.coords), atol=1.e-15)
    assert_allclose(v(ao*0., grid.coords), 0.)
    vals = stockholder.hirshfeld(scf.UHF(m), dm=dm, grids=grid, proatoms='valence_hf', block_size=1)
    ref = [np.sum((ao[:, rows] @ c)**2, axis=1) @ grid.weights for rows, c in v.sites]
    assert_allclose(vals['population'], ref, atol=1.e-13)
    assert vals['ngrid'] == 3


def test_incompatible_models_and_cores():
    m = probe('Sg')
    for model, error, pattern in [('spherical_hf', NotImplementedError, 'all-electron'),
                                  ('valence_hf', ValueError, 'tail_bounds')]:
        with pytest.raises(error, match=pattern):
            stockholder._hirshfeld_weights(m, None, model, np, tail_bounds=True)
    bad = gto.M(atom='Cu 0 0 0', spin=1, basis=[[0, [1., 1.]]], ecp='lanl2dz', verbose=0)
    with pytest.raises(ValueError, match='lacks capacity'):
        ValenceHF(bad, np)
    for label, n, message in [('Cu', 9, 'unknown ECP'), ('Ce', 47, 'filled subshell')]:
        atom = SimpleNamespace(nelectron=gto.charge(label)-n,
                               atom_pure_symbol=lambda i, sym=label: sym,
                               atom_nelec_core=lambda i, core=n: core)
        with pytest.raises(NotImplementedError, match=message):
            _configuration(atom)
