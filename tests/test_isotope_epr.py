"""End-to-end isotope changes and principal-axis independence."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto

from electrolites import aniso_hyperfine_epr as hf, nuclear_isotopes as ni, spinor_doublet as sd


def test_multiplicity_and_gap():
    m = gto.M(atom='H 0 0 0', basis='def2-svp', spin=1, verbose=0)
    for a, multiplicity in [(1, [1, 3]), (2, [2, 4])]:
        sites = ni.select(m, {0: a})
        d = sd.one_electron(m, g_factors=sites, gauge='london', balance='rmb')
        x = hf.from_doublet(d, sites)
        e = x.model.energies_cm*hf.MHZ_PER_CM
        gap = (sites[0].I+.5)*np.trace(d.hyperfine[0].A)/3
        assert_allclose(e-e[0], np.repeat([0., gap], multiplicity), atol=1.e-8)


def test_efg_and_spinless():
    m = gto.M(atom='He .2 .1 0; H .14 .51 .83', basis='6-31g', spin=1, charge=2, verbose=0)
    sites = ni.select(m, {0: 4, 1: 2})
    d = sd.one_electron(m, g_factors=sites)
    v = np.diag([-.2, -.5, .7])
    row = dict(atom=1, V=v)
    x = hf.from_doublet(d, sites, efg=[row])
    q = hf.quadrupole_from_efg(1, v, sites[1].Q)
    y = hf.from_tensors(.5, [hf.Nucleus(1, sites[1].g_N, d.hyperfine[1].A, q)], g=d.g)
    assert x.nuclear.shape == (1, 3, 6, 6)
    assert_allclose(x.model.energies_cm, y.model.energies_cm)
    with pytest.raises(ValueError, match='duplicate'):
        hf.from_doublet(d, sites, efg=[row, row])
    with pytest.raises(ValueError, match='field gradient'):
        hf.from_doublet(d, sites, efg=[])
    with pytest.raises(ValueError, match='inconsistent isotope'):
        hf.from_doublet(d, ni.select(m))
    with pytest.raises(ValueError, match='hyperfine'):
        hf.from_doublet(d, {3: sites[1]})
    with pytest.raises(TypeError, match='Isotope'):
        hf.from_doublet(d, {1: 2})
