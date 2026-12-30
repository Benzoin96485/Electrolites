"""Analytic overlap, linked-library conventions and independent gCP controls."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto
from pyscf.lib import param

from electrolites import _gcp_overlap as sto

PAIR_DATA = json.loads((Path(__file__).parents[1]/'benchmarks'/'data'/
                        'composite_3c_pairs_orca7.json').read_text())


def test_quadrature_overlap_and_slope():
    r = np.array([.01, 1., 3., 8., 20., 45., 60.])
    a = 1.39
    s, ds = sto.overlap(r, 1, 1, a, a)
    x = a*r
    poly = 1 + x + x*x/3
    np.testing.assert_allclose(s, np.exp(-x)*poly, rtol=2e-13, atol=0.)
    np.testing.assert_allclose(ds, a*((1+2*x/3)/poly - 1), atol=2e-14)
    for n in (1, 2, 3):
        norm, grad = sto.overlap(0., n, n, a, a)
        assert abs(norm-1) < 5e-14 and abs(grad) < 5e-14
        for m in (1, 2, 3):
            for b in (a, a+1e-10, 3.6):
                f, d = sto.overlap(r, n, m, a, b)
                u, v = sto.overlap(r, m, n, b, a)
                np.testing.assert_allclose(f, u, rtol=2e-12, atol=0.)
                np.testing.assert_allclose(d, v, atol=1e-13)
                # Independent derivative by a complex displacement of the
                # prolate integrand at fixed radial and angular nodes.
                h = 1e-20
                t, y, w = sto._quad()
                z = (r+1j*h)[:, None, None]
                r1, r2 = t/(a+b)+z*y, t/(a+b)+z*(1-y)
                raw = (w*r1**n*r2**m*np.exp(-a*r1-b*r2+t)).sum(axis=(-2, -1))
                np.testing.assert_allclose(d, raw.imag/(h*raw.real), atol=1e-13)


def test_library_convention_and_guard():
    r = np.array([3., 5.])
    for z in range(21, 37):
        for values in (sto._LEGACY, sto._REFERENCE):
            s, _ = sto.overlap(r, 3, 1, values[z]*1.1526, 1.6469*1.1526)
            e = np.exp(-1.1549*r**1.1763)/np.sqrt(s)
            assert sto.library_exponent(z, e[1]/e[0]) == values[z]
    with pytest.raises(RuntimeError, match='overlap'):
        sto.library_exponent(30, 1.)
    with pytest.raises(RuntimeError, match='derivative'):
        sto.legacy_slope(0.)
    # Real libraries with the same overlap may differ on the near-equal
    # derivative. Check both conventions for a Si-C pair independently.
    a, b = 1.1526*sto._REFERENCE[[14, 6]]
    s, ds = sto.overlap(3., 3, 2, a, b)
    base = -1.1549*1.1763*3**.1763
    assert not sto.legacy_slope(base - .5*ds)
    assert sto.legacy_slope(base - .5*sto._equal_log_derivative(3., 3, 2, a, b, s))


@pytest.mark.parametrize('method', ['HF-3c', 'PBEh-3c', 'B3LYP-3c'])
def test_sc_to_kr_and_mapped_elements(method):
    pytest.importorskip('pyscf.dispersion')
    from electrolites.composite_3c import corrections
    from benchmarks.composite_3c_pairs import molecule

    seen = 0
    for key, (r, energy, *_) in PAIR_DATA['series'].items():
        level, pair = key.split('_')
        if level != method:
            continue
        mol = molecule(pair, r)
        e, g = corrections(mol, method, True)['gcp']
        assert abs(e-energy) < 3e-9, key
        assert abs(g.sum(axis=0)).max() < 3e-13
        seen += 1
    assert seen == 32


@pytest.mark.parametrize('method', ['HF-3c', 'PBEh-3c', 'HSE-3c', 'B3LYP-3c'])
def test_mixed_heavy_and_homologue_gradients(method):
    pytest.importorskip('pyscf.dispersion')
    from electrolites.composite_3c import corrections

    # Contains pairs of the same element and mapped transition metals,
    # a light s,p pair, and a heteronuclear pair with near-equal decay.
    atoms = ['N', 'S', 'Br', 'Br', 'Fe', 'I', 'Ag', 'Hg', 'O', 'La', 'Ce']
    rng = np.random.default_rng(811)
    xyz = 1.6*rng.normal(size=(len(atoms), 3))
    mol = gto.M(atom=list(zip(atoms, xyz)), spin=None,
                basis={'default': [[0, [1., 1.]]]}, verbose=0)
    e, g = corrections(mol, method, True)['gcp']
    np.testing.assert_allclose(g.sum(axis=0), 0., atol=1e-12)
    np.testing.assert_allclose(np.cross(xyz, g).sum(axis=0), 0., atol=1e-12)
    direction = rng.normal(size=xyz.shape)
    direction /= np.linalg.norm(direction)

    def value(h):
        other = mol.set_geom_(xyz+h*direction*param.BOHR, unit='Angstrom', inplace=False)
        return corrections(other, method)['gcp']

    assert abs(value(0.)-e) < 5e-12
    h = .005
    fd = (8*(value(h)-value(-h))-value(2*h)+value(-2*h))/(12*h)
    assert abs(fd-np.vdot(direction, g)) < 2e-8
    flip = gto.M(atom=list(zip(atoms, xyz))[::-1], spin=None,
                 basis={'default': [[0, [1., 1.]]]}, verbose=0)
    flipped, grad = corrections(flip, method, True)['gcp']
    assert abs(e-flipped) < 1e-10
    np.testing.assert_allclose(g, grad[::-1], atol=1e-10)


def test_near_equal_derivative_and_orca_hypothesis():
    pytest.importorskip('pyscf.dispersion')
    from benchmarks.composite_3c_pairs import radial_comparisons

    rows = list(radial_comparisons(PAIR_DATA))
    assert len(rows) == 36
    assert sum(0 < gap < .1 for _, gap, *_ in rows) == 23
    for key, gap, observed, fd, exact, alt in rows:
        assert abs(exact-fd) < 1e-8, key
        assert abs((alt if gap < .1 else exact)-observed) < 1e-8, key
    assert max(abs(observed-fd) for _, _, observed, fd, *_ in rows) > 6e-5


def test_zero_virtual_minix_force():
    pytest.importorskip('pyscf.dispersion')
    from electrolites.composite_3c import corrections
    from benchmarks.composite_3c_pairs import fd, molecule

    for pair, row in PAIR_DATA['fd'].items():
        _, g = corrections(molecule(pair, PAIR_DATA['r0_angstrom']), 'HF-3c', True)['gcp']
        np.testing.assert_allclose(g[:, 2], fd(row)[:, 1], rtol=0., atol=1e-7)
        np.testing.assert_allclose(g.sum(axis=0), 0., atol=3e-13)
        # The two native programs read decimal angstrom coordinates
        # independently. Compare the imbalance at the nanohartree scale.
        assert abs(sum(row['dz'])-sum(row['isolated'][1:])) < 1e-9
        assert abs(fd(row)[:, 0].sum()) < 3e-9
    be_ne = PAIR_DATA['fd']['Be-Ne']
    assert abs(sum(be_ne['dz'])) > 1.6e-3
    assert abs(fd(be_ne)[:, 0].sum()) < 2e-9
