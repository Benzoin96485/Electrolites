"""Independent Cartesian and moving-overlap checks for FIC-NEVPT."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf
from scipy.spatial.transform import Rotation

from benchmarks.fic_nevpt_field import H2O
from benchmarks.fic_nevpt_nuclear import difference
from benchmarks.fic_nevpt_relax import _casci, _rhf, canonical, optimized
from electrolites.fic_nevpt import fic_nevpt


def _integrals(mol):
    return scf.hf.get_hcore(mol), mol.intor('int2e', aosym='s1')


def _component_control(p, mc, c, step):
    """Differentiate undifferentiated AO integrals and transport separately."""
    mol = mc.mol
    h0, g0 = _integrals(mol)
    d = p.make_rdm1(by_order=True)
    pair = p.eri_density(by_order=True)
    x = mol.atom_coords()

    def energy(y):
        pt = mol.set_geom_(y, unit='Bohr', inplace=False)
        h, g = _integrals(pt)
        # Orthonormalize the *central* frame in the displaced AO metric.
        # For this contribution keep h and g at the central geometry.
        w, u = np.linalg.eigh(c.T @ pt.intor_symmetric('int1e_ovlp') @ c)
        ct = c @ (u / np.sqrt(w)) @ u.T

        def single(a, mo):
            return np.einsum('kpq,pq->k', d, mo.T @ a @ mo)

        def double(a, mo):
            t = np.einsum('ijkl,ip,jq,kr,ls->pqrs', a, mo, mo, mo, mo, optimize=True)
            return .5 * np.einsum('kpqrs,pqrs->k', pair, t)

        nuc = np.zeros(len(d))
        nuc[0] = pt.energy_nuc()
        return np.array([single(h, c), double(g, c), single(h0, ct)+double(g0, ct), nuc])

    slopes = []
    for y in np.eye(x.size).reshape(-1, *x.shape):
        slopes.append((energy(x + step*y)-energy(x - step*y)) / (2*step))
    return np.array(slopes).transpose(1, 2, 0).reshape(4, len(d), *x.shape)


def test_all_cartesian_terms():
    mc = optimized(canonicalize=True)
    r = fic_nevpt(mc, 5, nfrozen=1, renormalize=True)
    p = r.properties().relaxed('casscf', mc=mc)
    gradient = p.nuclear_gradient(by_order=True, components=True)
    total = p.nuclear_gradient(components=True)
    coarse = _component_control(p, mc, r.mo_coeff, .002)
    fine = _component_control(p, mc, r.mo_coeff, .001)
    extrapolated = (4*fine - coarse) / 3
    for k, label in enumerate(('one_body', 'two_body', 'pulay', 'nuclear')):
        print(label, 'absolute errors', *(abs(x[k] - gradient[label]).max()
                                         for x in (coarse, fine, extrapolated)))
        assert_allclose(extrapolated[k], gradient[label], atol=5e-9, rtol=0)
        assert_allclose(gradient[label].sum(0), total[label], atol=1e-13, rtol=0)
    assert_allclose(extrapolated.sum(0), gradient['total'], atol=1e-8, rtol=0)
    assert_allclose(gradient['nuclear'][1:], 0., atol=0, rtol=0)
    assert_allclose(gradient['total'][1], 0., atol=0, rtol=0)
    assert_allclose(gradient['total'].sum(0), p.nuclear_gradient(), atol=1e-12, rtol=0)
    assert abs(gradient['pulay'][2:]).max() > 1e-4


@pytest.mark.parametrize('reference', ['rhf', 'casscf'])
def test_rotation_and_translation(reference):
    def calculate(mc):
        r = fic_nevpt(mc, 5, nfrozen=1)
        p = r.properties().relaxed(reference, mc=mc)
        return p.nuclear_gradient(by_order=True, components=True)

    rhf = reference == 'rhf'
    mc = canonical() if rhf else optimized(canonicalize=True)
    a = calculate(mc)
    rotation = Rotation.from_rotvec([.711, -.318, 1.102]).as_matrix()
    coords = mc.mol.atom_coords(unit='Angstrom') @ rotation + [.8, -.7, .3]
    atom = [(mc.mol.atom_symbol(i), x) for i, x in enumerate(coords)]
    b = calculate(canonical(atom) if rhf else optimized(atom, canonicalize=True))
    for key in a:
        print(reference, key, abs(a[key] @ rotation - b[key]).max())
        assert_allclose(a[key] @ rotation, b[key], atol=5e-9, rtol=0)


def _rhf_geometry(mc, r):
    p = r.properties().relaxed('rhf', mc=mc)
    g = p.nuclear_gradient(by_order=True)
    v = np.random.default_rng(431).normal(size=g.shape[1:])
    v /= np.linalg.norm(v)
    analytic = np.einsum('kax,ax->k', g, v)
    slopes, ov = difference(mc, 'rhf', r, v)
    print('rank, margin, errors', r.dimension, p.metric_margin, abs(slopes-analytic).max(1))
    assert ov > .999
    assert_allclose(slopes[-1], analytic, atol=5e-9, rtol=0)


@pytest.mark.parametrize('thresh,rank', [(1e-4, 25), (1e-6, 30)])
def test_rank_selection(thresh, rank):
    mc = canonical(H2O, 4, 4)
    r = fic_nevpt(mc, 5, nfrozen=2, thresh=thresh)
    assert r.dimension == rank
    _rhf_geometry(mc, r)


@pytest.mark.parametrize('cart', [False, True])
def test_polarized_basis(cart):
    # The Cartesian d shell retains a sixth (trace) function.
    basis = {'Li': gto.basis.load('sto-3g', 'Li') + [[2, [.4, 1.]]], 'H': 'sto-3g'}
    mf = _rhf(gto.M(atom='Li 0 .1 .2; H .4 -.3 1.76', basis=basis, cart=cart, verbose=0))
    mc = _casci(mf, 2, 2, 0, mf.get_hcore(), mf.mo_coeff)
    assert mc.mol.nao == 11 + int(cart)
    _rhf_geometry(mc, fic_nevpt(mc, 4, nfrozen=1))


def test_gaussian_nucleus_rejected():
    mf = _rhf(gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', nucmod='gaussian', verbose=0))
    mc = _casci(mf, 2, 2, 0, mf.get_hcore(), mf.mo_coeff)
    p = fic_nevpt(mc, 3).properties().relaxed('rhf', mc=mc)
    with pytest.raises(NotImplementedError, match='point-nucleus'):
        p.nuclear_gradient()
