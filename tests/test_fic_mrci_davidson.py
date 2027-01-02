"""MRCI +Q derivatives including the response of the reference weight."""
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df, gto, mcscf, scf

from benchmarks.fic_mrci_davidson import compare, example, solve
from benchmarks.fic_mrci_response import Comparison
from benchmarks.fic_nevpt_field import H2O, reference
from electrolites.fic_mrci import fic_mrci


def _check(c, ref, backend='cpu'):
    r = solve(c, backend)
    mc = c.mc if ref in ('rhf', 'casscf') else None
    p = r.properties(ref, mc=mc, davidson=True)
    assert p.davidson and p.davidson_gap > 1.e-7
    assert abs(p.make_rdm1().trace()-c.mc.mol.nelectron) < 1.e-9
    h = p.one_body(c.h, ao_repr=True)
    g = p.two_body(c.g, ao_repr=True)
    assert abs(h+g+c.mc.energy_nuc()-r.e_tot-r.e_davidson) < 1.e-9
    if mc is not None:
        total = p.nuclear_gradient()
        assert_allclose(total.sum(0), 0., atol=1.e-9)
        assert_allclose(np.cross(mc.mol.atom_coords(), total).sum(0), 0., atol=1.e-8)
    if c.fit is not None:
        db, dv = p.fitting_derivatives()
        assert abs((db*c.b).sum()-2*g) < 1.e-9
        assert abs((dv*c.v).sum()+g) < 1.e-9
    for key, (_, err) in compare(c, ref, p):
        assert abs(err[-1, 0]) < 1.e-8, (key, err)
    return r, p


@pytest.mark.parametrize('name, fitted, mode, freeze', [
    ('beh2', False, 'fixed', False),
    ('ch2', True, 'casci', False),
    ('water', True, 'rhf', False),
    ('nh2', False, 'casscf', False),
    ('beh2-casscf', True, 'casscf', True),
])
def test_independent_fields(name, fitted, mode, freeze):
    _check(example(name, fitted, freeze), mode)


def test_weight_derivative():
    """Omitting -Ec dw has a measurable effect even with a fixed CAS vector."""
    c = example('beh2', False)
    r = solve(c)
    fixed = r.properties()
    assert not fixed.davidson and fixed.davidson_gap is None
    p = r.properties(davidson=True)
    kind, op, step = next(c.directions())
    ci_slope = fixed.one_body(op, ao_repr=True)
    weighted = p.one_body(op, ao_repr=True)
    norm = []
    for sign in (1., -1.):
        h, _ = c.point('fixed', kind, sign*step*op)
        _, u = np.linalg.eigh(h)
        norm.append((h[0, 0], (u[0]**2).max()))
    ref_slope, dw = (np.asarray(norm[0])-norm[1])/(2.*step)
    frozen_weight = ci_slope+(1.-r.c0)*(ci_slope-ref_slope)
    print('weight term', weighted-frozen_weight, 'independent value', -r.e_corr*dw)
    assert abs(weighted-frozen_weight) > 1.e-6
    assert abs(weighted-frozen_weight+r.e_corr*dw) < 1.e-8
    with pytest.raises(ValueError, match='near-degenerate contracted'):
        r.properties(davidson=True, gap_tol=p.davidson_gap*1.01)


def test_moving_contraction():
    c = Comparison(reference(H2O, 4, 4), nfrozen=2, thresh=1.e-4)
    r, _ = _check(c, 'casci')
    assert r.dimension == 25


def test_truncated_fit(monkeypatch):
    monkeypatch.setattr(df.incore, 'cholesky_eri',
                        partial(df.incore.cholesky_eri, decompose_j2c='eig', lindep=.005))
    c = example('beh2', True)
    assert c.rank == len(c.v)-1
    _check(c, 'rhf')


def test_full_cas_and_guards():
    mc = reference('H 0 0 0; H 0 0 .74')
    r = fic_mrci(mc)
    p = r.properties('casci', davidson=True)
    assert np.isinf(p.davidson_gap) and r.e_davidson == 0.
    assert_allclose(p.eri_density(), r.properties().eri_density(), atol=1.e-12)
    with pytest.raises(ValueError, match='boolean'):
        r.properties(davidson='false')
    for key in ('ddci3', 'acpf', 'aqcc', 'cepa0'):
        with pytest.raises(ValueError, match='belongs to MRCI'):
            fic_mrci(mc, key).properties(davidson=True)


def test_selected_root():
    """Two distinct projected singlets in stretched H2, tracked independently."""
    mol = gto.M(atom='H 0 0 0; H 0 0 10', unit='Bohr', basis='6-31g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol).run(conv_tol=1.e-13), 1, 2).run()
    c = Comparison(mc, nfrozen=0)
    kind, op, _ = next(c.directions())
    # The two upper singlets have opposite inversion parity and are
    # separated by only 2.4e-7 Eh. Keep parity for the finite field.
    flip = np.roll(np.eye(mol.nao), mol.nao//2, axis=0)
    op = .5*(op+flip @ op @ flip.T)
    e, u = np.linalg.eigh(c.central[0])
    largest = int(np.argmax(u[0]**2))
    assert largest != 0 and e[largest]-e[0] > .46
    for target, k in [('reference', largest), ('lowest', 0)]:
        r = fic_mrci(mc, target=target, conv_tol=1.e-10)
        assert abs(r.e_tot-mc.energy_nuc()-e[k]) < 1.e-10
        if target == 'reference':
            with pytest.raises(ValueError, match='near-degenerate contracted'):
                r.properties(davidson=True, gap_tol=1.e-6)
        slope = r.properties(davidson=True).one_body(op, ao_repr=True)

        def energy(t):
            matrix, _ = c.point('fixed', kind, t*op)
            vals, vectors = np.linalg.eigh(matrix)
            j = int(np.argmax(abs(u[:, k] @ vectors)))
            assert abs(u[:, k] @ vectors[:, j]) > .999
            return vals[j]+(1.-vectors[0, j]**2)*(vals[j]-matrix[0, 0])

        def central(t):
            return (energy(t)-energy(-t))/(2.*t)

        fd = (4.*central(1.e-5)-central(2.e-5))/3.
        assert abs(slope-fd) < 1.e-8


@pytest.mark.parametrize('name, fitted, ref', [
    ('beh2', False, 'fixed'),
    ('water', True, 'rhf'),
    ('nh2', True, 'casscf'),
])
def test_gpu(name, fitted, ref):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    r, p = _check(example(name, fitted), ref, backend='gpu')
    assert isinstance(r._x, cp.ndarray) and p._xp is cp
