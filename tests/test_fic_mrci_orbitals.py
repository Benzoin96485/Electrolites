"""RHF and CASSCF orbital response and FIC nuclear gradients."""
from copy import copy
from functools import partial

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df, gto, mcscf, scf

from benchmarks.fic_mrci_orbitals import REFERENCES, Geometry, checks, example
from electrolites.fic_mrci import fic_mrci


def _check(name, fitted, method, *, backend='cpu', freeze=False):
    c = example(name, fitted, freeze)
    ref = REFERENCES[name]
    r = c.solve(method, backend)
    p = r.properties(ref, mc=c.mc)
    assert p.orbital_gap > 1.e-7
    assert abs(p.make_rdm1().trace()-c.mc.mol.nelectron) < 1.e-10
    h = p.one_body(c.h, ao_repr=True)
    g = p.two_body(c.g, ao_repr=True)
    assert abs(h+g-r.e_tot+c.mc.energy_nuc()) < 1.e-9
    parts = p.nuclear_gradient(components=True)
    grad = parts.pop('total')
    assert_allclose(grad, sum(parts.values()), atol=1.e-11, rtol=0.)
    assert_allclose(grad.sum(0), 0., atol=2.e-9)
    assert_allclose(np.cross(c.mc.mol.atom_coords(), grad).sum(0), 0., atol=2.e-8)
    if fitted:
        fit = p.fitting_gradient_components()
        assert set(fit) == {'primary', 'auxiliary', 'metric'}
        assert_allclose(parts['two_body'], sum(fit.values()), atol=1.e-10, rtol=0.)
    for kind, (_, err) in checks(c, ref, {method: p}):
        assert abs(err[-1, 0]) < 1.e-8, (name, method, kind, err)
    return p


@pytest.mark.parametrize('name, fitted, method, freeze', [
    ('beh2', False, 'mrci', False),
    ('water', True, 'ddci3', False),
    ('nh2', False, 'cepa0', False),
    ('beh2-casscf', True, 'acpf', False),
    ('beh2-casscf', False, 'aqcc', True),
])
def test_orbital_fields(name, fitted, method, freeze):
    _check(name, fitted, method, freeze=freeze)


@pytest.mark.parametrize('fitted', [False, True])
def test_full_cas_limit(fitted):
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mc = mcscf.CASSCF(mf.run(conv_tol=1.e-13), 2, 2).run()
    r = fic_mrci(mc, density_fit=getattr(mc, 'with_df', None))
    p = r.properties('casscf', mc=mc)
    assert np.isinf(p.orbital_gap)
    assert_allclose(p.nuclear_gradient(), mc.nuc_grad_method().kernel(), atol=1.e-9, rtol=0.)


def test_truncated_fit(monkeypatch):
    monkeypatch.setattr(df.incore, 'cholesky_eri',
                        partial(df.incore.cholesky_eri, decompose_j2c='eig', lindep=.005))
    c = example('beh2', True)
    p = c.solve('mrci').properties('rhf', mc=c.mc)
    assert p.df_info['auxiliary_rank'] == len(c.v)-1
    geo = Geometry(c, 'rhf', {'mrci': p})
    for kind, op, step in geo.directions():
        _, err = geo.check(kind, op, step)
        assert abs(err[-1, 0]) < 1.e-8, (kind, err)


def test_reference_checks():
    c = example('beh2', True)
    r = c.solve('ddci3')
    mc = c.mc
    with pytest.raises(ValueError, match='matching mc'):
        r.properties('rhf')
    with pytest.raises(ValueError, match='matching mc'):
        r.properties('casci', mc=mc)
    with pytest.raises(ValueError, match='CASSCF'):
        r.properties('casscf', mc=mc)
    with pytest.raises(ValueError, match='orbital response'):
        r.properties().nuclear_gradient()
    p = r.properties('rhf', mc=mc)
    mc.with_df = copy(mc.with_df)
    with pytest.raises(ValueError, match='same density fit|density fit changed'):
        p.nuclear_gradient()
    with pytest.raises(ValueError, match='share one fit'):
        r.properties('rhf', mc=mc)


def test_nuclear_reference():
    c = example('beh2', False)
    p = c.solve('mrci').properties('rhf', mc=c.mc)
    with pytest.raises(ValueError, match='density-fitted'):
        p.fitting_gradient_components()
    h = c.mc.get_hcore()
    c.mc.get_hcore = lambda *args: 1.1*h
    with pytest.raises(ArithmeticError, match='field-free core'):
        p.nuclear_gradient()


@pytest.mark.parametrize('name, fit, method', [
    ('beh2', False, 'ddci3'),
    ('nh2', True, 'aqcc'),
    ('water', True, 'mrci'),
])
def test_gpu(name, fit, method):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('requires CUDA')
    p = _check(name, fit, method, backend='gpu')
    assert p._xp is cp
    if fit:
        assert isinstance(p._ri.gamma, cp.ndarray)
