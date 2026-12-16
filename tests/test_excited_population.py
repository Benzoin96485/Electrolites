"""UPop comparisons, explicit CIS wave functions and density identities."""
import copy

import numpy as np
import pytest
from pyscf import fci, gto, scf
from pyscf.ci import cisd

from benchmarks.excited_population import CASES, errors, reference
from electrolites import excited_population as ep


@pytest.mark.parametrize('name', CASES)
def test_orca_upop(name):
    ref = CASES[name]
    td = reference(name)
    out = ep.analyze(td, ref['state'])
    err = errors(name, td, out)
    assert out['backend'] == 'cpu' and out['density'] == 'unrelaxed'
    if name.startswith('pbe-'):
        assert max(err.values()) < 2e-5, err
    else:
        assert err['scf'] < 2e-8 and err['excitation'] < 2e-7, err
        assert err['charges'] < 7e-6 and err['spin'] < 2e-6, err
    if 'TDA true' in ref['input']:
        assert abs(out['weight']-1.) < 1e-12
    else:
        assert out['weight'] > 1.001
    for method in ('mulliken', 'lowdin'):
        p = out[method]
        assert abs(p['charges'].sum()-td.mol.charge) < 1e-10
        assert abs(p['spin'].sum()-td.mol.spin) < 1e-10
        for key in ('transition', 'transition_spin', 'delta_charges', 'delta_spin'):
            assert abs(p[key].sum()) < 1e-10
        for key in ('attachment', 'detachment'):
            assert abs(p[key].sum()-out['weight']) < 1e-10


@pytest.fixture
def water():
    mol = gto.M(atom='O 0 0 0; H 0 .77 .57; H 0 -.77 .57', basis='sto3g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-12)


def test_tda_against_explicit_determinants(water):
    td = water.TDA().run(nstates=3)
    c = water.mo_coeff
    for state, (x, _) in enumerate(td.xy, 1):
        no, nv = x.shape
        vec = cisd.amplitudes_to_cisdvec(0., x, np.zeros((no, no, nv, nv)))
        ci = cisd.to_fcivec(vec, no+nv, td.mol.nelec)
        assert abs(np.linalg.norm(ci)-1.) < 1e-12
        gamma = np.asarray(fci.direct_spin1.make_rdm1s(ci, no+nv, td.mol.nelec))
        np.testing.assert_allclose(ep.densities(td, state)['unrelaxed'], c @ gamma @ c.T,
                                   atol=1e-12, rtol=0)


@pytest.mark.parametrize('name', ['tdhf-nh2', 'tda-water'])
def test_partition_and_transition(name):
    from electrolites import stockholder
    td = reference(name)
    d = ep.densities(td)
    r = td.mol.intor_symmetric('int1e_r', comp=3)
    # The full PySCF multipole helper in some releases omits frozen masks.
    # Compare its unmasked contraction by embedding the active amplitudes.
    unfrozen = copy.copy(td)
    unfrozen.frozen = None
    ncore = td.frozen

    def embed(a):
        if isinstance(a, (list, tuple)):
            return tuple(embed(x) for x in a)
        return a if np.isscalar(a) else np.pad(a, ((ncore, 0), (0, 0)))

    unfrozen.xy = [embed(td.xy[0])]
    moment = np.einsum('pq,xpq->x', d['transition'].sum(axis=0), r)
    np.testing.assert_allclose(moment, unfrozen.transition_dipole()[0], atol=1e-10, rtol=0)
    p = ep.analyze(td, methods='hirshfeld', level=2, block_size=1021)['hirshfeld']
    assert p['proatoms'] == 'orca7'
    for key, pref in [('ground', 'ground_'), ('unrelaxed', '')]:
        ref = stockholder.hirshfeld(td._scf, d[key], level=2, moments=False)
        for k in ('charges', 'spin'):
            np.testing.assert_allclose(p[pref+k], ref[k], atol=1e-10, rtol=0)
    np.testing.assert_allclose(p['charges']-p['ground_charges'], p['delta_charges'], atol=1e-12)
    assert abs(p['attachment'].sum()-d['weight']) < 2e-5
    assert abs(p['detachment'].sum()-d['weight']) < 2e-5


def test_triplet_and_phase(water):
    td = water.TDHF().set(singlet=False, nstates=2).run()
    # The first root has vanishing atomic transition populations by symmetry.
    p = ep.analyze(td, 2)['lowdin']
    assert np.linalg.norm(p['transition_spin']) > .1
    assert not p['transition'].any() and not p['spin'].any()
    td.xy = [(-x, -y) for x, y in td.xy]
    q = ep.analyze(td, 2)['lowdin']
    for key in p:
        sign = -1 if key.startswith('transition') else 1
        np.testing.assert_allclose(q[key], sign*p[key], atol=1e-12)


def test_invalid_inputs(water):
    td = water.TDA()
    with pytest.raises(ValueError, match='compute'):
        ep.analyze(td)
    td.run(nstates=2)
    for state in (0, True, 1.5, 3):
        with pytest.raises(ValueError):
            ep.densities(td, state)
    for kw in [dict(methods='mbis'), dict(methods=()), dict(block_size=0)]:
        with pytest.raises(ValueError):
            ep.analyze(td, **kw)
    x, y = td.xy[0]
    for bad, exc in [(x*2, ValueError), (x.astype(complex), NotImplementedError),
                     (x[:1], ValueError)]:
        td.xy[0] = (bad, y)
        with pytest.raises(exc):
            ep.analyze(td)
    td.converged = [False, True]
    with pytest.raises(ValueError, match='converge'):
        ep.analyze(td)
