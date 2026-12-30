"""State-specific DF-ct-MC-PDFT energies and molecular derivatives."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df

from benchmarks import ct_mcpdft_df as bench
from benchmarks import ct_mcpdft_ri_orca as orca
from benchmarks.ct_mcpdft_ri_models import optimize_reference
from electrolites.ct_mcpdft import energy
from electrolites.ct_mcpdft_grad import response


@pytest.mark.parametrize('name,model,state,cutoff', [
    ('sa', 'pbe', 1, None),
    ('unequal', 'pbe0', 1, .01),
    ('beh', 'ex', 0, None),
    ('triplet', 'sf', 0, None),
    ('h4', 'lda', 0, None),
])
def test_fitted_displacements_and_fields(name, model, state, cutoff):
    case = dict(bench.CASES[name], auxbasis='weigend', metric_cutoff=cutoff)
    options = dict(bench.MODELS[model], state=state)
    r, g, errors, dg, dm, match = bench.scan(case, options)
    assert max(abs(x) for x in errors.values()) < 1.e-10
    assert abs(dg[0, -1]) < 1.e-7 and abs(dm[-1]) < 5.e-7
    assert match > .999
    info = r.diagnostics
    assert info['auxiliary_size'] - info['auxiliary_rank'] == int(cutoff is not None)
    assert info['df_integral_residual'] < 1.e-10
    assert info['df_contraction_residual'] < 1.e-10
    for term in r.df_terms([1]).values():
        assert abs(term).max() > 1.e-4
    assert_allclose(g.sum(axis=0), 0., atol=1.e-9, rtol=0.)
    assert_allclose(r.gradient([1, 0]), g[[1, 0]], atol=1.e-10, rtol=0.)
    shift = np.array([.3, -.7, 1.2])
    assert_allclose(r.dipole(shift)-r.dipole(), -r.mol.charge*shift, atol=1.e-10, rtol=0.)


def test_active_mo_rotations_and_factor_blocks(monkeypatch):
    from pyscf.fci.addons import transform_ci_for_orbital_rotation

    mc = bench.reference(**bench.CASES['sa'], auxbasis='weigend')
    kw = dict(functional='ctPBE0', hybrid='exchange', grids=bench.mesh(mc.mol, 1, build=True),
              density_fit=mc.with_df, state=1)
    e = energy(mc, **kw)
    r = response(mc, **kw)
    u = np.array([[.6, .8], [.8, -.6]])
    mc.mo_coeff[:, 1:3] = mc.mo_coeff[:, 1:3] @ u
    mc.ci = [-transform_ci_for_orbital_rotation(ci, mc.ncas, mc.nelecas, u) for ci in mc.ci]
    loop = mc.with_df.loop
    with monkeypatch.context() as patch:
        patch.setattr(mc.with_df, 'loop', lambda **kw: loop(blksize=7))
        other = energy(mc, **kw)
    for k in e:
        assert abs(e[k]-other[k]) < 1.e-11
    rot = response(mc, **kw)
    assert_allclose(rot.make_rdm1(True), r.make_rdm1(True), atol=1.e-9, rtol=0.)
    assert_allclose(rot.gradient(), r.gradient(), atol=1.e-9, rtol=0.)


def test_reference_fit_and_guards():
    mc = bench.reference(**bench.CASES['sa'], auxbasis='def2-universal-jkfit')
    _, e, _, _ = optimize_reference(mc, (1, 1, 1))
    assert_allclose(e, mc.e_states, atol=2.e-10, rtol=0.)
    with pytest.raises(ValueError, match='device'):
        energy(mc, device='bad')
    with pytest.raises(NotImplementedError, match='density_fit'):
        response(mc)
    for fn in [energy, response]:
        with pytest.raises(ValueError, match='density_fit'):
            fn(mc, density_fit=df.DF(mc.mol, 'weigend'))


def test_orca_mixed_integral_controls():
    records = orca.load()
    assert all(records[name]['error'] == orca.REJECTION for name in ('ctLDA', 'ctPBE', 'ctPBE0'))
    rows = list(orca.compare())
    assert len(rows) == 3
    assert max(abs(x[1]) for x in rows) < 1.e-9
    # The final ctPBE residual depends on the root, but hardly changes
    # across these three assignments of the two-electron integrals.
    residuals = np.array([r[2] for r in rows])
    assert abs(residuals).max() < 6.e-6
    assert np.max(np.ptp(residuals, axis=0)) < 1.e-8
