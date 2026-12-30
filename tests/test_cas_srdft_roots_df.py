"""Full and long-range fits and their moving metric projectors."""
import numpy as np
import pytest

from benchmarks import cas_srdft_roots as roots
from benchmarks.cas_srdft_roots_df import coarse_fit, probe
from electrolites.cas_srdft_response import response


@pytest.mark.parametrize('case,rank', [('lih-df', (60, 60)), ('ion-df', (71, 71)),
                                        ('soft-df', (60, 26)), ('coarse', (59, 29))])
def test_fit_reoptimized_multistep(case, rank):
    opts = dict(roots.CASES['lih-df'], configure=coarse_fit) if case == 'coarse' else roots.CASES[case]
    states, sums, geo, field, minimum = roots.check(opts)
    assert minimum > .999
    assert abs(geo[:, -1]).max() < 1.e-7
    assert abs(field[-1]).max() < 1.e-6
    assert abs(sums[1]).max() < 2.e-8
    for which in states:
        for r in which:
            assert r.diagnostics['density_fit']
            for name, n in zip(('full', 'long_range'), rank):
                d = r.diagnostics[name]
                assert d['auxiliary_rank'] == n
                assert d['auxiliary_gap'] > 1.e-11
                assert d['df_integral_residual'] < 1.e-8
                assert d['df_contraction_residual'] < 1.e-8
            g = r.gradient()
            assert abs(g.sum(axis=0)).max() < 1.e-9
            np.testing.assert_allclose(r.gradient([1, 0]), g[[1, 0]], atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('kind', ['ss', 'linearized'])
def test_three_center_metric_and_projector_parts(kind):
    sr = roots.solve(**roots.CASES['lih-df'], configure=coarse_fit)
    parts = probe(sr, kind=kind)
    for values in parts.values():
        assert values['rank'] < values['size']
        assert abs(values['errors'][-1]).max() < 1.e-8
        assert abs(values['derivative']).min() > .001
        assert abs(values['moving_projector']) > 1.e-7
    assert abs(parts['long_range']['moving_projector']) > 1.e-4


def test_bad_fits_and_changed_rank(monkeypatch):
    sr = roots.solve(**roots.CASES['lih-df'])
    aux = sr.mc.with_df.auxmol
    with aux.with_range_coulomb(.31):
        with pytest.raises(ValueError, match='matching range'):
            response(sr, 1, kind='ss')
    sr.mc.max_memory = 1
    with pytest.raises(MemoryError, match='exceeds max_memory'):
        response(sr, 0, kind='linearized')
    exact = roots.solve(**roots.CASES['full'])
    with pytest.raises(ValueError, match='density fitting'):
        response(exact, 1, kind='ss').df_terms()
    # A discontinuous change in either rank invalidates this finite difference.
    monkeypatch.setattr(roots, 'ranks', lambda sr, counter=iter([(60, 60), (59, 60)]): next(counter))
    with pytest.raises(ValueError, match='rank changed'):
        roots.check(roots.CASES['lih-df'])


@pytest.mark.parametrize('xc', ['srPBE', 'srPBE0'])
def test_orca_ri_energy_changes(xc):
    from benchmarks.cas_srdft_roots_ri_models import compare
    from benchmarks.cas_srdft_roots_ri_orca import contrasts

    effects = contrasts(xc)
    transformed = effects['orca']['NoRI']
    assert abs(effects['active_lr']['robust']-transformed) < .001
    assert abs(effects['active_lr']['operator']-transformed) > .1
    assert abs(effects['consistent_fit']-effects['orca']['RIJONX']) > 30.
    for mode, model, observed in compare(xc):
        assert mode in ('NoRI', 'RIJONX')
        assert len(observed) == (3 if xc == 'srPBE' else 5)
        np.testing.assert_allclose(model, observed, atol=.001, rtol=0.)
