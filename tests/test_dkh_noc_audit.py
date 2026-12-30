"""ORCA NOC diagnostics and independent controls for the physical operator."""
import numpy as np
import pytest

from benchmarks import dkh_noc_audit as audit
from electrolites import dkh_hfc


def test_archive():
    data = audit.archive()['records']
    assert len(data) == len(dict(audit.inputs())) == 48
    for name, (shells, _) in audit.CASES.items():
        n = len(shells)
        for order in (1, 2):
            a, b = [data[f'{name}/pc{order}_{tag}'] for tag in ('soc', 'noc')]
            assert abs(a['energy']-b['energy']) < 1.e-10
            assert abs(a['xx']-b['xx']) < 1.e-4
            for row in (a, b):
                assert np.shape(row['response']) == (n, n+1)
                assert np.isfinite(row['response']).all()
                assert row['residual'] < 1.e-12
                assert (row['dia'] == 0.) == (order == 1)
    # The first four decks duplicate the earlier zeta=6 control. Check
    # the density sign and coordinate convention using that archive.
    prior = audit.ref.archive()['records']
    for i in (1, 2):
        for route, group in [('soc', 'pmodel'), ('noc', 'nucorb')]:
            got = data[f'p1/pc{i}_{route}']['response'][0][0]
            old = prior[f'{group}/z6_{i}']['x_response_zy']
            assert abs(got/old-1.) < 1.e-9


def test_check_axial_density():
    d = np.zeros((3, 4, 4))
    d[0, 1, 2] = d[1, 2, 0] = 1.
    d -= d.swapaxes(1, 2)
    assert audit._density_block(d, 1) == [[1., 0.]]
    d[1] *= -1.
    with pytest.raises(ValueError, match='axial'):
        audit._density_block(d, 1)
    with pytest.raises(ValueError, match='axial'):
        audit._density_block(d*0., 1)


@pytest.mark.parametrize('name', audit.CASES)
def test_one_electron_inversion(name):
    row = audit.radial(audit.archive()['records'], name)
    assert row['energy'] < 1.e-10
    assert row['pc1_soc'] < 2.e-9 and row['pc1_noc'] < 2.e-9
    assert row['delta_soc'] < 1.e-8
    assert row['forward'] < 1.e-9 and row['reverse'] < 1.e-9
    assert row['dia_mhz'] < 5.1e-5
    # A single normalization works for the forward density and the
    # reverse contraction at both orders even if the DKH speed changes.
    np.testing.assert_allclose(row['alpha'], .00729735253327, atol=1.e-15, rtol=0.)
    err = row['delta_noc']
    assert err['parent'] > 1. and err['upper'] < 1.e-8
    if row['shells'] == 1:
        assert err['reversed'] < 1.e-8
    else:
        assert err['reversed'] > .5 and err['lower'] > 2.
        assert row['perpendicular'] > .17


def test_operator_and_negative_energy_sum():
    mf = audit._reference(*audit.CASES['tight2'])
    first = dkh_hfc._Model(mf.with_x2c, 1)
    np.testing.assert_allclose(audit.mirror_noc(first, 0), first.terms(0, 'charge')['noc'],
                               atol=1.e-11, rtol=0.)
    op = audit.mirror_noc(dkh_hfc._Model(mf.with_x2c), 0)
    assert np.max(abs(op.real)) == 0.
    np.testing.assert_allclose(op, op.conj().swapaxes(-1, -2), rtol=0., atol=1.e-11)
    errors = audit.rkb_control()
    assert errors['parent'] < 1.e-9
    assert min(errors[k] for k in ('reversed', 'upper', 'lower')) > .05


def test_diffuse_shell_and_molecule():
    prior = audit.ref.archive()['records']
    diffuse = audit.single_shell(prior, 'more', .8, 1.55)
    assert diffuse['upper'] < 1.e-12 and diffuse['reversed'] > 1.e-8
    assert audit.single_shell(prior, 'more', 4., 2.7) is None
    errors = audit.molecular(prior, 'tight', 'base', 'dkh22')['fresh']
    assert errors['upper'] < 1.e-11
    assert min(errors[k] for k in ('reversed', 'parent', 'lower')) > 1.e-8
