"""Replay small native observables without a local ORCA installation."""
from hashlib import sha256
import json

import numpy as np
import pytest

from benchmarks import oodh, oodh_orca as native

ARCHIVE = json.loads(native.DATA.read_text())


def test_native_decks_and_energy_derivatives():
    a = ARCHIVE['atoms']
    native.audit(a)
    aligned = ARCHIVE['aligned']
    assert len(aligned) == 15
    for key, text in native.aligned_inputs():
        label = key.removeprefix('precise-').removesuffix('-gr')
        assert aligned[label]['sha256'] == sha256(text.encode()).hexdigest()
        assert np.isfinite(aligned[label]['energy'])
    for name in ('water', 'nh2'):
        for tag in ('a', 'v', 'm', 't'):
            row = a[name+'-'+tag]
            assert abs(native.slopes(row)[2]-row['gradient'][1][2]) < 9.e-7
        for new, old in [('o', 'd'), ('i', 'k')]:
            x, y = [a[name+'-'+t] for t in (new, old)]
            # The two RIJK implementations have almost the same energy
            # derivative but different analytic gradients.
            assert abs(native.slopes(x)[2]-native.slopes(y)[2]) < 4.e-8
            assert abs(x['gradient'][1][2]-y['gradient'][1][2]) > 1.3e-5
    for tag in ('a', 'm', 'j', 'd'):
        x, y = [a['water-'+k+tag] for k in ('', 'u')]
        np.testing.assert_allclose(x['gradient'], y['gradient'], rtol=0., atol=3.e-9)
    assert abs(a['water-o']['energies'][0]-a['water-uo']['energies'][0]) > 2.e-8


def test_native_oxygen_curve():
    inputs = list(native.oxygen_inputs())
    curves = ARCHIVE['oxygen']
    assert len(inputs) == 20 and set(curves) == {key for key, _, _ in inputs}
    exact, rounded = [native.oxygen_curve(curves, tag) for tag in ('s', 'r')]
    assert abs(exact['initial']['angstrom']-1.104) < .0005
    assert abs(exact['optimized']['angstrom']-1.106) < .0005
    assert abs(exact['initial']['wavenumber']-2017.) < .5
    assert 2.7 < exact['optimized']['wavenumber']-1988. < 3.
    assert .9 < rounded['optimized']['wavenumber']-exact['optimized']['wavenumber'] < 1.1
    with pytest.raises(ValueError, match='distinct'):
        oodh.fit_curve([dict(distance=1.)]*5)
    with pytest.raises(ValueError, match='interior'):
        oodh.fit_curve([dict(distance=d, initial=d, optimized=d) for d in range(5)])


@pytest.mark.parametrize('name,tag', [('water', 'o'), ('nh2', 'd')])
def test_same_definition_at_convergence(name, tag):
    """Solve independently with rounded weights and the shared orbital basis."""
    x = oodh.molecule(name, 3, jkfit=oodh.JK, rounded=True)
    z = ARCHIVE['atoms']
    baseline, optimized = (z[name+'-'+t]['energies'][0] for t in ['j', tag])
    # Compare variational lowering without the absolute grid offset.
    assert abs((x['initial']-x['optimized'])-(baseline-optimized)) < 4.e-8
    assert abs(x['gradient'][1][2]-native.slopes(z[name+'-'+tag])[2]) < 1.3e-6
    for other in ('j', 'o', 'd'):
        ref = ARCHIVE['aligned'][name+'-'+other]['energy']
        assert abs(x['initial' if other == 'j' else 'optimized']-ref) < 8.e-8
