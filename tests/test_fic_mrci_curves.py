"""Independent units check, endpoint convention and fitted spectroscopic constants."""
import json

import numpy as np
import pytest

from benchmarks.fic_mrci_curves import AMU, BOHR, CM, DATA, EV, MASS, check_outputs, constants


def test_quartic_morse_expansion():
    # Through fourth order an oscillator with Morse parameters D and a
    # gives omega_e = a sqrt(2 D/mu) and omega_e x_e = a^2/(2 mu).
    d, a, mass, re = .2, 1.37, .95, .95
    r = np.linspace(.85, 1.05, 11)
    y = a*(r-re)/BOHR
    e = -1.5 + d*(y**2 - y**3 + 7*y**4/12)
    w = a*np.sqrt(2*d/(mass*AMU))
    wx = a**2/(2*mass*AMU)
    np.testing.assert_allclose(constants(r, e, mass, 4, -1.5+d),
                               (re, (d-w/2+wx/4)*EV, w*CM, wx*CM), rtol=2.e-10)
    for bad in (e[:2], np.full_like(e, np.nan)):
        with pytest.raises(ValueError):
            constants(r, bad, mass, 4, -1.5+d)
    with pytest.raises(ValueError, match='minimum'):
        constants(r, np.arange(len(r)), mass, 1, 0.)


@pytest.mark.parametrize('case', json.loads(DATA.read_text()),
                         ids=['HF-UC', 'HF-FIC', 'N2-FIC'])
def test_reconstructed_fits(case, tmp_path):
    name = case['molecule']
    r, e = np.array(case['r']), np.array(case['e'])
    assert len(e) == len(r) == 20 and r[-2:].tolist() == [4., 10.]
    mass = MASS['integer'][name]
    f4, f10 = [np.array(constants(r[:-1], e[:-1], mass, 8, e0)) for e0 in e[-2:]]
    np.testing.assert_allclose(f10-f4, (0., EV*(e[-1]-e[-2]), 0., 0.), atol=1.e-12)
    # The fit is inferred from the figures, not a published set of coefficients.
    assert np.all(np.abs(f4-case['published']) < [5.e-5, .005, .30, .13])
    if case['method'] == 'FIC-MRCI':
        with pytest.raises(FileNotFoundError):
            check_outputs(tmp_path, case)
        p = tmp_path / f'{name}-ae-{r[0]}'
        p.mkdir()
        (p/'c.out').write_text('FINAL SINGLE POINT ENERGY -1.0\nORCA TERMINATED NORMALLY')
        with pytest.raises(ValueError, match='unexpected model'):
            check_outputs(tmp_path, case)
    else:
        # The formerly stored points at 3 and 4 A were higher solutions.
        i = np.where(r == 3.)[0][0]
        assert abs(case['e_cas'][i] + 99.907544612) < 1.e-8
        assert abs(e[i] + 100.136180185) < 1.e-8
    if name == 'N2':
        degree9 = constants(r[:-1], e[:-1], mass, 9, e[-2])
        assert 62. < f4[2]-degree9[2] < 64.
