"""OLS consistency of the printed 57Fe regressions and omissions."""
from fractions import Fraction
import json

import numpy as np
import pytest

from benchmarks import mossbauer_loo as loo


def test_exact_rounding_bounds():
    assert loo._radius('0') == Fraction(1, 2)
    assert loo._radius('0.9') == Fraction(1, 20)
    assert loo._radius('0.90') == Fraction(1, 200)
    # x*(y-x) on [-1, 2] x [0, 1] has an interior maximum at x=1/2.
    assert loo._term((-1, 2), (0, 1), 0, Fraction(1), 0, 1) == (-4, Fraction(1, 4))
    assert loo._term((-1, 2), (0, 1), None, 1, 0, 1) == (-2, 2)


@pytest.mark.parametrize('moment', [False, True])
def test_simulated_roundoff(moment):
    rng = np.random.default_rng(5910)
    for _ in range(10):
        x = rng.uniform(2., 8., 12)
        y = -.34*x + 1.9 + rng.normal(scale=.1, size=len(x))
        names = list(range(len(x)))
        rows = {i: (f'{x[i]+11580:.2f}', f'{y[i]:.2f}') for i in names}
        fits = {}
        for i in (None, 0, 4):
            keep = [j for j in names if j != i]
            design = np.column_stack((x[keep], np.ones(len(keep))))
            a, b = np.linalg.lstsq(design, y[keep], rcond=None)[0]
            fit = (f'{a:.3f}', f'{b:.3f}')
            test = loo.check(rows, {i: fit}, 11580, moment=moment)
            assert test['lower'] <= 0 <= test['upper'] and not test['excluded']
            if i is not None:
                fits[i] = fit
        pair = loo.check(rows, fits, 11580, moment=moment)
        assert not pair['excluded']
        # A coefficient change far larger than the print precision is detectable.
        fits[0] = ('0.500', fits[0][1])
        bad = loo.check(rows, fits, 11580, moment=moment)
        assert bad['excluded']
        opposite = loo.check(rows, dict(reversed(fits.items())), 11580, moment=moment)
        assert opposite['lower'] == -bad['upper'] and opposite['upper'] == -bad['lower']


def test_refuse_ambiguous_omissions():
    data = {'A': ('1.1', '1'), 'B': ('1.4', '2')}
    for sample in ({}, {'A': ('1', '2')}, {'C': ('1', '2')},
                   {None: ('1', '2'), 'A': ('1', '2')}):
        with pytest.raises(ValueError):
            loo.check(data, sample, 0)


def test_supplement_diagnostics():
    archive = json.loads(loo.DATA.read_text())
    rows = archive['tests']
    assert len(rows) == 39
    excluded = [k for k, r in rows.items() if any(t['excluded'] for t in r.values())]
    assert [sum(k.startswith(p) for k in excluded) for p in ('S58', 'S59', 'S60')] == [4, 0, 9]
    assert sum(k.endswith('fe3poro2 fe4mac') for k in excluded) == 5
    assert rows['S58 BP86 CP(PPP) DEF2-TZVPP']['mean']['lower'] > 4.83
    assert rows['S60 B3LYP5 CP(PPP) TZVP fe3poro2 fe4mac']['moment']['upper'] < -.0023
    assert sorted(archive['compatible_fe4'].values()) == [[], []] + [['fe4poro']]*3

