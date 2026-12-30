"""Independent Watson reductions and finite-J operator controls."""
from itertools import combinations_with_replacement
import json

import numpy as np
import pytest

from benchmarks.rotor_distortion import ARCHIVE, decode
from electrolites import rotor_distortion as rd

DATA = json.loads(ARCHIVE.read_text())['cases']


def _terms(seed=695):
    # Positive harmonic frequencies and a completely general, low-symmetry
    # symmetric inertia response, including every mixed operator.
    rng = np.random.default_rng(seed)
    g = rng.normal(size=(6, 3, 3))
    g += g.swapaxes(1, 2)
    return dict(rotational=np.array([.9, .44, .16]),
                tau=-2.e-6*np.einsum('iab,icd->abcd', g, g))


def _check_classical(terms, fitted):
    # Match coefficients of a commuting quartic polynomial after eliminating
    # the J_x J_y J_z generator, independent of any matrix construction.
    x, y, z = {'Ir': (1, 2, 0), 'IIr': (2, 0, 1), 'IIIr': (0, 1, 2)}[
        fitted['representation']]
    bx, by, bz = terms['rotational'][[x, y, z]]
    sigma = (2*bz-bx-by)/(bx-by)
    t = terms['tau']
    xx, yy, zz = (t[i, i, i, i] for i in (x, y, z))
    xy, xz, yz = (t[i, i, j, j]+2*t[i, j, i, j] for i, j in ((x, y), (x, z), (y, z)))
    dj = -(3*(xx+yy)+2*xy)/32
    djk = -2*dj-(xz+yz)/4
    dk = dj+(xz+yz-zz)/4
    delta = (yy-xx)/16
    r5, r6 = (yy-xx+2*(xz-yz))/32, (xx+yy-2*xy)/64
    if fitted['reduction'] == 'A':
        target = dict(Delta_J=dj-2*r6, Delta_JK=djk+12*r6, Delta_K=dk-10*r6,
                      delta_J=delta, delta_K=-2*r5-4*sigma*r6)
        generator = -8*r6/(bx-by)
    else:
        target = dict(D_J=dj+r5/sigma, D_JK=djk-6*r5/sigma, D_K=dk+5*r5/sigma,
                      d1=-delta, d2=r6+r5/(2*sigma))
        generator = 4*r5/(2*bz-bx-by)
    assert fitted['quartic'].keys() == target.keys()
    scale = abs(t).max()
    for name, value in target.items():
        assert fitted['quartic'][name] == pytest.approx(value, rel=1.e-11, abs=1.e-12*scale)
    assert fitted['generator'][7] == pytest.approx(generator, rel=1.e-10, abs=1.e-16)


def _body(j):
    # Right-handed body frame with K increasing down the rows.
    k = np.arange(-j, j+1, dtype=float)
    a = np.diag(k)
    b = np.diag(np.sqrt((j-k[:-1])*(j+k[:-1]+1))/2, 1)
    b = b+b.T
    c = 1j*(a @ b-b @ a)
    return a, b, c


def _contact(coeff, j):
    axes = _body(j)
    gen = sum(val*axis for val, axis in zip(coeff[:3], axes, strict=True))
    for val, (x, y, z) in zip(coeff[3:], combinations_with_replacement(axes, 3), strict=True):
        gen += val/6*(x @ (y @ z+z @ y)+y @ (z @ x+x @ z)+z @ (x @ y+y @ x))
    return gen


def test_cyclic_reordering_identity():
    # Independent non-commuting reduction of off-diagonal inertia terms,
    # Eq. (91) of Piccardo et al. The full operator also includes a
    # later unitary contact transformation.
    for j in (1, 2, 5, 8):
        axes = _body(j)
        for k in range(3):
            x, y, z = axes[k:]+axes[:k]
            sym = x @ y+y @ x
            xx, yy, zz = x @ x, y @ y, z @ z
            shift = sym @ sym-2*(xx @ yy+yy @ xx)
            np.testing.assert_allclose(shift, 3*zz-2*xx-2*yy, atol=3.e-12)


@pytest.mark.parametrize('choice', ['A', 'S'])
@pytest.mark.parametrize('order', ['Ir', 'IIr', 'IIIr'])
def test_general_operator_identity(choice, order):
    raw = _terms()
    fit = rd.watson(raw, choice, representation=order)
    _check_classical(raw, fit)
    np.testing.assert_allclose(fit['effective'], raw['rotational']+fit['shift'])
    assert fit['condition'] < 1.e4 and fit['residual'] < 1.e-11
    assert np.count_nonzero(abs(fit['generator']) > 1.e-12) == 13
    for j in (0, 4, 5, np.uint32(7)):
        h, v = rd.block(raw, j)
        h2, v2 = rd.block(fit, j)
        np.testing.assert_allclose(h, h2)
        g = _contact(fit['generator'], int(j))
        np.testing.assert_allclose(v-v2, 1j*(g @ h-h @ g), rtol=1.e-10, atol=1.e-15)
        # Diagonal first-order corrections in the unperturbed rotor basis.
        _, u = np.linalg.eigh(h)
        diagonal = np.diag(u.conj().T @ (v-v2) @ u)
        np.testing.assert_allclose(diagonal, 0., atol=1.e-15)
        if j == 4:
            # Diagonalising the sum introduces contributions beyond first
            # order. Halving the quartic scale should remove three quarters.
            def error(scale):
                return abs(np.linalg.eigvalsh(h+scale*v)-np.linalg.eigvalsh(h+scale*v2)).max()
            assert error(1.)/error(.5) == pytest.approx(4., rel=.05)


@pytest.mark.parametrize('name', ['h2o', 'nh2', 'h2co'])
def test_projected_force_field(name):
    terms = rd.from_hessian(*decode(DATA[name]))
    for choice in 'AS':
        fit = rd.watson(terms, choice)
        _check_classical(terms, fit)
        assert fit['residual'] < 1.e-11


def test_ill_conditioned_and_invalid_choices():
    raw = _terms()
    with pytest.raises(ValueError, match='reduction'):
        rd.watson(raw, 'B')
    with pytest.raises(ValueError, match='representation'):
        rd.watson(raw, representation='III')
    with pytest.raises(ValueError, match='asymmetric'):
        rd.watson(rd.from_hessian(*decode(DATA['hcn'])))
    for choice in 'AS':
        for b in ([3., 3., 1.], [3., 1.+1.e-9, 1.], [1.]*3):
            with pytest.raises(ValueError, match='asymmetric'):
                rd.watson(dict(raw, rotational=b), choice)
    # II^r puts z on the middle axis. The S convention has no unique
    # solution when 2 B_z = B_x + B_y despite distinct moments.
    mid = dict(raw, rotational=[3., 2., 1.])
    assert rd.watson(mid, 'A', representation='IIr')['residual'] < 1.e-10
    with pytest.raises(ValueError, match='conditioned|singular'):
        rd.watson(mid, 'S', representation='IIr')
    zero = rd.watson(dict(raw, tau=np.zeros((3,)*4)))
    assert zero['residual'] == 0. and not any(zero['quartic'].values())


def _supplement():
    import gzip

    from benchmarks.watson import CONTROL

    return json.loads(gzip.decompress(CONTROL.read_bytes()))['cases']


def test_native_diagnostic_and_cyclic_control():
    from benchmarks.watson import diagnose

    for name, row in (DATA | _supplement()).items():
        if name == 'hcn':
            continue
        result = diagnose(row)
        # sigma is printed with seven significant figures.
        half_step = .5*10.**(np.floor(np.log10(abs(row['sigma'])))-6)
        assert abs(result['alternative']-row['sigma']) <= half_step
        assert abs(result['corrected']-row['sigma']) > half_step
        assert result['coefficient_error'] < 5.1e-9
        assert result['diagonal'] < 2.e-8
    # The three nonzero cross derivatives distinguish the candidate
    # substitution from simply setting the middle-axis correction to zero.
    row = _supplement()['ch2d2']
    t = np.array(row['tau_cm']).reshape((3,)*4)
    assert min(abs(t[i, j, i, j]) for i, j in ((1, 2), (0, 2), (0, 1))) > 3.e-5


def test_native_rotated_water_control():
    original, rotated = DATA['h2o'], _supplement()['h2o_rot']
    for key in ('sigma', 'B_e', 'B_0', 'fundamentals', 'tau_cm', 'a_cm', 's_cm'):
        assert original[key] == rotated[key]


@pytest.mark.parametrize('name', ['nh2d', 'nhclf', 'ch2clf'])
def test_native_orientation_pair(name):
    from benchmarks.watson import _raw, diagnose

    data = _supplement()
    left, right = (data[name+k] for k in ('_com', '_aligned'))
    basis, labels, raw = _raw(left)
    basis2, labels2, aligned = _raw(right)
    assert (basis, labels) == (basis2, labels2)
    assert left['B_e'] == right['B_e']
    np.testing.assert_equal(decode(left)[1], decode(right)[1])
    # Same signed geometry up to a proper rotation, tested from the
    # literal input decks independently of any printed tensor.
    u, _, vh = np.linalg.svd(raw.T @ aligned)
    rot = u @ vh
    assert np.linalg.det(rot) > 0
    np.testing.assert_allclose(raw @ rot, aligned, atol=2.e-12, rtol=0.)
    a, b = map(diagnose, (left, right))
    assert a['frame'][0] > .2 and a['frame'][1] < 1.e-8
    assert a['off'] > .5 and b['off'] < 3.e-8
    assert a['tau'] > 4.e-5 and a['diagonal'] < 6.e-10
    assert b['tau'] < 1.3e-9
    # The correct principal-axis result is independent of this rotation.
    assert a['A'] == pytest.approx(b['A'], rel=2.e-6, abs=1.e-12)
    assert abs(left['a_cm']['DelK']-right['a_cm']['DelK']) > 1.e-5
    assert abs(a['A']-right['a_cm']['DelK']) < 2.e-9
