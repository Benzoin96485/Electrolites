"""Independent, fully Cartesian checks of electric multipole Kramers-Heisenberg maps."""
import numpy as np
import pytest
from pyscf.data.nist import ALPHA, HARTREE2EV
from pyscf.dft.LebedevGrid import MakeAngularGrid

from electrolites import cas_xray as cx

X = np.array([408.1, 408.5])
Y = np.array([3.2, 6.7, 430.])
GAMMA = np.array([.3, .3, .2, .5])
WIDTH = np.array([.08, .17])
IN = np.array([0., 0., 1.])
OUT = np.array([.8, 0., .6])
PLUS = np.array([1., 1j, 0.])/np.sqrt(2.)
MINUS = np.array([.6, -1j, -.8])/np.sqrt(2.)


@pytest.fixture(scope='module')
def result():
    rng = np.random.default_rng(210)
    e = np.array([0., .01, .13, .25, 15., 15., 15.01, 15.1])

    def hermitian(*shape):
        m = rng.normal(size=shape)+1j*rng.normal(size=shape)
        return .5*(m+m.swapaxes(-1, -2).conj())

    q = hermitian(3, 3, len(e), len(e))
    return dict(energies=e, populations=np.array([.7, .3]), intermediate=np.arange(4, 8),
                inelastic=np.arange(2, 4), dipoles=hermitian(3, len(e), len(e)),
                quadrupoles=.5*(q+q.swapaxes(0, 1)), backend='cpu')


def _axes():
    """Use a Lebedev sphere for the beam direction and independent axial twists."""
    for *n, w in MakeAngularGrid(38):  # exact through degree nine
        u = np.cross(np.eye(3)[np.argmin(np.abs(n))], n)
        u /= np.linalg.norm(u)
        yield w, np.array(n), u, np.cross(n, u)


def _geometry(kind):
    """Explicit list of directions, incoming/outgoing mode pairs and weights."""
    if kind == 'integral':
        for a, n, u, v in _axes():
            for b, m, x, y in _axes():
                for p in (u, v):
                    for t in (x, y):
                        yield 2*np.pi*a*b, n, m, p, t
    elif kind == 'powder':
        for w, axis, u, v in _axes():
            for theta in 2*np.pi*np.arange(10)/10:
                x = u*np.cos(theta)+v*np.sin(theta)
                r = np.vstack([x, np.cross(axis, x), axis])
                yield w/10, IN @ r, OUT @ r, PLUS @ r, MINUS @ r
    else:
        yield 1., IN, OUT, PLUS, MINUS


def _reference(r, kind, operators, emission=False, matrix=None, state=False):
    """Sum complex amplitudes on the full photon grid without rank projections."""
    w, ni, no, ei, eo = (np.asarray(t) for t in zip(*_geometry(kind)))
    v, e = r['intermediate'], r['energies']

    def vertex(op, bra, ket, pol, n, freq):
        m = np.zeros((len(w), len(v)), dtype=complex)
        if 'E1' in op:
            m += pol @ r['dipoles'][:, bra, ket]
        if 'E2' in op:
            q = r['quadrupoles'][:, :, bra, ket]
            m += .5j*ALPHA*freq*np.einsum('gi,gj,ijm->gm', pol, n, q)
        return m

    if isinstance(operators, str):
        operators = (operators, operators)
    total = np.zeros((len(X), len(Y)))
    direct = total.copy()
    for row, x in enumerate(X/HARTREE2EV):
        for col, y in enumerate(Y/HARTREE2EV):
            z = y if emission else max(0., x-y)
            for i, pi in enumerate(r['populations']):
                a = vertex(operators[0], v, i, ei, ni, x)
                pole = e[v]-e[i]-x
                g = np.diag(GAMMA) if matrix is None else matrix
                green = np.linalg.inv(np.diag(pole)-.5j*g/HARTREE2EV)
                for f, width in zip(r['inelastic'], WIDTH/HARTREE2EV):
                    b = vertex(operators[1], f, v, eo.conj(), no, -z)
                    profile = width/((e[f]-e[i]-x+z)**2+(.5*width)**2)
                    factor = pi*profile*ALPHA**4*x*z**3
                    path = (b @ green)*a
                    total[row, col] += factor*np.sum(w*abs(path.sum(axis=1))**2)
                    if not state:
                        path = np.column_stack([path[:, 0]+path[:, 1], path[:, 2:]])
                    direct[row, col] += factor*np.sum(w[:, None]*abs(path)**2)
    return total, direct


def _map(r, kind, operators, emission=False, **kwargs):
    opts = {}
    if kind != 'integral':
        opts = dict(directions=(IN, OUT), polarization=(PLUS, MINUS), powder=kind == 'powder')
    opts['emission_ev' if emission else 'loss_ev'] = Y
    return cx.rixs(r, X, operators=operators, gamma_ev=kwargs.pop('gamma_ev', GAMMA),
                   fwhm_ev=WIDTH, block_size=1, **opts, **kwargs)


@pytest.mark.parametrize('kind', ['fixed', 'integral', 'powder'])
@pytest.mark.parametrize('operators', ['E2', ('E2', 'E1'), ('E1', 'E2'), 'E1+E2'])
def test_cartesian_sum(result, kind, operators):
    actual = _map(result, kind, operators)
    total, direct = _reference(result, kind, operators)
    for key, want in (('total', total), ('direct', direct), ('interference', total-direct)):
        np.testing.assert_allclose(actual[key], want, rtol=1.e-11, atol=1.e-14*total.max())


def test_emission_grid_and_state_resolved_background(result):
    # Same total at shared photon pairs. The resolved background changes.
    actual = _map(result, 'powder', 'E1+E2', True, direct='state')
    total, direct = _reference(result, 'powder', 'E1+E2', True, state=True)
    np.testing.assert_allclose(actual['total'], total, rtol=1.e-11)
    np.testing.assert_allclose(actual['direct'], direct, rtol=1.e-11)
    out = cx.rixs(result, X[:1], X[0]-Y, gamma_ev=GAMMA, fwhm_ev=WIDTH,
                  operators='E1+E2', directions=(IN, OUT), polarization=(PLUS, MINUS),
                  powder=True)
    np.testing.assert_allclose(out['total'][0], total[0], rtol=1.e-11)
    _, grouped = _reference(result, 'powder', 'E1+E2', True, state=False)
    np.testing.assert_allclose(out['direct'][0], grouped[0], rtol=1.e-11)
    assert not np.allclose(grouped[0], direct[0])


def test_noncommuting_widths_against_inverse(result):
    rng = np.random.default_rng(3)
    u, _ = np.linalg.qr(rng.normal(size=(4, 4))+1j*rng.normal(size=(4, 4)))
    op = np.zeros((2, 8, 8), dtype=complex)
    projector = u[:, :2] @ u[:, :2].conj().T
    op[0, 4:, 4:] = projector
    op[1, 4:, 4:] = np.eye(4)
    r = dict(result, hole_operators=op, vectors=np.eye(8), core_level={'levels': ['L2', 'L3']})
    matrix = .3*np.eye(4)+.5*projector
    out = _map(r, 'fixed', 'E1+E2', gamma_ev={'L2': .8, 'L3': .3}, mix_widths=True)
    total, _ = _reference(r, 'fixed', 'E1+E2', matrix=matrix)
    np.testing.assert_allclose(out['total'], total, rtol=1.e-10, atol=1.e-16)


def test_channel_sums_and_e1_compatibility(result):
    opts = dict(gamma_ev=GAMMA, fwhm_ev=WIDTH, polarization=(PLUS, MINUS))
    e1 = cx.rixs(result, X, Y, **opts)
    fixed = cx.rixs(result, X, Y, directions=(IN, OUT), **opts)
    np.testing.assert_allclose(e1['total'], fixed['total'], rtol=1.e-12)
    opts.update(operators='E1+E2', directions=(IN, OUT))
    opts.pop('polarization')
    for powder in (True, False):
        full = cx.rixs(result, X, Y, powder=powder, **opts)
        modes = [cx.rixs(result, X, Y, polarization=(p, q), powder=powder, **opts)
                 for p in (PLUS, PLUS.conj()) for q in (MINUS, MINUS.conj())]
        for key in ('total', 'direct'):
            np.testing.assert_allclose(full[key], .5*sum(mode[key] for mode in modes),
                                       rtol=1.e-12)
        selected = cx.rixs(result, X, Y, polarization=(PLUS, None), powder=powder, **opts)
        np.testing.assert_allclose(selected['total'], modes[0]['total']+modes[1]['total'],
                                   rtol=1.e-12)


@pytest.mark.parametrize('change,match', [
    (dict(operators='E3'), 'operators'), (dict(operators=('E1',)), 'operators'),
    (dict(operators='E2', polarization=(PLUS, MINUS)), 'directions'),
    (dict(powder=True), 'directions'), (dict(powder='no'), 'powder'),
    (dict(directions=(IN, IN), polarization=(PLUS, IN)), 'transverse'),
    (dict(directions=(IN,)), 'direction'), (dict(directions=(IN, -3*OUT)), 'unit')])
def test_invalid_geometry(result, change, match):
    with pytest.raises(ValueError, match=match):
        cx.rixs(result, X, Y, gamma_ev=.4, fwhm_ev=.2, **change)


def test_no_quadrupoles(result):
    with pytest.raises(ValueError, match='quadrupole=True'):
        cx.rixs({k: v for k, v in result.items() if k != 'quadrupoles'}, X, Y,
                operators=('E1', 'E2'), gamma_ev=.4, fwhm_ev=.2)


@pytest.mark.parametrize('kind', ['fixed', 'integral', 'powder'])
def test_rephasing_and_unitary_degenerate_subspace(result, kind):
    """Coherent sums are invariant under arbitrary complex intermediate bases."""
    rng = np.random.default_rng(4321)
    transform = np.diag(np.exp(2j*np.pi*rng.uniform(size=8)))
    transform[4:6, 4:6], _ = np.linalg.qr(rng.normal(size=(2, 2))+1j*rng.normal(size=(2, 2)))
    rotated = dict(result)
    for key in ('dipoles', 'quadrupoles'):
        rotated[key] = transform.conj().T @ result[key] @ transform
    a = _map(result, kind, 'E1+E2')
    b = _map(rotated, kind, 'E1+E2')
    for key in ('total', 'direct', 'interference'):
        np.testing.assert_allclose(a[key], b[key], rtol=1.e-12)
