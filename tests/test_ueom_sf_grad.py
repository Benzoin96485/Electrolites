"""Check the SF amplitude source by differentiating independent GCCSD residuals."""
from types import SimpleNamespace
import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf.cc import addons, eom_uccsd, gccsd, gccsd_lambda, uccsd

from electrolites import ueom_sf_grad as sf
from electrolites._ueom_sf_response import SpinOrbitals

# Five occupied, five virtual. Both singly and doubly excited sectors are
# present, with different dimensions and non-interleaved alpha/beta order.
NMO, NOCC = (5, 5), (3, 2)
SPIN = np.repeat([0, 1, 0, 1], [3, 2, 2, 3])
DIRECTION = np.repeat([-1, 1, 1, -1, -1, 1], [9, 4, 6, 18, 18, 6])


def _integrals(rng):
    """A spin-conserving Hamiltonian with a noncanonical Fock matrix."""
    eri = gccsd._PhysicistsERIs()
    b = rng.normal(size=(10, 10, 6)) * .03
    b += b.transpose(1, 0, 2)
    b[SPIN[:, None] != SPIN] = 0.
    v = np.einsum('pqP,rsP->pqrs', b, b)
    v = v.transpose(0, 2, 1, 3) - v.transpose(0, 2, 3, 1)
    erange = {'o': slice(None, 5), 'v': slice(5, None)}
    for name in ('oooo', 'ooov', 'oovv', 'ovvo', 'ovov', 'ovvv', 'vvvv'):
        setattr(eri, name, v[tuple(erange[k] for k in name)])
    eri.fock = np.diag(np.linspace(-1., 1., 10)) + b[:, :, 0]
    eri.mo_energy = eri.fock.diagonal()
    return eri


def _ground(vec):
    return uccsd.vector_to_amplitudes(vec, NMO, NOCC)


def _flip(vec):
    return eom_uccsd.vector_to_amplitudes_eomsf(vec, NMO, NOCC)


def _pack_ground(vec):
    return gccsd.amplitudes_to_vector(*(addons.spatial2spin(x, SPIN) for x in _ground(vec)))


def _pack_flip(vec):
    return gccsd.amplitudes_to_vector(
        *(eom_uccsd.spatial2spin_eomsf(x, SPIN) for x in _flip(vec)))


def _actions(eri):
    cc = SimpleNamespace(level_shift=0., stdout=sys.stdout, verbose=0)
    e = eri.mo_energy
    d = e[:5, None] - e[None, 5:]
    den = (d, d[:, None, :, None] + d[None, :, None, :])

    def residual(vec):
        t = gccsd.vector_to_amplitudes(vec, 10, 5)
        step = gccsd.update_amps(cc, *t, eri)
        return gccsd.amplitudes_to_vector(*(a*(b-c) for a, b, c in zip(den, step, t)))

    def homogeneous(t, bra):
        imds = gccsd_lambda.make_intermediates(cc, *t, eri)
        zero = tuple(np.zeros_like(x) for x in bra)
        step, base = (gccsd_lambda.update_lambda(cc, *t, *x, eri, imds) for x in (bra, zero))
        return tuple(a*(b-c-d) for a, b, c, d in zip(den, step, base, bra))

    return residual, homogeneous


@pytest.mark.parametrize('direction', [-1, 1])
def test_source(direction):
    """Project F''(T)[R,p] without assuming T or the dual solve converged.

    The five-point formulas below are exact for the quartic CCSD residual.
    The SF basis consists of unit vectors in PySCF's packed convention.
    """
    rng = np.random.default_rng(47)
    f, action = _actions(_integrals(rng))
    amps = rng.normal(size=54)*.03
    t = _pack_ground(amps)
    sector = np.eye(len(DIRECTION))[DIRECTION == direction]
    basis = np.asarray([_pack_flip(w) for w in sector])
    assert_allclose(basis @ basis.T, np.eye(len(basis)), atol=1e-14)
    jt = np.asarray([(8*(f(t+p)-f(t-p))-f(t+2*p)+f(t-2*p))/12 for p in basis])
    eig, right = np.linalg.eig(basis @ jt.T)
    k = np.argmin(np.where(abs(eig.imag) < 1e-12, eig.real, np.inf))
    rv = right[:, k].real @ sector
    lv = rng.normal(size=len(sector)) @ sector
    omega = float(eig[k].real)
    r, bra = _pack_flip(rv), _pack_flip(lv)
    assert_allclose(jt.T @ right[:, k].real, omega*r, atol=1e-13)

    def second(p):
        return (16*(f(t+p)+f(t-p))-30*f(t)-f(t+2*p)-f(t-2*p))/12

    ground = _ground(amps)
    space = SpinOrbitals(ground[0])
    probes = rng.normal(size=(3, len(amps)))
    expected = [bra @ (second(r+p)-second(r-p))/4 for p in map(_pack_ground, probes)]
    for scale in (1., -.37):
        x = space.amplitudes(_flip(rv*scale), ground)
        y = space.amplitudes(_flip(lv/scale))
        assert_allclose(gccsd.amplitudes_to_vector(*x), t + scale*r, atol=1e-13)
        assert_allclose(gccsd.amplitudes_to_vector(*y), bra/scale, atol=1e-13)
        b = space.source(x, y, omega, action)
        computed = probes @ uccsd.amplitudes_to_vector(*b)
        assert_allclose(computed, expected, atol=1e-12, rtol=0)
        uncorrected = space.source(x, y, 0., action)
        assert np.linalg.norm(probes @ uccsd.amplitudes_to_vector(*uncorrected)-computed) > 1e-3


@pytest.mark.parametrize('direction', [-1, 1])
def test_selection_rule(direction):
    """Check the one-evaluation density identity for arbitrary integrals."""
    rng = np.random.default_rng(779)
    eris = _integrals(rng)
    f, _ = _actions(eris)
    t, z = [_pack_ground(rng.normal(size=54)*.07) for _ in range(2)]
    r, dual = [_pack_flip((DIRECTION == direction)*rng.normal(size=61)) for _ in range(2)]

    def correlation(vec):
        return gccsd.energy(None, *gccsd.vector_to_amplitudes(vec, 10, 5), eris)

    jr = (8*(f(t+r)-f(t-r))-f(t+2*r)+f(t-2*r))/12
    target = correlation(t) + z @ f(t) + dual @ jr
    embedded = correlation(t+r) + (z+dual) @ f(t+r)
    assert_allclose(embedded, target, atol=1e-12, rtol=0)
    assert abs(dual @ jr) > .01


def test_unequal_spaces():
    rng = np.random.default_rng(1882)
    nmo = (5, 6)
    spins = np.repeat([0, 1, 0, 1], [3, 2, 2, 4])
    ground = uccsd.vector_to_amplitudes(rng.normal(size=71), nmo, NOCC)
    flip = eom_uccsd.vector_to_amplitudes_eomsf(rng.normal(size=90), nmo, NOCC)
    space = SpinOrbitals(ground[0])
    for x, t, r in zip(space.amplitudes(flip, ground), ground, flip):
        expected = addons.spatial2spin(t, spins) + eom_uccsd.spatial2spin_eomsf(r, spins)
        assert_allclose(x, expected, atol=1e-14, rtol=0)


def test_gaps():
    p = SimpleNamespace(energies=np.array([.25, .25, .250000005]), delta_ms=np.array([1, -1, 1]))
    # Exact opposite-spin degeneracy is harmless. Neighbours of the same
    # projection must be separated within the supplied root set.
    assert np.isinf(sf._gap(p, 1, 1e-7))
    assert_allclose(sf._gap(p, 0, 1e-10), 5.e-9, rtol=1e-7)
    with pytest.raises(ValueError, match='isolated'):
        sf._gap(p, 2, 1e-7)
    with pytest.raises(ValueError, match='outside'):
        sf._gap(p, 3, 1e-7)


@pytest.mark.parametrize('option', [dict(index=True), dict(index=-1), dict(index=.1),
                                  dict(gap_tol=np.nan), dict(z_tol=0.), dict(delta_ms=True),
                                  dict(delta_ms=0), dict(density_only=1)])
def test_options(option):
    with pytest.raises(ValueError):
        sf.kernel(None, **option)


def test_spin_orbitals():
    from electrolites._ueom_sf_response import _memory

    rng = np.random.default_rng(9)
    space = SpinOrbitals(_ground(np.zeros(54))[0])
    b = rng.normal(size=(2, 5, 5, 7))
    full = space.embed(b)
    assert_allclose(full[SPIN[:, None] != SPIN], 0.)
    assert_allclose(space.project(full), b)
    for kind in ('oo', 'ov', 'vv'):
        s = dict(o=slice(None, 5), v=slice(5, None))
        parts = tuple(x[slice(0, no) if kind[0] == 'o' else slice(no, None),
                        slice(0, no) if kind[1] == 'o' else slice(no, None)]
                      for x, no in zip(b, NOCC))
        assert_allclose(space.diagonal(parts, kind), full[s[kind[0]], s[kind[1]]])
    with pytest.raises(MemoryError, match='at least'):
        _memory(space, 7, 100)
    _memory(space, 7, 1000000)
    with pytest.raises(ValueError, match='degenerate'):
        sf._separated(np.array([-.5]), np.array([-1., -.5]), 'test')


def test_polarized_determinant():
    """Independent STO-3G H2 control, including fitted normal ordering.

    Both fully polarized sectors consist of a single determinant. Convert
    the exact reference Fock and fitted repulsion to a two-orbital
    Hamiltonian and evaluate this determinant without CCSD or EOM.
    """
    import json
    from pathlib import Path
    from pyscf import df, scf
    from benchmarks import ueom_sf_grad as benchmark

    path = Path(benchmark.__file__).parent / 'data' / 'ueom_sf_grad_pyscf.json'
    control = json.loads(path.read_text())['h2']
    mol = benchmark.molecule('h2')

    def determinant(geometry, potential=0.):
        mf = scf.RHF(geometry)
        h = mf.get_hcore()+potential
        mf.get_hcore = lambda *args, **kwargs: h
        mf.kernel()
        assert mf.converged
        c = mf.mo_coeff
        v = df.DF(geometry, auxbasis=df.make_auxbasis(geometry, mp2fit=True))
        eri = v.ao2mo(c, compact=False).reshape((2,)*4)
        one = c.T @ mf.get_fock() @ c - 2*eri[:, :, 0, 0] + eri[:, 0, 0, :]
        delta = one[1, 1]-one[0, 0] + eri[0, 0, 1, 1]-eri[0, 1, 1, 0]-eri[0, 0, 0, 0]
        return mf.e_tot+delta

    assert_allclose(determinant(mol), control['energy'], atol=2e-10, rtol=0)
    h, field = control['steps']
    for k in range(2):
        d = np.eye(6)[3*k+2].reshape(2, 3)
        for j, step in enumerate(benchmark.STEPS):
            geom = mol.set_geom_(mol.atom_coords()+step*h*d, unit='Bohr', inplace=False)
            assert_allclose(determinant(geom), control['displacements'][3*k+2][j],
                            atol=2e-10, rtol=0)
    op = mol.intor_symmetric('int1e_r', comp=3)[2]
    for j, step in enumerate(benchmark.STEPS):
        assert_allclose(determinant(mol, step*field*op), control['fields'][2][j],
                        atol=2e-10, rtol=0)
