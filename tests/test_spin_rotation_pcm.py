"""Nuclear spin-rotation and rotational g tensors in a co-rotating PCM cavity."""

import json

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist

from benchmarks import spin_rotation_pcm as benchmark
from electrolites import magnetizability as mag, nmr, td_point_potential
from test_magnetizability import Field, H3, H4, N, _run, _values


def _solution(base, point=False, eps=12., surface='ISWIG', method='C-PCM'):
    cfg = dict(lebedev_order=9, eps=eps, surface_discretization_method=surface)
    if point:
        mf = td_point_potential.attach(base, **cfg)
    else:
        mf = base.PCM()
        mf.with_solvent.set(method=method, **cfg)
    mf.run(base.make_rdm1(), conv_tol=1.e-13, conv_tol_grad=1.e-8, max_cycle=150)
    assert mf.converged
    return mf


class Rotating(Field):
    """Solve in a rotating frame with a separate external magnetic field."""

    def __init__(self, mf, center, b, omega):
        self.center, self.b, self.omega = center, b, omega
        super().__init__(mf, b-2*omega, True)

    def kernel(self, dm):
        # In a gauge at the center of mass, complete the square in
        # (p + B x r/2)^2/2 - omega.L. Add the residual scalar potential
        # by independent quadrature before solving for the complex density.
        grid = dft.gen_grid.Grids(self.mf.mol)
        grid.atom_grid, grid.prune = (55, 194), None
        grid.build()
        r = grid.coords-self.center
        u = .5*np.einsum('ix,ix->i', np.cross(self.b-self.omega, r), np.cross(self.omega, r))
        ao = _values(self.mf.mol, grid.coords, self.field, True)[0]
        self.h += ao.conj().T @ ((u*grid.weights)[:, None]*ao)
        super().kernel(dm)


@pytest.mark.parametrize('spin, xc, point, surface, method', [
    (0, None, False, 'ISWIG', 'C-PCM'), (1, None, True, 'ISWIG', 'C-PCM'),
    (1, 'tpss', False, 'SWIG', 'C-PCM'), (0, 'camb3lyp', True, 'ISWIG', 'C-PCM'),
    (0, 'camb3lyp', False, 'ISWIG', 'COSMO'), (1, 'tpss', False, 'SWIG', 'IEF-PCM'),
    (1, None, False, 'ISWIG', 'SS(V)PE')])
def test_rotating_frame(spin, xc, point, surface, method):
    """Use finite angular velocities, recomputing charges in each SCF cycle."""
    mol = gto.M(atom=H3 if spin else H4, basis='6-31g', spin=spin, verbose=0)
    mf = _solution(_run(mol, xc), point, surface=surface, method=method)
    mass = np.arange(1., mol.natm+1.)
    center = np.average(mol.atom_coords(), axis=0, weights=mass)
    r = mol.atom_coords()-center
    inertia = nist.AMU2AU*sum(m*np.cross(x, np.cross(np.eye(3), x)) for m, x in zip(mass, r))
    j = inertia @ N
    norm = np.linalg.norm(j)
    spinrot = mag.spin_rotation(mf, mass=mass, atoms=[0], g_factors={0: 1.3})
    gtensor = mag.rotational_g(mf, mass=mass)
    b = np.array([-.2, .8, .4])

    def mixed(h):
        ep, em = [Rotating(mf, center, sign*h*b, h*N).e for sign in (1, -1)]
        # E(-B, -omega) = E(B, omega).
        return (ep-em)/(2*h*h)

    mp = nist.PROTON_MASS/nist.E_MASS
    gref = -2*mp*(4*mixed(.002)-mixed(.004))/(3*norm)
    # The canonical current in the gauge at K gives the electronic moment
    # induced by the rotation. The moment perturbation has no London phase.
    h = .001
    rotating = Rotating(mf, center, np.zeros(3), h*N)
    factor = 1.3*nist.ALPHA**2*nist.HARTREE2J/(2*mp*nist.PLANCK*1.e3)
    cref = factor*rotating.moment(0, True)/(h*norm)
    g = b @ gtensor['electronic'] @ j/norm
    c = spinrot['electronic'][0] @ j/norm
    bare = mf.undo_solvent()
    no_phase_g = b @ mag.rotational_g(bare, mass=mass)['electronic'] @ j/norm
    no_phase_c = mag.spin_rotation(bare, mass=mass, atoms=[0],
                                   g_factors={0: 1.3})['electronic'][0] @ j/norm
    swapped = (spinrot['electronic'][0] @ inertia).T @ N/norm
    np.testing.assert_allclose(c, cref, atol=3.e-4, rtol=0.)
    assert abs(g-gref) < 1.e-6
    assert abs(no_phase_g-gref) > .005
    assert abs(no_phase_c-cref).max() > .03
    assert abs(swapped-cref).max() > .01


@pytest.mark.parametrize('point', [False, True])
def test_body_frame_and_isotope(point):
    mol = gto.M(atom='O .11 .13 -.08; H 0 .71 .57; H .24 -.82 .41', basis='6-31g', verbose=0)
    # A signed permutation carries the finite Lebedev grid into itself.
    u = np.array([[0, -1., 0], [0, 0, -1.], [1., 0, 0]])
    shift = np.array([1.3, -2.7, .5])
    rotated = mol.set_geom_(mol.atom_coords() @ u.T+shift, unit='Bohr', inplace=False)
    a, b = (_solution(_run(m), point) for m in (mol, rotated))
    mass = [16.999132, 1.007825, 2.014102]
    q = a.with_solvent._intermediates['q_sym'].copy()
    for calculate in (mag.spin_rotation, mag.rotational_g):
        ref, got = (calculate(mf, mass=mass) for mf in (a, b))
        assert ref['backend'] == 'cpu' and ref['magnetic_residual'] < 1.e-8
        np.testing.assert_allclose(got['center'], u @ ref['center']+shift, atol=1.e-12, rtol=0.)
        for key in ('nuclear', 'electronic', 'total'):
            np.testing.assert_allclose(got[key], u @ ref[key] @ u.T, atol=2.e-6, rtol=0.)
        if calculate is mag.spin_rotation:
            sigma = nmr.shielding(a)['total']
            np.testing.assert_allclose(ref['shielding'], sigma.swapaxes(1, 2), atol=2.e-7, rtol=0.)
        else:
            m = mag.magnetizability(a, origin=ref['center'])
            np.testing.assert_allclose(ref['paramagnetic'], m['paramagnetic'], atol=1.e-9, rtol=0.)
    np.testing.assert_array_equal(a.with_solvent._intermediates['q_sym'], q)


def test_linear_unit_dielectric():
    mol = gto.M(atom='H 0 0 0; F 0 0 .917', basis='6-31g', verbose=0)
    vacuum = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-8)
    limit = _solution(vacuum, eps=1.)
    for calculate in (mag.spin_rotation, mag.rotational_g):
        ref, got = calculate(vacuum), calculate(limit)
        assert np.isinf(got['rotational_constants'][0])
        np.testing.assert_allclose(got['total'][..., 2], 0., atol=1.e-12)
        np.testing.assert_allclose(got['total'], ref['total'], atol=1.e-5, rtol=0.)


def test_orca_pcm():
    cases = json.loads(benchmark.DATA.read_text())['cases']
    assert {name: row['input'] for name, row in cases.items()} == dict(benchmark.inputs())
    for row in cases.values():
        assert len(row['quadrupole']) == 6 and row['num_leb'] == 110 and row['points'] > 0
    for label in ('h2o_hf', 'ho2_hf'):
        r = benchmark.compare(cases[label])
        assert abs(r['energy']) < 1.e-9
        assert r['constants'] < 2.e-7*max(cases[label]['rotational_constants'])
        assert r['rotational_g'] < 3.e-6
        assert r['shielding'] < 2.e-3
        assert r['nuclear'] < 6.e-4
        assert r['electronic_isotropic'] < 6.e-4
        assert r['electronic_swapped'] < 1.e-3 < 1. < r['electronic']
