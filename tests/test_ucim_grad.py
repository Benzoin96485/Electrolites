"""Spin-resolved CIM adjoints, independent finite differences and edge cases."""
from unittest.mock import patch

import numpy as np
import pytest
from pyscf import gto, lib, mp, scf

from electrolites.cim import CIM
from electrolites.ucim import UCIM


CHAIN = 'He 0 .2 0; H 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2'
RADICAL = 'N 0 0 0; H .03 .81 .63; H 0 -.79 .65; He .2 2.6 .3'
TRIO = 'H 0 0 0; H .1 .1 1.4; H 1.8 .1 .3'


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _uhf(mol, *, df=False, dm=None, dh=None):
    mf = scf.uhf.UHF(mol)
    if df:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if dh is not None:
        core = mf.get_hcore()+dh
        mf.get_hcore = lambda *args: core
    if dm is not None:
        # At minute displacements DIIS can stop on the converged energy
        # while density-sensitive orbital gradients still matter.
        mf.diis = False
    mf.conv_tol = 1e-13
    mf.conv_tol_grad = 2e-11 if dm is not None else 1e-10
    mf.max_cycle = 240
    mf.kernel(dm0=dm)
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def chain():
    return _uhf(gto.M(atom=CHAIN, spin=1, basis='6-31g', verbose=0, max_memory=7000))


@pytest.fixture(scope='module')
def radical():
    return _uhf(gto.M(atom=RADICAL, spin=1, basis='6-31g', verbose=0, max_memory=7000))


def _fd(mf, kw, *, xyz=None, dh=None, h=1e-4, df=False):
    def energy(step):
        mol = mf.mol
        if xyz is not None:
            mol = mol.set_geom_(mol.atom_coords()+step*xyz, unit='bohr', inplace=False)
        moved = _uhf(mol, dm=mf.make_rdm1(), dh=None if dh is None else step*dh, df=df)
        return UCIM(moved, **kw).kernel().e_tot
    return (energy(h)-energy(-h))/(2*h)


@pytest.mark.parametrize('integrals', ['exact', 'ri'])
@pytest.mark.parametrize('distant', ['average', 'dipole'])
def test_resolved_gradient_and_spin_trace(chain, integrals, distant):
    kw = dict(integrals=integrals, distance=1.95, virtual_threshold=.075, distant=distant)
    r = UCIM(chain, **kw).response()
    grad, dm = r.gradient(), r.make_rdm1()
    assert r.diagnostics['uhf']['lambda_solves'] == 1
    assert r.diagnostics['boys_0']['lambda_solves'] == 1
    assert r.diagnostics['boys_1']['lambda_solves'] == 1
    assert abs(r.result.parts[distant]) > 1e-9
    assert abs(r.diagnostics['replay_error']) < 5e-11
    assert min(b for _, b in r.diagnostics['virtual_ranks']) < chain.mol.nao-chain.nelec[1]
    assert np.max(abs(grad.sum(axis=0))) < 2e-9
    np.testing.assert_allclose(np.einsum('smn,mn->s', dm, chain.get_ovlp()), chain.nelec,
                               atol=1e-10, rtol=0.)
    xyz = np.random.default_rng(298).normal(size=grad.shape)*.23
    for h in (2e-4, 1e-4):
        assert abs(_fd(chain, kw, xyz=xyz, h=h)-(grad*xyz).sum()) < 6e-8


@pytest.mark.parametrize('integrals', ['exact', 'ri'])
def test_frozen_core_spin_fields_and_dipole(radical, integrals):
    kw = dict(integrals=integrals, distance=1.95, virtual_threshold=.03,
              distant='dipole', dipole_min_distance=.55)
    model = UCIM(radical, **kw)
    r = model.response()
    assert model.ncore == (1, 1)
    assert abs(r.result.parts['dipole']) > 1e-7
    dm = r.make_rdm1()
    xyz = np.random.default_rng(39).normal(size=(radical.mol.natm, 3))*.19
    assert abs(_fd(radical, kw, xyz=xyz)-(r.gradient()*xyz).sum()) < 6e-8
    x = radical.mol.intor('int1e_r')[0]
    dh = np.stack((x, -x))
    assert abs(_fd(radical, kw, dh=dh, h=3e-5)-(dh*dm).sum()) < 2e-7
    off = np.random.default_rng(183).normal(size=dm.shape)
    off = .05*(off+off.transpose(0, 2, 1))
    assert abs(_fd(radical, kw, dh=off, h=4e-5)-(off*dm).sum()) < 2e-7
    nuc = radical.mol.atom_charges() @ radical.mol.atom_coords()[:, 0]
    assert abs(nuc-_fd(radical, kw, dh=x, h=3e-5)-r.dip_moment(unit='AU')[0]) < 2e-7


def test_canonical_ump2_and_rotated_input(radical):
    ref = UCIM(radical, distance=100., integrals='exact').response()
    pt = mp.UMP2(radical, frozen=1).run()
    assert abs(pt.e_corr-ref.result.e_corr) < 1e-10
    # Solve PySCF's UCPHF system densely to remove the Krylov stop criterion.
    def direct(aop, b, **kw):
        matrix = np.eye(b.size)+np.column_stack([aop(x[None]).ravel() for x in np.eye(b.size)])
        return np.linalg.solve(matrix, b.ravel()).reshape(b.shape)

    with patch.object(lib, 'krylov', direct):
        independent = pt.nuc_grad_method().kernel()
    np.testing.assert_allclose(ref.gradient(), independent, atol=1e-8, rtol=0.)
    # Change both the representation of the virtual and frozen occupied
    # subspaces and stale SCF orbital energies on the caller.
    rotated = radical.copy()
    rotated.mo_coeff = radical.mo_coeff.copy()
    rotated.mo_energy = radical.mo_energy.copy()+.003
    rng = np.random.default_rng(881)
    for spin, n in enumerate(rotated.nelec):
        for sl in (slice(None, n), slice(n, None)):
            c = rotated.mo_coeff[spin, :, sl]
            c[:] = c @ np.linalg.qr(rng.normal(size=(c.shape[1],)*2))[0]
    c0 = rotated.mo_coeff.copy()
    test = UCIM(rotated, distance=100., integrals='exact').response()
    np.testing.assert_allclose(test.make_rdm1(), ref.make_rdm1(), atol=5e-10, rtol=0.)
    np.testing.assert_allclose(test.gradient(), ref.gradient(), atol=5e-9, rtol=0.)
    np.testing.assert_array_equal(rotated.mo_coeff, c0)


def test_spin_flip_and_labelled_graph(chain):
    x = UCIM(chain, distance=1.95, distant='average', virtual_threshold=.03)
    r = x.response()
    flipped = chain.copy()
    flipped.nelec = chain.nelec[::-1]
    for key in ('mo_coeff', 'mo_energy', 'mo_occ'):
        setattr(flipped, key, getattr(chain, key)[::-1].copy())
    perm = np.argsort(-x.spin, kind='stable')
    model = UCIM(flipped, domains=x.near[np.ix_(perm, perm)], distant='average',
                 c_lmo=[a.lmo for a in x.orb[::-1]], virtual_threshold=.03)
    test = model.response()
    np.testing.assert_allclose(test.make_rdm1(), r.make_rdm1()[::-1], atol=2e-9, rtol=0.)
    np.testing.assert_allclose(test.gradient(), r.gradient(), atol=2e-9, rtol=0.)


@pytest.mark.parametrize('distant', ['average', 'dipole'])
def test_closed_shell_spin_limit(distant):
    mol = gto.M(atom=CHAIN.replace(' H ', ' He '), basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)
    kw = dict(distance=1.95, virtual_threshold=.03, distant=distant)
    rhf = CIM(mf, **kw).response()
    uhf = UCIM(mf.to_uhf(), **kw).response()
    np.testing.assert_allclose(uhf.gradient(), rhf.gradient(), atol=3e-9, rtol=0.)
    for spin_dm in uhf.make_rdm1():
        np.testing.assert_allclose(spin_dm, rhf.make_rdm1()*.5, atol=3e-9, rtol=0.)


def test_polarized_and_no_doubles():
    mf = _uhf(gto.M(atom=TRIO, spin=3, basis='6-31g', verbose=0))
    kw = dict(integrals='exact', distance=1.95, distant='dipole')
    r = UCIM(mf, **kw).response()
    assert abs(r.result.e_ss-r.result.e_corr) < 1e-15 and r.result.e_corr < -1e-6
    np.testing.assert_array_equal(r.make_rdm1()[1], 0.)
    xyz = np.random.default_rng(72).normal(size=(3, 3))*.19
    assert abs(_fd(mf, kw, xyz=xyz)-(r.gradient()*xyz).sum()) < 4e-8
    for parent in [mf, _uhf(gto.M(atom='H 0 0 0; H 0 0 1.35', spin=1, charge=1,
                                    basis='6-31g', verbose=0))]:
        empty = UCIM(parent, distance=0., distant='none').response()
        assert empty.result.e_corr == 0.
        np.testing.assert_allclose(empty.make_rdm1(), parent.make_rdm1(), atol=1e-13)
        assert np.max(abs(empty.gradient())) > 1e-4
        np.testing.assert_allclose(empty.gradient(), parent.nuc_grad_method().kernel(), atol=2e-10)
    shift = np.array([.2, -.17, .75])
    np.testing.assert_allclose(empty.dip_moment(origin=shift, unit='AU'),
                               empty.dip_moment(unit='AU')-shift, atol=1e-13)


def test_unequal_freezing_and_dfhf(chain):
    mf = _uhf(chain.mol, df=True)
    kw = dict(distance=1.95, virtual_threshold=.03, frozen=(1, 0), distant='average')
    r = UCIM(mf, **kw).response()
    xyz = np.random.default_rng(7981).normal(size=(mf.mol.natm, 3))*.19
    assert abs(_fd(mf, kw, xyz=xyz, df=True)-(r.gradient()*xyz).sum()) < 8e-8


@pytest.mark.skipif(not _gpu(), reason='requires a CUDA device')
@pytest.mark.parametrize('integrals', ['exact', 'ri'])
@pytest.mark.parametrize('distant', ['average', 'dipole'])
def test_gpu(chain, integrals, distant):
    kw = dict(integrals=integrals, distance=1.95, virtual_threshold=.075, distant=distant)
    r = UCIM(chain, **kw).response()
    device = UCIM(chain.to_gpu(), **kw).response()
    assert device.diagnostics['backend'] == 'cupy'
    assert abs(device.diagnostics['replay_error']) < 5e-11
    np.testing.assert_allclose(device.gradient(), r.gradient(), atol=3e-9, rtol=0.)
    np.testing.assert_allclose(device.make_rdm1(), r.make_rdm1(), atol=3e-9, rtol=0.)

@pytest.mark.skipif(not _gpu(), reason='requires a CUDA device')
@pytest.mark.parametrize('atom,charge', [(CHAIN, 0), ('H 0 0 0; H 0 0 1.35', 1), (RADICAL, 0)])
def test_native_gpu_uhf(atom, charge):
    from gpu4pyscf import scf as device_scf
    mol = gto.M(atom=atom, spin=1, charge=charge, basis='6-31g', verbose=0)
    cpu = _uhf(mol)
    gpu = device_scf.UHF(mol).run(conv_tol=1e-11, conv_tol_grad=4e-8, max_cycle=120)
    assert gpu.converged
    for integrals in ('ri', 'exact'):
        opts = dict(integrals=integrals, distance=1.95, virtual_threshold=.075, distant='dipole')
        a, b = (UCIM(parent, **opts).response() for parent in (cpu, gpu))
        assert b.diagnostics['backend'] == 'cupy'
        assert abs(a.result.e_tot-b.result.e_tot) < 3e-9
        np.testing.assert_allclose(a.gradient(), b.gradient(), atol=3e-7, rtol=0.)
        np.testing.assert_allclose(a.make_rdm1(), b.make_rdm1(), atol=8e-7, rtol=0.)
