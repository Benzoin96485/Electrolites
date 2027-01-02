"""Scalar ECP London operators against direct angular projection at finite B."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.special import eval_legendre
from test_magnetizability import Field, N, _run

from benchmarks import magnetizability_ecp as cases
from electrolites import _magnetic_ecp, magnetizability as mag


LOCAL = [-1, [[], [], [[1., -.55], [.4, .1]]]]
CHANNELS = [[0, [[], [], [[1.25, .9]]]], [1, [[], [[.6, .23]]]],
            [2, [[], [], [], [[.75, -.16]]]]]
RICH = [[0, [1., .7, -.15], [.25, .3, .9]], [1, [.35, 1.]], [2, [.5, 1.]]]
SMALL = [[0, [.75, 1.]], [0, [.2, 1.]]]


def molecule(*, cart=False, small=False, local=False, spin=0, shift=None):
    atom = [('Li', [.12, -.2, .31]), ('H', [.23, 1.45, -.63])]
    if spin:
        atom.append(('H', [-1.46, .17, .9]))
    if shift is not None:
        atom = [(s, x+np.array(shift)) for s, x in atom]
    basis = {'Li': SMALL if small else RICH, 'H': SMALL}
    ecp = {'Li': [2, [LOCAL] if local else [LOCAL]+CHANNELS]}
    return gto.M(atom=atom, unit='bohr', spin=spin, basis=basis, ecp=ecp, cart=cart, verbose=0)


def field_ecp(mol, field, path, nrad=96, nang=302, *, origin=None, vector=None):
    """Project independent bra/ket directions at common radius onto P_l.

    Integrate exp(i integral A.dl) along the indicated segments. No
    ECP integral engine, raised monomials or phase derivatives are used.
    Set origin for a common gauge, or vector for a constant potential.
    """
    atoms = mol.atom_coords()
    centers = atoms[[a[0] for a in mol.ao_labels(fmt=None)]]
    x, weights = np.polynomial.legendre.leggauss(nrad)
    r, w = (1+x)/(1-x), 2*weights/(1-x)**2
    grid = dft.gen_grid.MakeAngularGrid(nang)
    u, v = grid[:, :3], 4*np.pi*grid[:, 3]
    out = np.zeros((mol.nao, mol.nao), dtype=complex)
    for c, symbol in zip(atoms, [mol.atom_symbol(k) for k in range(mol.natm)]):
        if symbol not in mol._ecp:
            continue
        projectors = []
        for angular, terms in mol._ecp[symbol][1]:
            radial = sum(t*r**power*np.exp(-z*r*r) for power, row in enumerate(terms)
                         for z, t in row)
            leg = (np.eye(nang) if angular == -1 else
                   ((2*angular+1)/(4*np.pi))*eval_legendre(angular, u @ u.T)*v)
            projectors.append((w*radial, leg))

        def segment(a, b):
            # Integral from x to y is (B cross x).(y-x)/2.
            start = a if origin is None else a-origin
            return .5*np.einsum('...i,...i->...', np.cross(field, start), b-a)

        # Bound the angular-pair workspace independently of the radial grid.
        for lo in range(0, nrad, 8):
            block = slice(lo, lo+8)
            points = c + r[block, None, None]*u
            ao = mol.eval_gto('GTOval', points.reshape(-1, 3)).reshape(-1, nang, mol.nao)
            if origin is None:
                ao = ao*np.exp(-.5j*(np.cross(centers, points[:, :, None]) @ field))
            if vector is not None:
                ao = ao*np.exp(1j*(points @ vector))[:, :, None]
            start, stop = points[:, :, None], points[:, None, :]
            if path == 'center':
                phase = segment(start, c) + segment(c, stop)
            else:
                phase = segment(start, stop)
            project = sum(t[block, None, None]*leg for t, leg in projectors)
            kernel = project*np.exp(1j*phase)
            out += ((ao*v[None, :, None]).conj().transpose(0, 2, 1) @ (kernel @ ao)).sum(0)
    return out


@pytest.mark.parametrize('cart', [False, True])
@pytest.mark.parametrize('path', ['center', 'straight'])
def test_separable_angular_projectors(cart, path):
    m = molecule(cart=cart)
    dm = np.random.default_rng(729).normal(size=(m.nao, m.nao))
    dm = (dm+dm.T)/2
    v0 = field_ecp(m, np.zeros(3), path)
    np.testing.assert_allclose(v0, m.intor('ECPscalar'), atol=2.e-9, rtol=0.)
    env = m._env.copy()
    f1, e2 = _magnetic_ecp.derivatives(m, dm, path)
    np.testing.assert_array_equal(m._env, env)
    estimates = []
    for h in (.012, .006):
        v = field_ecp(m, h*N, path)
        np.testing.assert_allclose(v, v.conj().T, atol=1.e-13)
        estimates.append((v.imag/h, 2*(v.real-v0.real)/h**2))
    a, b = ((4*y-x)/3 for x, y in zip(*estimates))
    np.testing.assert_allclose(np.einsum('x,xij->ij', N, f1), a, atol=3.e-9, rtol=0.)
    assert abs(N @ e2 @ N - np.sum(dm.T*b)) < 2.e-8


@pytest.mark.parametrize('path', ['center', 'straight'])
@pytest.mark.parametrize('spin, xc, wet', [(0, None, False), (1, 'pbe0', False), (0, None, True)])
def test_total_curvature(path, spin, xc, wet, monkeypatch):
    mf = _run(molecule(small=True, spin=spin), xc)
    if wet:
        obj = mf.PCM()
        obj.with_solvent.set(lebedev_order=11, eps=5.)
        mf = obj.run(mf.make_rdm1(), conv_tol=1.e-13, conv_tol_grad=1.e-8)
        assert mf.converged
    ref = mag.magnetizability(mf, ecp_path=path)
    assert ref['ecp_path'] == path and ref['magnetic_residual'] < 1.e-8
    import test_magnetizability as field_test
    bare = field_test._london

    def with_ecp(mol, field, *args, **kw):
        s, h, g, *surface = bare(mol, field, *args, **kw)
        return s, h+field_ecp(mol, field, path), g, *surface

    monkeypatch.setattr(field_test, '_london', with_ecp)
    e0 = Field(mf, np.zeros(3), True).e
    assert abs(e0+mf.energy_nuc()-mf.e_tot) < 1.e-9
    low, high = (2*(Field(mf, h*N, True).e-e0)/h**2 for h in (.01, .005))
    error = abs(N @ ref['total'] @ N+(4*high-low)/3)
    print(path, spin, 'directional error', error)
    assert error < 1.e-6


def test_limits_and_guards():
    mol = molecule(local=True)
    dm = np.eye(mol.nao)
    a, b = (_magnetic_ecp.derivatives(mol, dm, path) for path in ('center', 'straight'))
    for term, ref in zip(a, b):
        np.testing.assert_allclose(term, ref, atol=2.e-9, rtol=0.)
    mf = _run(molecule(small=True))
    with pytest.raises(NotImplementedError):
        mag.magnetizability(mf)
    with pytest.raises(ValueError, match='ecp_path'):
        mag.magnetizability(mf, ecp_path='other')
    mf.mol._ecpbas[0, gto.SO_TYPE_OF] = 1
    with pytest.raises(NotImplementedError, match='spin-orbit'):
        mag.magnetizability(mf, ecp_path='center')
    with pytest.raises(ValueError, match='requires'):
        mag.magnetizability(scf.RHF(gto.M(atom='He 0 0 0', verbose=0)), ecp_path='straight')
    assert 'ecp_path' not in mag.magnetizability(
        _run(gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)))


@pytest.mark.parametrize('name', list(cases.SYSTEMS))
def test_native_center_path_and_translation(name):
    rows = json.loads(cases.DATA.read_text())['cases']
    assert len(rows) == 2*len(cases.SYSTEMS)
    assert all(cases.deck(k) == v['input'] for k, v in rows.items())
    a, b = (cases.compare(k, rows[k]) for k in (name, name+'_shift'))
    for row in (a, b):
        assert row['ncore'] == 28 and abs(row['scf_error']) < 5.e-9
        assert row['center']['error'] < 3.e-6
        assert row['straight']['error'] > .02
    for path in ('center', 'straight'):
        np.testing.assert_allclose(a[path]['total'], b[path]['total'], atol=1.e-7, rtol=0.)


def test_rotation_covariance_and_unmodified_operators():
    m = molecule(small=True)
    rotation, _ = np.linalg.qr(np.random.default_rng(423).normal(size=(3, 3)))
    n = m.set_geom_(m.atom_coords() @ rotation, unit='bohr', inplace=False)
    a, b = _run(m), _run(n)
    env = a.mol._env.copy()
    for path in ('center', 'straight'):
        one, two = (mag.magnetizability(mf, ecp_path=path)['total'] for mf in (a, b))
        np.testing.assert_allclose(rotation.T @ one @ rotation, two, atol=2.e-8, rtol=0.)
    np.testing.assert_array_equal(a.mol._env, env)
    for vacuum in (mag.rotational_g, mag.spin_rotation):
        with pytest.raises(NotImplementedError):
            vacuum(a)
