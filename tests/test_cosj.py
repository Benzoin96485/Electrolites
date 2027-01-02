"""Seminumerical Coulomb matrix: definition, adjoint, SCF and gradient."""
import numpy as np
import pytest
from pyscf import gto

from electrolites.cosj import Coulomb, cosj
from electrolites.cosx import cosx, cosx_grids

WATER = 'O .01 .02 .03; H .8 0 .6; H -.7 .01 .6'
NH2 = 'N 0 0 .14; H 0 .80 -.49; H .05 -.80 -.50'


def _gpu():
    try:
        import cupy
        import gpu4pyscf  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu(), reason='needs CUDA')


def water(basis='6-31g*', shift=0.):
    mol = gto.M(atom=WATER, basis=basis, verbose=0)
    if shift:
        x = mol.atom_coords()
        x[0, 2] += shift
        mol.set_geom_(x, unit='Bohr')
    return mol


@pytest.fixture(scope='module')
def ref():
    mol = water()
    return mol, mol.RHF().run(conv_tol=1e-12)


@pytest.mark.parametrize('fit', [False, True])
def test_definition_and_adjoint(ref, fit):
    mol, mf = ref
    d = mf.make_rdm1()
    x, w, _, _ = cosx_grids(mol, 0)
    ao = mol.eval_gto('GTOval', x)
    a = mol.intor('int1e_grids', grids=x)
    raw = w @ np.einsum('gi,ij,gj->g', ao, d, ao) - 10
    left = ao
    if fit:
        left = ao @ np.linalg.solve((ao.T * w) @ ao, mol.intor('int1e_ovlp'))
    rho = np.einsum('gi,ij,gj->g', left, d, ao)
    assert abs(w @ rho - 10) < 1e-11 if fit else abs(raw) > 1e-4
    jo = np.einsum('g,gij->ij', w * rho, a)
    ja = np.einsum('g,gi,gj->ij', w * np.einsum('gij,ij->g', a, d), left, ao)
    ja = .5 * (ja + ja.T)
    one = Coulomb(mol, 0, fit_ovlp=fit, blocksize=119)
    var = Coulomb(mol, 0, 'variational', fit)
    assert abs(one.get_j(d) - jo).max() < 1e-11
    assert abs(var.get_j(d) - .5 * (jo + ja)).max() < 1e-11
    assert abs(jo - ja).max() > 1e-4
    assert abs(one.energy(d) - .5 * np.sum(d * jo)) < 1e-10
    assert abs(var.energy(d) - .5 * np.sum(d * var.get_j(d))) < 1e-10
    assert abs(one.nelec_error(d)[0] - raw) < 1e-11
    rng = np.random.default_rng(1)
    p, q = (m + m.T for m in rng.normal(size=(2,) + d.shape))
    assert abs(np.sum(p * var.get_j(q)) - np.sum(q * var.get_j(p))) < 1e-8
    # Only the variational form is the derivative of the energy.
    h = (jo - ja) / np.linalg.norm(jo - ja)
    fd = (one.energy(d + h) - one.energy(d - h)) / 2
    assert abs(fd - np.sum(h * var.get_j(d))) < 1e-9
    assert abs(fd - np.sum(h * jo)) > 1e-4


def test_generic_densities(ref):
    mol, _ = ref
    m = np.random.default_rng(2).normal(size=(2, mol.nao, mol.nao))
    eng = Coulomb(mol, 0)
    j = eng.get_j(m, hermi=0)
    assert abs(j - eng.get_j(m.transpose(0, 2, 1), hermi=0)).max() < 1e-10
    assert abs(j[1] - eng.get_j(m[1], hermi=0)).max() < 1e-10
    assert not eng.get_j(m[0] - m[0].T, hermi=2).any()


def test_grid_convergence(ref):
    mol, mf = ref
    d, j = mf.make_rdm1(), mf.get_j()
    for fit in (False, True):
        err = [abs(Coulomb(mol, n, fit_ovlp=fit).get_j(d) - j).max() for n in (1, 2, 4)]
        assert err[0] > err[1] > err[2] and err[2] < 1e-6


def test_fit_and_molecular_size():
    """The charge error of the printed equation multiplies the potential of
    all electrons, here for pentane. The fit needs a basis beyond STO-3G."""
    from benchmarks.cosx import alkane
    mol = gto.M(atom=alkane(5), basis='def2-svp', verbose=0)
    mf = mol.RHF().run()
    d, j = mf.make_rdm1(), mf.get_j()
    raw, fit = (Coulomb(mol, 1, fit_ovlp=f) for f in (False, True))
    err = [.5 * np.sum(d * (x.get_j(d) - j)) for x in (raw, fit)]
    assert abs(err[0]) > 1e-3 and abs(err[1]) < .2 * abs(err[0])


@pytest.mark.parametrize('fit', [False, True])
def test_fixed_density_gradient(ref, fit):
    mol, mf = ref
    d = mf.make_rdm1()
    g = Coulomb(mol, 0, fit_ovlp=fit, blocksize=100).grad(d)
    assert abs(g.sum(axis=0)).max() < 1e-9
    err = []
    for h in (2e-3, 1e-3):
        e = [Coulomb(water(shift=s), 0, fit_ovlp=fit).energy(d) for s in (h, -h)]
        err.append(abs((e[0] - e[1]) / 2 / h - g[0, 2]))
    assert err[1] < 2e-6 and err[1] < .5 * err[0] + 1e-8


@pytest.mark.parametrize('kind', ['rhf', 'uks', 'cosx'])
def test_scf_gradient(kind):
    def scf(s):
        mol = water('6-31g', s)
        if kind == 'uks':
            mf = gto.M(atom=NH2, basis='6-31g', spin=1, verbose=0)
            x = mf.atom_coords()
            x[0, 2] += s
            mf = mf.set_geom_(x, unit='Bohr').UKS(xc='pbe')
        else:
            mf = mol.RHF()
        if kind == 'cosx':
            mf = cosx(mf, level=1, final_level=1, fit_ovlp='variational',
                      rebuild_every=1)
        mf = cosj(mf, 1, 'variational')
        mf.conv_tol = 1e-12
        mf.conv_tol_grad = 1e-7
        return mf.run()
    mf = scf(0.)
    assert mf.converged and np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ)) < 1e-6
    grad = mf.nuc_grad_method()
    if kind == 'uks':
        grad.grid_response = True
    g = grad.kernel()
    h = 1e-3
    fd = (scf(h).e_tot - scf(-h).e_tot) / 2 / h
    assert abs(fd - g[0, 2]) < 2e-6


def test_scf_forms(ref):
    mol, mf = ref
    one = cosj(mol.RHF()).run(conv_tol=1e-11)
    var = cosj(mol.RHF(), form='variational').run(conv_tol=1e-11)
    assert one.converged and var.converged
    assert abs(one.e_tot - mf.e_tot) < 1e-5
    # Both use one energy function, and only the second minimizes it.
    assert -1e-9 < one.e_tot - var.e_tot < 1e-6
    u = cosj(mol.UHF(), form='variational').run(conv_tol=1e-11)
    assert abs(u.e_tot - var.e_tot) < 1e-9
    assert type(var.undo_cosj()) is type(mol.RHF())


def test_errors(ref):
    mol, _ = ref
    with pytest.raises(ValueError):
        cosj(mol.RHF(), form='fitted')
    with pytest.raises(ValueError):
        cosj(mol.RHF(), level=9)
    with pytest.raises(ValueError):
        cosj(mol.RHF(), fit_ovlp='symmetric')
    with pytest.raises(ValueError):
        cosj(mol.RHF().density_fit())
    with pytest.raises(ValueError):
        cosj(cosj(mol.RHF()))
    with pytest.raises(NotImplementedError):
        cosj(mol.ROHF())
    with pytest.raises(NotImplementedError):
        cosj(mol.RHF()).nuc_grad_method()
    with pytest.raises(NotImplementedError):
        cosj(mol.RHF()).get_j(dm=np.eye(mol.nao), omega=.3)


@gpu
@pytest.mark.parametrize('form', ['one-sided', 'variational'])
@pytest.mark.parametrize('fit', [False, True])
def test_gpu_engine(form, fit):
    mol = water('def2-tzvp')
    d = mol.RHF().run().make_rdm1()
    c, g = (Coulomb(mol, 1, form, fit, gpu=x) for x in (False, True))
    assert abs(c.get_j(d) - g.get_j(d).get()).max() < 1e-10
    assert abs(c.energy(d) - g.energy(d)) < 1e-9
    assert abs(c.grad(d) - g.grad(d)).max() < 1e-9


@gpu
@pytest.mark.parametrize('kx', [False, True])
def test_gpu_scf(kx):
    out = []
    for dev in (False, True):
        mf = gto.M(atom=NH2, basis='6-31g*', spin=1, verbose=0).UKS(xc='pbe0')
        mf = mf.to_gpu() if dev else mf
        if kx:
            mf = cosx(mf, level=2, fit_ovlp='variational', rebuild_every=1)
        mf = cosj(mf, 1, 'variational').run(conv_tol=1e-11)
        out.append((mf.e_tot, mf.nuc_grad_method().kernel()))
    assert abs(out[0][0] - out[1][0]) < 2e-7
    assert abs(out[0][1] - out[1][1]).max() < 2e-6
