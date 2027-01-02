"""VCD with independent magnetic-field determinants in a moving basis."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, gto, scf
from pyscf.dft import numint

from electrolites import td_point_potential as point, vibrations as vib
from test_magnetizability import Field, H3, H4, N


def _solve(m, xc, surface, *, ref=None, grad_tol=5.e-11, moving=False, model='C-PCM'):
    if xc:
        mf = (dft.UKS if m.spin else dft.RKS)(m, xc=xc)
        mf.grids.atom_grid = (25, 50)
        mf.grids.prune = None
        mf.small_rho_cutoff = 0.
    else:
        mf = (scf.UHF if m.spin else scf.RHF)(m)
    if surface == 'point':
        mf = point.attach(mf, eps=12., lebedev_order=9, surface_discretization_method='ISWIG')
    elif surface:
        mf = mf.PCM()
        mf.with_solvent.set(method=model, eps=12., lebedev_order=9,
                            surface_discretization_method=surface)
    # Compare with the default fixed-grid AO derivative. Set the grid
    # after attaching the driver since attachment can reset its grids.
    if xc and ref is not None and not moving:
        mf.grids.coords = ref.grids.coords.copy()
        mf.grids.weights = ref.grids.weights.copy()
    dm = ref.make_rdm1() if ref is not None else None
    mf.set(conv_tol=1.e-12, conv_tol_grad=grad_tol, max_cycle=150,
           conv_check=False).kernel(dm0=dm)
    assert mf.converged
    return mf


def _occupied(dm, counts):
    # Arbitrary bases of the two occupied spaces suffice. All changes
    # of phase or normalization divide out of the overlap ratio.
    return [np.linalg.eigh(d)[1][:, -n:] for d, n in zip(dm, counts)]


def _overlap(left, right, field):
    """Cross integral of two normalized primitive s functions, ket in field."""
    def shells(mol):
        assert mol.nbas == mol.nao and all(mol.bas_nprim(i) == 1 for i in range(mol.nbas))
        return mol.atom_coords()[mol._bas[:, gto.ATOM_OF]], np.hstack(
            [mol.bas_exp(i) for i in range(mol.nbas)])
    x, p = shells(left)
    y, q = shells(right)
    k = .5*np.cross(field, y)
    z = p[:, None]+q
    center = (p[:, None]*x)[:, None, :]+q[:, None]*y
    r2 = np.sum((x[:, None]-y)**2, axis=-1)
    exponent = -p[:, None]*q*r2 - .25*np.sum(k*k, axis=-1)
    phase = np.sum(k*center, axis=-1)
    return (2*np.sqrt(p[:, None]*q)/z)**1.5*np.exp((exponent-1j*phase)/z)


class _KineticField(Field):
    """Finite fields using the ordinary density gradient and separate kinetic gradients."""

    def __init__(self, mf, field, tau):
        self.tau = tau
        super().__init__(mf, field, True)

    def fxc(self, dm):
        ao = self.ao
        if self.tau == 'ms':
            shift = np.cross(self.field, self.mf.grids.coords).T[:, :, None]
        else:
            # Undo the orbital-center phase derivative in the kinetic
            # product only. Keep the full London phase on every factor.
            mol = self.mf.mol
            centers = mol.atom_coords()[mol._bas[:, gto.ATOM_OF]]
            shift = np.cross(self.field, centers).T[:, None, :]
        grad = ao[1:]+.5j*shift*ao[0]
        parts = []
        for d in dm:
            rho, dr, _, _ = self.density(ao, d)
            t = .5*np.einsum('xpi,ij,xpj->p', grad, d, grad.conj(), optimize=True).real
            parts.append(np.vstack([rho, dr, t]))
        e, v = numint.NumInt().eval_xc_eff(self.xc, np.array(parts), deriv=1,
                                           xctype='MGGA', spin=1)[:2]
        out = []
        for u in v*self.w:
            left = .5*u[0, :, None]*ao[0]+np.einsum('xp,xpi->pi', u[1:4], ao[1:])
            h = left.conj().T @ ao[0]+.25*np.einsum(
                'xpi,p,xpj->ij', grad.conj(), u[4], grad, optimize=True)
            out.append(h+h.conj().T)
        return (e*(parts[0][0]+parts[1][0])) @ self.w, np.array(out)


def _probe(xc, spin, surface, step=1.2e-3, tau='dobson', moving=False, model='C-PCM'):
    mol = gto.M(atom=H3 if spin else H4, basis={'H': [[0, [1.41, 1.]], [0, [.35, 1.]]]},
                spin=spin, verbose=0)
    mf = _solve(mol, xc, surface, model=model)
    t = vib.vcd_tensors(mf, tau=tau, grid_response=moving)
    direction = np.random.default_rng(8162).normal(size=(mol.natm, 3))
    direction /= np.linalg.norm(direction)
    elec = np.einsum('axy,ax->y', t['apt'], direction)
    axial = np.einsum('axy,ax,y', t['aat'], direction, N)
    nuc = .25*mol.atom_charges() @ np.cross(mol.atom_coords(), direction) @ N
    # Four corners of a displacement/field rectangle. Solve all the
    # nuclear and magnetic SCFs separately, with exact London overlaps.
    fields = [step*N, -step*N]

    def solve(b):
        return Field(mf, b, True) if tau == 'dobson' else _KineticField(mf, b, tau)

    kets = [_occupied(solve(b).dm, mol.nelec) for b in fields]
    dipoles, det = [], []
    for sign in (1, -1):
        m = mol.set_geom_(mol.atom_coords()+sign*step*direction, unit='Bohr', inplace=False)
        dm = _solve(m, xc, surface, ref=mf, moving=moving, model=model).make_rdm1()
        bra = _occupied([dm*.5]*2 if dm.ndim == 2 else dm, mol.nelec)
        dipoles.append(scf.hf.dip_moment(m, dm, unit='AU', verbose=0))
        for b, ket in zip(fields, kets):
            s = _overlap(m, mol, b)
            det.append(np.prod([np.linalg.det(c.T @ s @ d) for c, d in zip(bra, ket)]))
    a, b, c, d = det
    mixed = np.angle(a*d/(b*c))/(4*step**2)
    return elec, (dipoles[0]-dipoles[1])/(2*step), axial, nuc+mixed


@pytest.mark.parametrize('xc,spin,surface', [
    ('cam-b3lyp', 0, None), ('tpss', 1, None), ('m06l', 0, None),
    (None, 0, 'ISWIG'), (None, 1, 'SWIG'),
    ('cam-b3lyp', 1, 'ISWIG'), ('tpss', 0, 'SWIG'),
    (None, 0, 'point'), ('cam-b3lyp', 1, 'point')])
def test_field_displacement(xc, spin, surface):
    e, d, a, b = _probe(xc, spin, surface)
    assert_allclose(e, d, atol=2.e-6, rtol=0.)
    assert_allclose(a, b, atol=2.e-6, rtol=0.)


@pytest.mark.parametrize('tau', ['ms', 'gi'])
@pytest.mark.parametrize('spin', [0, 1])
def test_kinetic_field(tau, spin):
    _, _, a, b = _probe('tpss', spin, None, tau=tau)
    assert_allclose(a, b, atol=2.e-6, rtol=0.)


def _molecule(spin):
    return gto.M(atom=H3 if spin else H4, basis='6-31g', spin=spin, verbose=0)


@pytest.mark.parametrize('surface,spin', [('point', 0), ('point', 1),
                                           ('ISWIG', 0), ('SWIG', 1)])
def test_pcm_hessian(surface, spin):
    from electrolites import _vcd

    mol = _molecule(spin)
    mf = _solve(mol, None, surface)
    model = mf.with_solvent
    q = model._intermediates['q_sym'].copy()
    eq = model.equilibrium_solvation
    adjoint = vib.vcd_tensors(mf)
    direct, h = _vcd.response(mf, True, 1.e-11, 100)
    for k in ('apt', 'aat'):
        assert_allclose(direct[k], adjoint[k], atol=5.e-8, rtol=0.)
    np.testing.assert_array_equal(model._intermediates['q_sym'], q)
    assert model.equilibrium_solvation == eq
    assert_allclose(h.sum(axis=0), 0., atol=2.e-8)
    if surface != 'point':
        assert_allclose(h, mf.Hessian().kernel(), atol=3.e-7, rtol=0.)
    else:
        direction = np.random.default_rng(793).normal(size=(mol.natm, 3))
        direction /= np.linalg.norm(direction)

        def gradient(step):
            x = mol.atom_coords()+step*direction
            m = mol.set_geom_(x, unit='Bohr', inplace=False)
            return point.scf_gradient(_solve(m, None, surface, ref=mf, grad_tol=3.e-10))

        step = .002
        numeric = (8*(gradient(step)-gradient(-step))
                   - gradient(2*step)+gradient(-2*step))/(12*step)
        assert_allclose(np.einsum('abxy,by->ax', h, direction), numeric, atol=2.e-7, rtol=0.)


@pytest.mark.parametrize('model,xc,tau', [
    ('point', 'cam-b3lyp', 'dobson'), ('SWIG', 'tpss', 'dobson'),
    (None, 'tpss', 'ms'), (None, 'tpss', 'gi')])
def test_axial_origin(model, xc, tau):
    mol = _molecule(0)
    mf = _solve(mol, xc, model)
    ref = vib.vcd_tensors(mf, tau=tau)
    shift = np.array([1.2, -2.1, .71])
    m = mol.set_geom_(shift-mol.atom_coords(), unit='Bohr', inplace=False)
    image = vib.vcd_tensors(_solve(m, xc, model), tau=tau)
    assert_allclose(image['apt'], ref['apt'], atol=1.e-7, rtol=0.)
    assert_allclose(image['aat'], -ref['aat']+.25*np.cross(shift, ref['apt']),
                    atol=1.e-7, rtol=0.)


def test_pcm_state_and_invalid_tau():
    mol = _molecule(0)
    mf = _solve(mol, None, 'ISWIG')
    with pytest.raises(ValueError, match='grid_response'):
        vib.vcd_tensors(mf, grid_response=1)
    with pytest.raises(ValueError, match='tau'):
        vib.vcd_tensors(mf, tau='invalid')
    with pytest.raises(ValueError, match='meta-GGA'):
        vib.vcd(mf, tau='ms')
    mf.with_solvent.frozen = True
    with pytest.raises(NotImplementedError, match='unfrozen'):
        vib.vcd_tensors(mf)
    mf.with_solvent.frozen = False
    mf.with_solvent.eps = 3.
    with pytest.raises(ValueError, match='stale'):
        vib.vcd_tensors(mf)
    mf = _solve(mol, None, 'point')
    mf.max_memory = .001
    with pytest.raises(MemoryError, match='workspace'):
        vib.vcd_tensors(mf)


def test_native_reference_selection():
    import json
    from benchmarks.vibrations import VCD_DATA, compare_vcd

    data = VCD_DATA.with_name('vcd_response_orca7.json')
    cases = json.loads(data.read_text())['cases']
    assert len(cases) == 16
    assert sum(len(row['rotatory_strength']) for row in cases.values()) == 101
    default, gi, other = (cases['per-TPSS'+suffix] for suffix in ('', '-GI', '-Dobson'))
    assert default['tau'] == gi['tau'] == 'Ad-hoc gauge-invariant'
    assert default['rotatory_strength'] == gi['rotatory_strength']
    assert other['tau'] == 'Dobson'
    assert other['rotatory_strength'] != gi['rotatory_strength']
    for n in (110, 302):
        res = compare_vcd(cases[f'per-RHFpcm{n}'])
        assert res['errors']['apt'] < 5.e-8
        assert res['errors']['ir'] < 3.e-5
        assert res['rhf_ratio_diagnostic'] < .006
        assert 1.5 < res['errors']['strength'] < 1.6


@pytest.mark.parametrize('xc,spin,surface', [
    ('cam-b3lyp', 1, 'point'), ('tpss', 0, 'SWIG'),
    ('tpss', 1, None), ('m06l', 0, None)])
def test_moving_grid(xc, spin, surface):
    from electrolites import _vcd

    p, d, a, b = _probe(xc, spin, surface, moving=True)
    assert_allclose(p, d, atol=3.e-6, rtol=0.)
    assert_allclose(a, b, atol=2.e-6, rtol=0.)
    mf = _solve(_molecule(spin), xc, surface)
    s, h = _vcd.response(mf, True, 1.e-10, 80, grid_response=True)
    t = vib.vcd_tensors(mf, grid_response=True)
    for k in ('apt', 'aat'):
        assert_allclose(t[k], s[k], atol=1.e-8, rtol=0.)
    assert_allclose(h.sum(axis=0), 0., atol=3.e-8)
    if surface is None:
        mol = mf.mol
        direction = np.random.default_rng(78).normal(size=(mol.natm, 3))
        direction /= np.linalg.norm(direction)

        def gradient(step):
            xyz = mol.atom_coords()+step*direction
            m = mol.set_geom_(xyz, unit='Bohr', inplace=False)
            other = _solve(m, xc, None, ref=mf, moving=True, grad_tol=3.e-10)
            return other.nuc_grad_method().set(grid_response=True).kernel()

        step = .001
        numeric = (8*(gradient(step)-gradient(-step))
                   - gradient(2*step)+gradient(-2*step))/(12*step)
        assert_allclose(np.einsum('abxy,by->ax', h, direction), numeric, atol=2.e-6, rtol=0.)
