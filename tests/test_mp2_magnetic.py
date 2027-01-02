"""Finite magnetic perturbations, exact limits, invariances and ORCA 7 for D04."""
import numpy as np
import pytest
from pyscf import df, gto, scf
from pyscf.data import nist
from scipy.linalg import eigh

from electrolites import epr_response, mp2_magnetic, mp2_polar, nmr
from electrolites.dhdft import PARAMETERS
from tests.test_nmr_response import NH2, WATER, Perturbed, _run

AUX = 'def2-svp-ri'
B2PLYP, RSX = PARAMETERS['B2PLYP'][0], PARAMETERS['RSX-QIDH'][0]
TPSS = '0.6*HF + 0.4*MGGA_X_TPSS, 0.7*MGGA_C_TPSS'
LDA = '0.5*HF + 0.5*LDA, VWN'


class PerturbedMP2(Perturbed):
    """RI-MP2 energy on complex London orbitals. No response equations are used."""

    def __init__(self, mf, frozen=0, c_os=1., c_ss=1.):
        super().__init__(mf)
        self.frozen, self.c_os, self.c_ss = frozen, c_os, c_ss
        aux = df.make_auxmol(self.mol, AUX)
        low = np.linalg.inv(np.linalg.cholesky(aux.intor('int2c2e'))).T
        self.j3 = df.incore.aux_e2(self.mol, aux, 'int3c2e') @ low
        self.j3g = -df.incore.aux_e2(self.mol, aux, 'int3c2e_ig1', comp=3) @ low

    def e_corr(self, field=(0, 0, 0), operator=None):
        s, fock = self.hamiltonian(field, operator)
        j3 = self.j3+1j*np.einsum('x,xijP->ijP', field, self.j3g)
        b, gaps = [], []
        for f, n in zip(fock(self.density(field, operator)), self.mol.nelec):
            e, c = eigh(f, s)
            o = c[:, self.frozen:n]
            b.append(np.einsum('pa,pqP,qi->iaP', c[:, n:].conj(), j3, o, optimize=True))
            gaps.append(e[self.frozen:n, None]-e[n:])
        energy = 0
        for x, y, c, d in ((0, 1, self.c_os, 0), (0, 0, .5*self.c_ss, 1), (1, 1, .5*self.c_ss, 1)):
            k = np.einsum('iaP,jbP->iajb', b[x], b[y])
            t = k/(gaps[x][:, :, None, None]+gaps[y])
            energy += c*np.vdot(k-k.transpose(0, 3, 2, 1) if d else k, t).real
        return energy

    def mixed(self, b, operator, hb=8e-3, hm=8e-3):
        """Second derivative of the MP2 energy, extrapolated in both steps."""
        def second(x, y):
            return sum(p*q*self.e_corr(p*x*b, q*y*operator) for p in (1, -1)
                       for q in (1, -1))/(4*x*y)
        full, half = second(hb, hm), second(hb/2, hm/2)
        return half, (4*half-full)/3


CASES = [(WATER, None, 0, 1., 1., 0), (WATER, None, 0, 1.2, 1/3, 1), (NH2, None, 1, 1.2, .4, 1),
         (NH2, None, 1, 1., 1., 0), (WATER, B2PLYP, 0, .27, .27, 1),
         (NH2, B2PLYP, 1, .27, .27, 0), (NH2, LDA, 1, .3, .2, 1),
         (WATER, RSX, 0, .33, .33, 1), (NH2, TPSS, 1, .3, .2, 1),
         (WATER, TPSS, 0, .3, .2, 0)]


@pytest.mark.parametrize('atom,xc,spin,c_os,c_ss,frozen', CASES)
def test_finite_fields(atom, xc, spin, c_os, c_ss, frozen):
    mf = _run(atom, xc, spin, basis='sto-3g')
    options = dict(c_os=c_os, c_ss=c_ss, frozen=frozen, auxbasis=AUX, tol=1e-11)
    res = mp2_magnetic.shielding(mf, **options)
    bare = nmr.shielding(mf, tol=1e-11)
    ref = PerturbedMP2(mf, frozen, c_os, c_ss)
    assert abs(ref.e_corr()-res['e_corr']) < 1e-9
    b, m = np.array([.48, -.6, .64]), np.array([.36, .8, -.48])
    for a in (0, 1):
        pso = np.einsum('x,xij->ij', m, nmr._pso(mf.mol, mf.mol.atom_coord(a)))
        raw, best = ref.mixed(b, 1j*pso, *(2*[2e-3 if spin else 8e-3]))
        para = b @ (res['para']-bare['para'])[a] @ m
        assert abs(raw*nmr.PPM-para) < 5e-3*abs(para)
        assert abs(best*nmr.PPM-para) < 2e-4


@pytest.mark.parametrize('xc,frozen', [(None, 1), (None, 0), ('camb3lyp', 0), (TPSS, 1), (RSX, 1)])
def test_spin_orbit_finite_fields(xc, frozen):
    """g and orbital hyperfine tensors with an explicit spin-orbit operator i z s_z."""
    if xc == RSX:
        from pyscf import dft
        mf = dft.UKS(gto.M(atom=NH2, unit='bohr', spin=1, basis='sto-3g', verbose=0), xc=xc)
        mf.grids.atom_grid, mf.grids.prune = (30, 110), None
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
        assert mf.converged
    else:
        mf = _run(NH2, xc, 1, basis='sto-3g')
    options = dict(c_os=1.2, c_ss=.4, frozen=frozen, auxbasis=AUX, tol=1e-11)
    ref = PerturbedMP2(mf, frozen, 1.2, .4)
    mol, step = mf.mol, (2e-3, 2e-3)
    z = epr_response._spin_orbit(mf, *epr_response._densities(mf), 'exact')
    b, m = np.array([.48, -.6, .64]), np.array([.36, .8, -.48])
    # spin-orbit coupling is scaled by 1e4
    soc = 1e4j*.5*np.einsum('x,sxij->sij', m, z)

    g = mp2_magnetic.g_tensor(mf, **options)
    d = nmr._london_response(mf, np, *nmr._prepare(mf, 1e-11, 80, london=True)[1:3], 1e-11, 80, 4096)
    bare = 2*np.einsum('sapq,sbpq->ab', np.array(d.d1), z)
    parts = {k: x*1e-6/(.5*nist.G_ELECTRON/.5) for k, x in g.contributions.items()}
    corr = b @ (parts['soc_1e']+parts['soc_2e']-bare) @ m
    fd = 2e-4*ref.mixed(b, soc, *step)[1]
    # Tr[P^(1) h] of imaginary antisymmetric matrices is the sum over products
    assert abs(corr) > 1e-6
    assert abs(fd-corr) < 1e-5*abs(corr)+1e-10

    a = mp2_magnetic.hyperfine(mf, [0], **options)[0]
    e = mp2_magnetic.hyperfine(mf, [0], **{**options, 'c_os': 0., 'c_ss': 0.})[0]
    if xc != TPSS:
        ref0 = epr_response.hyperfine_soc(mf, [0], conv_tol=1e-11)
        assert abs(e['A_orb']-ref0.A[0]).max() < 1e-8
    pso = np.einsum('x,xij->ij', b, nmr._pso(mol, mol.atom_coord(0)))

    class Two(PerturbedMP2):
        """The spin-orbit operator takes the place of the magnetic field."""
        def e_corr(self, field=(0, 0, 0), operator=None):
            return super().e_corr((0, 0, 0), operator+field[0]*soc)
    ref.__class__ = Two
    fd = 1e-4*ref.mixed(np.array([1., 0, 0]), 1j*pso, *step)[1]
    unit = (.5*nist.G_ELECTRON*nist.ALPHA**2*.5*nist.E_MASS/nist.PROTON_MASS/.5
            * nist.HARTREE2J/nist.PLANCK*1e-6*a['g_N'])
    corr = m @ (a['A_orb']-e['A_orb']) @ b
    assert abs(corr) > 1e-5
    assert abs(fd*unit-corr) < 1e-5*abs(corr)+1e-8


@pytest.mark.parametrize('atom,xc,spin', [(WATER, None, 0), (NH2, None, 1), (NH2, B2PLYP, 1)])
def test_relaxed_density(atom, xc, spin):
    """First derivative of the MP2 energy for a random operator, and the hyperfine
    and field gradient integrals against quadrature-free identities."""
    mf = _run(atom, xc, spin, basis='sto-3g')
    options = dict(c_os=1.1, c_ss=.6, frozen=1, auxbasis=AUX, tol=1e-11)
    dm = mp2_magnetic.relaxed_density(mf, **options)-mf.make_rdm1()
    x = np.random.default_rng(3).normal(size=(2, *mf.get_ovlp().shape))
    x = x+x.swapaxes(1, 2)
    if not spin:
        x[1] = x[0]
        dm = np.array([dm, dm])/2
    ref = PerturbedMP2(mf, 1, 1.1, .6)
    d = [(ref.e_corr(operator=h*x)-ref.e_corr(operator=-h*x))/(2*h) for h in (4e-4, 2e-4)]
    assert abs((4*d[1]-d[0])/3-np.einsum('sij,sij->', dm, x)) < 1e-7


def test_open_shell_first_order_properties():
    """Relaxed densities in the field gradient and hyperfine operators."""
    mf = _run(NH2, None, 1)
    options = dict(frozen=1, auxbasis=AUX)
    dm = mp2_magnetic.relaxed_density(mf, **options)
    a = mp2_magnetic.hyperfine(mf, soc=None, **options)
    v = mp2_magnetic.efg(mf, **options)
    for k, (x, y) in enumerate(zip(a, v)):
        ao = mf.mol.eval_gto('GTOval', mf.mol.atom_coord(k)[None])[0]
        assert abs(ao @ (dm[0]-dm[1]) @ ao-x['rho_spin']) < 1e-10
        assert abs(np.trace(x['A_dip'])) < 1e-10 and abs(np.trace(y['V'])) < 1e-10
        # traceless dipolar operators from another integral
        ops = nmr._spin_operators(mf.mol, mf.mol.atom_coord(k))[1:]
        t = np.einsum('nij,ij->n', ops, dm[0]-dm[1])
        full = np.array([x['A_dip'][i, j] for i, j in nmr._SD])
        np.testing.assert_allclose(full/abs(full).max(), t/abs(t).max(), atol=1e-8)
        t = 2*np.einsum('nij,ij->n', ops, dm[0]+dm[1])
        np.testing.assert_allclose([-y['V_el'][i, j] for i, j in nmr._SD], t, atol=1e-8)


def test_limits():
    # no MP2 part, additivity of the scaled parts and closed-shell UHF
    mf = _run(WATER)
    options = dict(frozen=1, auxbasis=AUX)
    bare = nmr.shielding(mf)['total']
    r = [mp2_magnetic.shielding(mf, c_os=x, c_ss=y, **options)
         for x, y in ((0, 0), (1, 0), (0, 1), (1.2, .4))]
    assert abs(r[0]['total']-bare).max() < 1e-8 and abs(r[3]['scf']-bare).max() < 1e-8
    assert abs(1.2*r[1]['corr']+.4*r[2]['corr']-r[3]['corr']).max() < 1e-7
    assert abs(r[3]['corr']).max() > 1
    x, y = (mp2_magnetic.shielding(_run(WATER, unrestricted=u), c_os=1.2, c_ss=.4,
                                   **options) for u in (False, True))
    assert abs(x['corr']-y['corr']).max() < 1e-6 and abs(x['e_corr']-y['e_corr']) < 1e-9
    # one electron has no correlation part, two have no same-spin part
    h = scf.uhf.UHF(gto.M(atom='H', basis='6-31g', spin=1, verbose=0)).run(conv_tol=1e-12)
    h = mp2_magnetic.shielding(h, auxbasis=AUX)
    assert abs(h['corr']).max() < 1e-10
    h2 = _run('H .1 .2 .3; H .5 1.2 1.1', basis='6-31g**')
    x, y = (mp2_magnetic.shielding(h2, c_ss=c, auxbasis=AUX)['corr'] for c in (0., 1.))
    assert abs(x-y).max() < 1e-9 < 1e-3 < abs(x).max()


def test_closed_atom_is_diamagnetic():
    """Neon has only the Lamb term, the expectation value of 1/r."""
    mf = _run('Ne .3 -.2 .5')
    r = mp2_magnetic.shielding(mf, frozen=1, auxbasis=AUX)
    dm = mp2_magnetic.relaxed_density(mf, frozen=1, auxbasis=AUX)
    with mf.mol.with_rinv_origin(mf.mol.atom_coord(0)):
        lamb = nmr.PPM/3*np.einsum('ij,ij', mf.mol.intor('int1e_rinv'), dm)
    np.testing.assert_allclose(r['total'][0], lamb*np.eye(3), atol=1e-6)


@pytest.mark.parametrize('atom,xc,spin', [(WATER, None, 0), (NH2, None, 1),
                                         (WATER, RSX, 0), (NH2, TPSS, 1), (NH2, B2PLYP, 1)])
def test_translation_and_rotation(atom, xc, spin):
    options = dict(c_os=1.2, c_ss=.4, frozen=1, auxbasis=AUX)
    mol = gto.M(atom=atom, unit='bohr', spin=spin)
    a = _run(atom, xc, spin)
    rot = np.eye(3)
    if xc is None:
        rot = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
        rot *= np.linalg.det(rot)
    x = mol.atom_coords() @ rot.T+[3., -4., 5.]
    b = _run([[mol.atom_symbol(i), y] for i, y in enumerate(x)], xc, spin)
    r, s = (mp2_magnetic.shielding(f, **options) for f in (a, b))
    assert abs(rot @ r['total'] @ rot.T-s['total']).max() < 1e-5
    assert abs(rot @ r['dia'] @ rot.T-s['dia']).max() > 1e-3
    if spin:
        for mean in ('scf', 'relaxed'):
            g, h = (mp2_magnetic.g_tensor(f, mean_field=mean, **options) for f in (a, b))
            assert abs(rot @ g.shift_ppm @ rot.T-h.shift_ppm).max() < 1e-3
        p, q = (mp2_magnetic.hyperfine(f, [1], **options)[0]['A_total'] for f in (a, b))
        assert abs(rot @ p @ rot.T-q).max() < 1e-5


def test_batches(monkeypatch):
    mf = _run(NH2, None, 1)
    options = dict(c_os=1.2, c_ss=.4, frozen=([0], [1]), auxbasis=AUX)
    a = mp2_magnetic.shielding(mf, **options)
    monkeypatch.setattr(mp2_magnetic, '_WORDS', 1)
    monkeypatch.setattr(mp2_polar, '_WORDS', 1)
    b = mp2_magnetic.shielding(mf, **options)
    assert abs(a['total']-b['total']).max() < 1e-8


def test_errors():
    mf = _run(WATER)
    with pytest.raises(ValueError, match='magnetization'):
        mp2_magnetic.shielding(mf, magnetization=-1.)
    with pytest.raises(ValueError):
        mp2_magnetic.g_tensor(mf)
    with pytest.raises(NotImplementedError):
        mp2_magnetic.g_tensor(_run(NH2, None, 1), soc='spin-resolved')
    with pytest.raises(ValueError):
        mp2_magnetic.shielding(mf, [3])


def _require_gpu():
    cupy = pytest.importorskip('cupy')
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')


@pytest.mark.parametrize('atom,xc,spin', [(WATER, None, 0), (NH2, None, 1),
                                         (NH2, RSX, 1), (WATER, TPSS, 0), (NH2, TPSS, 1)])
def test_gpu(atom, xc, spin):
    _require_gpu()
    from electrolites import xc_omega
    xc_omega.apply()
    mf = _run(atom, xc, spin)
    gpu = mf.to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-8)
    options = dict(c_os=1.2, c_ss=.4, frozen=1, auxbasis=AUX)
    a, b = (mp2_magnetic.shielding(f, **options) for f in (mf, gpu))
    assert b['backend'] == 'gpu' and abs(a['total']-b['total']).max() < 1e-4
    a, b = (mp2_magnetic.shielding(f, origin='nuclear', **options) for f in (mf, gpu))
    assert b['backend'] == 'gpu' and abs(a['total']-b['total']).max() < 1e-4
    a, b = (np.array([x['V'] for x in mp2_magnetic.efg(f, **options)]) for f in (mf, gpu))
    assert abs(a-b).max() < 1e-6
    if spin:
        a, b = (mp2_magnetic.g_tensor(f, **options).shift_ppm for f in (mf, gpu))
        assert abs(a-b).max() < 1e-2
        a, b = (mp2_magnetic.hyperfine(f, [0], **options)[0]['A_total'] for f in (mf, gpu))
        assert abs(a-b).max() < 1e-3
        a, b = (mp2_magnetic.hyperfine_gauge(f, [1], **options).A for f in (mf, gpu))
        assert abs(a-b).max() < 1e-7


def test_gpu_double_hybrid_object():
    """A completed double hybrid supplies the spin scales, frozen core and auxiliary set."""
    _require_gpu()
    from electrolites.dhdft import DoubleHybrid
    mol = gto.M(atom=WATER, unit='bohr', basis='sto-3g', verbose=0)
    obj = DoubleHybrid(mol, 'B2PLYP', density_fit=False, frozen=1, ri_auxbasis=AUX)
    mf = obj._scf
    mf.grids.atom_grid, mf.grids.prune = (20, 50), None
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    obj.kernel()
    r = mp2_magnetic.shielding(obj)
    direct = mp2_magnetic.shielding(mf, frozen=1, auxbasis=AUX, c_os=.27, c_ss=.27)
    assert abs(r['e_corr']-obj.e_corr) < 1e-9 and r['backend'] == 'gpu'
    np.testing.assert_allclose(r['total'], direct['total'], atol=1e-7, rtol=0.)
    with pytest.raises(ValueError, match='settings'):
        mp2_magnetic.shielding(obj, c_os=.27)


@pytest.mark.parametrize('xc', [B2PLYP, TPSS])
def test_restricted_limit(xc):
    x, y = (mp2_magnetic.shielding(_run(WATER, xc, unrestricted=u),
                                   c_os=1.2, c_ss=.4, frozen=1, auxbasis=AUX)
            for u in (False, True))
    assert abs(x['e_corr']-y['e_corr']) < 1e-9
    np.testing.assert_allclose(x['corr'], y['corr'], atol=1e-6, rtol=0.)


def test_intersite_gauge():
    """Same spin density as the CC path, independent AO quadrature and energy slope."""
    from dataclasses import replace
    from electrolites import cc_magnetic

    mf = _run(NH2, spin=1, basis='sto-3g')
    options = dict(frozen=1, auxbasis=AUX, tol=1e-11)
    dm = mp2_magnetic.relaxed_density(mf, **options)
    r = mp2_magnetic.hyperfine_gauge(mf, [1], **options)
    state = cc_magnetic.solve(mf, frozen=1)
    # Match the AO density explicitly. The two correlation models need not agree.
    same = cc_magnetic.hyperfine_gauge(replace(state, dm=dm), [1])
    np.testing.assert_allclose(r.A, same.A, atol=1e-12)
    g = r.g_N[0]
    unit = (.5*nist.G_ELECTRON*nist.ALPHA**4*g*nist.E_MASS/nist.PROTON_MASS
            * nist.HARTREE2J/nist.PLANCK*1e-6/4)
    ops = epr_response.hyperfine_gauge_integrals(mf.mol, 1, np.eye(mf.mol.nao))
    grid = unit*np.einsum('xyij,ji->yx', ops, dm[0]-dm[1])
    np.testing.assert_allclose(r.A[0], grid, rtol=2e-5, atol=1e-7)
    assert abs(r.A[0]-r.A[0].T).max() > 1e-5
    op = np.einsum('y,x,xyij->ij', [.48, -.6, .64], [.36, .8, -.48], ops)
    ref = PerturbedMP2(mf, frozen=1)
    pert = np.array([op, -op])
    dd = dm-mf.make_rdm1()
    d = [(ref.e_corr(operator=h*pert)-ref.e_corr(operator=-h*pert))/(2*h)
         for h in (2e-3, 1e-3, 5e-4)]
    assert (d[1]-d[0])/(d[2]-d[1]) == pytest.approx(4., abs=.15)
    for coarse, fine in zip(d, d[1:]):
        assert abs((4*fine-coarse)/3-np.einsum('sij,sij->', dd, pert)) < 1e-8
    b = mp2_magnetic.hyperfine_gauge(mf, [1], charges=[14, 0, 2], g_factors={'H': g/2},
                                      nquad=150, **options)
    np.testing.assert_allclose(r.A, b.A, atol=1e-9)
    with pytest.raises(ValueError, match='nquad'):
        mp2_magnetic.hyperfine_gauge(mf, [1], nquad=0, **options)


def test_hyperfine_scaling_and_origin():
    """All hyperfine contributions use the same g and isotope convention."""
    mf = _run(NH2, spin=1, basis='sto-3g')
    options = dict(auxbasis=AUX, frozen=1)
    a = mp2_magnetic.hyperfine(mf, [0], **options)[0]
    b = mp2_magnetic.hyperfine(mf, [0], g_factor=2*nist.G_ELECTRON,
                                g_factors={0: -a['g_N']}, **options)[0]
    for key in ('A', 'A_iso', 'A_dip', 'A_orb', 'A_total'):
        np.testing.assert_allclose(b[key], -2*a[key], atol=1e-9)
    np.testing.assert_allclose(b['principal_dip'], np.linalg.eigvalsh(b['A_dip']))
    assert a['rho_spin'] == pytest.approx(b['rho_spin'])
    x = mp2_magnetic.g_tensor(mf, 'spin', **options)
    dm = mf.make_rdm1()
    p = epr_response._origin(mf.mol, dm.sum(0), dm[0]-dm[1], 'spin')
    y = mp2_magnetic.g_tensor(mf, p, **options)
    np.testing.assert_allclose(x.shift_ppm, y.shift_ppm, atol=1e-7)
    assert max(x.residual, a['residual']) < 1e-8
    null = mp2_magnetic.g_tensor(mf, 'spin', c_os=0., c_ss=0., **options)
    bare = epr_response.g_tensor(mf, 'spin', conv_tol=1e-10)
    np.testing.assert_allclose(null.shift_ppm, bare.shift_ppm, atol=1e-6)


def test_frozen_degeneracy():
    """Rotations inside a degenerate shell are valid, freezing only one p is not."""
    mf = _run('Ne .3 -.2 .5')
    opts = dict(auxbasis=AUX, points=[[1.2, 2.1, -.5]])
    a = mp2_magnetic.shielding(mf, frozen=1, **opts)
    p = np.where(abs(mf.mo_energy-mf.mo_energy[4]) < 1e-9)[0]
    assert len(p) == 3
    mf.mo_coeff[:, p] = mf.mo_coeff[:, p] @ np.array([[-20, 4, 22], [20, -10, 20],
                                                       [10, 28, 4]])/30
    b = mp2_magnetic.shielding(mf, frozen=1, **opts)
    np.testing.assert_allclose(a['total'], b['total'], atol=1e-8, rtol=0.)
    with pytest.raises(ValueError, match='degenerate'):
        mp2_magnetic.relaxed_density(mf, frozen=[0, p[0]], auxbasis=AUX)


def test_empty_active_spin():
    """Freeze all beta orbitals. Opposite-spin correlation then vanishes."""
    mf = _run(NH2, spin=1, basis='sto-3g')
    options = dict(frozen=([0], [0, 1, 2, 3]), auxbasis=AUX)
    r = mp2_magnetic.shielding(mf, **options)
    s = mp2_magnetic.shielding(mf, c_os=0., **options)
    assert abs(r['e_corr']) > 1e-6
    np.testing.assert_allclose(r['total'], s['total'], atol=1e-8)


@pytest.mark.parametrize('atom,spin', [(WATER, 0), (NH2, 1)])
def test_common_origin(atom, spin):
    """Check field and moment indices separately for a finite basis and a noncentral origin."""
    from pyscf import dft

    mf = _run(atom, spin=spin, basis='sto-3g')
    mol = mf.mol
    p, delta = np.array([.1, -.3, .4]), np.array([.5, -.3, .2])
    opts = dict(auxbasis=AUX, frozen=1, tol=1e-11)
    a, shifted = (mp2_magnetic.shielding(mf, [1], origin=o, **opts) for o in (p, p+delta))
    d = mp2_magnetic.relaxed_density(mf, **opts)
    if spin:
        d = d.sum(0)
    r = mol.atom_coord(1)
    # The integral of rho (r-R)/|r-R|^3 from integration by parts.
    with mol.with_rinv_origin(r):
        f = 2*np.einsum('xij,ij->x', mol.intor('int1e_iprinv', comp=3), d)
    change = -.5*nmr.PPM*(np.eye(3)*(f@delta)-np.outer(f, delta))
    np.testing.assert_allclose(shifted['dia'][0]-a['dia'][0], change, rtol=0., atol=1e-9)
    # Direct integration of (B x (r-O)) . (m x (r-R)) / (2 |r-R|^3).
    grid = dft.gen_grid.Grids(mol)
    grid.atom_grid = (100, 590)
    grid.prune = None
    grid.build()
    rho = dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, grid.coords), d)
    u, v = grid.coords-r, grid.coords-p
    t = (u.T*(grid.weights*rho/np.linalg.norm(u, axis=1)**3)) @ v
    quad = .5*nmr.PPM*(np.eye(3)*t.trace()-t)
    np.testing.assert_allclose(a['dia'][0], quad, atol=1e-4, rtol=0.)
    assert abs(quad-quad.T).max() > 1.

    # No London phases in this energy. Perturb the ordinary SCF and
    # complex MP2 integrals with the orbital Zeeman and PSO operators.
    with mol.with_common_orig(p):
        field = -.5j*mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    b, m = np.array([.48, -.6, .64]), np.array([.36, .8, -.48])
    pso = 1j*np.einsum('x,xij->ij', m, nmr._pso(mol, r))

    class Common(PerturbedMP2):
        def e_corr(self, field_strength, operator):
            f = np.einsum('x,xij->ij', field_strength, field)
            return super().e_corr(operator=operator+f)

    ref = Common(mf, frozen=1)
    step = 2e-3 if spin else 8e-3
    fd = nmr.PPM*ref.mixed(b, pso, step, step)[1]
    bare = mp2_magnetic.shielding(mf, [1], origin=p, c_os=0., c_ss=0., **opts)
    corr = a['para'][0]-bare['para'][0]
    assert abs(b @ corr @ m-fd) < 2e-4
    assert abs(m @ corr @ b-fd) > 1e-3
    if not spin:
        with pytest.raises(ValueError, match='spin'):
            mp2_magnetic.shielding(mf, [1], origin='spin', **opts)


@pytest.mark.parametrize('name', ['h2co-mp2-fc', 'h2co-mp2-nuclear-rot', 'nh2-mp2-spin',
                                  'nh2-mp2-ae'])
def test_orca_controls(name):
    """Retain the raw ORCA tensor disagreement and the conventions that explain it."""
    import json
    from benchmarks.mp2_magnetic import DATA, compare

    x = compare(name, json.loads(DATA.read_text())[name])
    assert x['e_corr'] < 2e-8 and x['total'] < 8e-4
    assert x['dia'] < 1e-4 and x['para'] < 8e-4 and x['efg'] < 5e-6
    if 'dia_raw' in x:
        assert x['dia_raw'] > 10 and x['total_raw'] > 10 and x['para_transposed'] > 10
    if 'scf_spin_bohr' in x:
        assert x['scf_spin_bohr'] > .3 and x['rel_ao_abs_bohr'] > .04
        assert x['scf_ao_abs_bohr'] < 2e-6
        assert x['quadrature'] < 2e-5 and x['displacement'] < 1e-10
    if 'A_orb' in x:
        assert x['A_dia'] < 6e-5 and x['A_orb'] < 6e-5
        assert x['A_iso'] < 5e-4 and x['A_dip'] < 4e-4
        assert max(x['g_gauge_1e'], x['g_soc_1e'], x['g_soc_2e'], x['g_mass']) < .08
        assert x['g_Zeff'] < .08 and x['g_full_2e_vs_Zeff'] > 100


@pytest.mark.parametrize('xc,spin', [(LDA, 0), (B2PLYP, 0), (B2PLYP, 1),
                                      (TPSS, 0), (TPSS, 1), (PARAMETERS['PR2SCAN50'][0], 0)])
def test_explicit_xc_kernel(xc, spin):
    """Direct mixed difference of the complex XC Fock matrix and a real density source.

    Both the London orbitals and their gradients carry the full complex
    phase in Perturbed.xc. Only first derivatives of the functional enter
    that reference, while LondonTau.kernel uses its second derivatives.
    """
    from electrolites._london_tau import LondonTau

    mf = _run(NH2 if spin else WATER, xc, spin, basis='sto-3g')
    ref = Perturbed(mf)
    xc_grid = LondonTau(mf, np, block_size=331)
    rng = np.random.default_rng(20)
    p = xc_grid.dm
    # Keep the real source in the occupied space for positive grid density.
    q = p @ rng.normal(scale=.08, size=p.shape) @ p
    q = q+q.swapaxes(-1, -2)
    d = rng.normal(scale=.05, size=(len(p), 3, *p.shape[1:])) @ p[:, None]
    d = d-d.swapaxes(-1, -2)
    b = np.array([.48, -.6, .64])
    imag = np.einsum('x,sxij->sij', b, d)
    for london in (True, False):
        field = b if london else np.zeros(3)

        def mixed(h):
            def v(sign):
                dm = p+sign*h*q+1j*h*imag
                if not spin:
                    dm = np.repeat(dm*.5, 2, axis=0)
                return ref.xc(dm, h*field)[1].imag[:len(p)]
            return (v(1)-v(-1))/(2*h*h)

        a = np.einsum('x,sxij->sij', b, xc_grid.kernel(q, d, london))
        if not london and mf._numint._xc_type(xc) != 'MGGA':
            assert abs(a).max() == 0
        else:
            assert abs(a).max() > 1e-7
        large, small = mixed(4e-3), mixed(2e-3)
        np.testing.assert_allclose(a, (4*small-large)/3, atol=2e-8, rtol=1e-6)


@pytest.mark.parametrize('spin', [0, 1])
def test_xc_response_translation(spin):
    """Translating the London pair adds its phase times the ordinary GGA response."""
    import copy
    from electrolites._london_tau import LondonTau

    mf = _run(NH2 if spin else WATER, B2PLYP, spin, basis='sto-3g')
    xc = LondonTau(mf, np)
    p = xc.dm
    q = p @ np.random.default_rng(143).normal(scale=.08, size=p.shape) @ p
    q = q+q.swapaxes(-1, -2)
    ni = mf._numint
    if spin:
        v = ni.nr_uks_fxc(mf.mol, mf.grids, mf.xc, p, q, hermi=1)
    else:
        v = ni.nr_rks_fxc(mf.mol, mf.grids, mf.xc, p[0], q[0], hermi=1)[None]
    t = np.array([3., -4., 5.])
    moved = copy.copy(mf)
    moved.mol = mf.mol.set_geom_(mf.mol.atom_coords()+t, unit='bohr', inplace=False)
    moved.grids = copy.copy(mf.grids)
    moved.grids.coords = mf.grids.coords+t
    d1 = np.zeros((len(p), 3, *p.shape[1:]))
    diff = LondonTau(moved, np).kernel(q, d1)-xc.kernel(q, d1)
    r = xc.centers.T
    phase = .5*np.cross(r[:, None]-r[None], t).transpose(2, 0, 1)
    assert abs(diff).max() > 1e-5
    np.testing.assert_allclose(diff, v[:, None]*phase, atol=5e-12, rtol=1e-11)


def test_rsh_orca_single_site_controls():
    """In ORCA's RSX-QIDH results the discrepancy follows position in the request."""
    import json
    from benchmarks.mp2_magnetic_noc import DATA, compare

    errors = compare('rsxqidh', json.loads(DATA.read_text()))
    assert max(np.nanmax(e[0]) for e in errors.values()) < 6e-5
    for i, name in enumerate(('N', 'H1', 'H2')):
        assert errors[name][1, i] < 6e-5
        assert errors['combined'][1, i] > .01
    assert errors['all'][1, 0] < 6e-5 and min(errors['all'][1, 1:]) > .01
    assert errors['H'][1, 1] < 6e-5 and errors['H'][1, 2] > .01
    assert errors['H-swap'][1, 2] < 6e-5 and errors['H-swap'][1, 1] > .01


def test_orca_double_hybrid_translation():
    """Full XC derivative restores translational invariance of the orbital shielding."""
    import json
    from benchmarks.mp2_magnetic_diagnostics import DH_DATA, shielding

    archive = json.loads(DH_DATA.read_text())
    x, y = (shielding(name, archive[name], (45, 230))
            for name in ('h2co-b2plyp', 'h2co-b2plyp-shift'))
    assert abs(x['full']-y['full']).max() < 5e-5
    assert abs(x['orca']-y['orca']).max() > .18
    assert abs(x['half_error']-y['half_error']).max() < 1e-4


def test_orca_dh_scales():
    import json
    from benchmarks.mp2_magnetic import DH_CASES, DH_DATA, deck, reference

    archive = json.loads(DH_DATA.read_text())
    assert archive.keys() == DH_CASES.keys()
    for name, data in archive.items():
        assert deck(name) == data['input']
        params = PARAMETERS[DH_CASES[name][1]]
        expected = (1., 1.) if name.endswith('-native') else params[1:]
        np.testing.assert_allclose([data['c_os'], data['c_ss']], expected, rtol=0., atol=1e-12)
    scaled = archive['nh2-wb2gpplyp']
    native = archive['nh2-wb2gpplyp-native']
    assert scaled['e_scf'] == pytest.approx(native['e_scf'], abs=1e-10, rel=0)
    assert scaled['e_corr']/native['e_corr'] == pytest.approx(.36, abs=1e-9, rel=0)
    with pytest.raises(ValueError, match='scale mismatch'):
        reference('nh2-wb2gpplyp', ref=dict(scaled, c_os=1.))
