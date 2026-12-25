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
         (WATER, B2PLYP, 0, .27, .27, 1), (NH2, B2PLYP, 1, .27, .27, 0),
         (WATER, RSX, 0, .33, .33, 1), (NH2, TPSS, 1, .3, .2, 1), (WATER, TPSS, 0, .3, .2, 0)]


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


@pytest.mark.parametrize('xc,frozen', [(None, 1), ('camb3lyp', 0), (TPSS, 1)])
def test_spin_orbit_finite_fields(xc, frozen):
    """g and orbital hyperfine tensors with an explicit spin-orbit operator i z s_z."""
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


@pytest.mark.parametrize('atom,xc,spin', [(WATER, None, 0), (NH2, B2PLYP, 1)])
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
    for xc in (None, B2PLYP, TPSS):
        x, y = (mp2_magnetic.shielding(_run(WATER, xc, unrestricted=u), c_os=1.2, c_ss=.4,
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


@pytest.mark.parametrize('atom,xc,spin', [(WATER, RSX, 0), (NH2, None, 1), (NH2, TPSS, 1)])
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
    if xc is None:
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
    with pytest.raises(NotImplementedError):
        mp2_magnetic.shielding(mf.density_fit().run())
    with pytest.raises(ValueError):
        mp2_magnetic.g_tensor(mf)
    with pytest.raises(NotImplementedError):
        mp2_magnetic.g_tensor(_run(NH2, None, 1), soc='spin-resolved')
    with pytest.raises(ValueError):
        mp2_magnetic.shielding(mf, [3])


@pytest.mark.parametrize('atom,xc,spin', [(WATER, None, 0), (NH2, RSX, 1), (WATER, TPSS, 0)])
def test_gpu(atom, xc, spin):
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    from electrolites import xc_omega
    xc_omega.apply()
    mf = _run(atom, xc, spin)
    gpu = mf.to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-8)
    options = dict(c_os=1.2, c_ss=.4, frozen=1, auxbasis=AUX)
    a, b = (mp2_magnetic.shielding(f, **options) for f in (mf, gpu))
    assert b['backend'] == 'gpu' and abs(a['total']-b['total']).max() < 1e-4
    a, b = (np.array([x['V'] for x in mp2_magnetic.efg(f, **options)]) for f in (mf, gpu))
    assert abs(a-b).max() < 1e-6
    if spin:
        a, b = (mp2_magnetic.g_tensor(f, **options).shift_ppm for f in (mf, gpu))
        assert abs(a-b).max() < 1e-2
        a, b = (mp2_magnetic.hyperfine(f, [0], **options)[0]['A_total'] for f in (mf, gpu))
        assert abs(a-b).max() < 1e-3
