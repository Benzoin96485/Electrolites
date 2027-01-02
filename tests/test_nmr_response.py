"""NMR shieldings and couplings against finite magnetic perturbations and exact limits."""
import numpy as np
import pytest
from pyscf import dft, gto, lib, scf
from pyscf.data import nist
from scipy.linalg import eigh

from electrolites import nmr

WATER = 'O 0 0 0; H 0 -1.43 1.11; H .19 1.43 1.11'
NH2 = 'N .1 0 0; H 0 -1.51 1.13; H .19 1.51 1.13'


def _run(atom, xc=None, spin=0, basis='6-31g', unrestricted=False, **kwargs):
    mol = gto.M(atom=atom, unit='bohr', basis=basis, spin=spin, verbose=0, **kwargs)
    if xc is None:
        mf = (scf.UHF if spin or unrestricted else scf.RHF)(mol)
    else:
        mf = (dft.UKS if spin or unrestricted else dft.RKS)(mol)
        mf.xc = xc
        mf.grids.atom_grid = (20, 50)
        mf.grids.prune = None
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    assert mf.converged
    return mf


class Perturbed:
    """Complex spin-unrestricted SCF with explicit four-index integrals.

    A magnetic field enters through London orbitals, exactly on the grid and
    through first order in the analytic integrals. A static operator per
    spin represents a nuclear moment. No response equations are used.
    """

    def __init__(self, mf):
        self.mf, mol = mf, mf.mol
        self.mol = mol
        dm = np.asarray(mf.make_rdm1())
        self.dm0 = np.array([dm, dm])/2 if dm.ndim == 2 else dm
        self.kind, omega, alpha, hyb = 'HF', 0, 1, 1
        if hasattr(mf, 'xc'):
            self.kind = mf._numint._xc_type(mf.xc)
            omega, alpha, hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc)
        self.terms = [(hyb, 0.)]+([(alpha-hyb, omega)] if omega else [])
        self.integrals = {}
        for w in {t[1] for t in self.terms} | {0.}:
            with mol.with_range_coulomb(w):
                g = -mol.intor('int2e_ig1', comp=3)
                self.integrals[w] = mol.intor('int2e'), g+g.transpose(0, 3, 4, 1, 2)
        self.h1 = -(.5*mol.intor('int1e_giao_irjxp', 3) + mol.intor('int1e_ignuc', 3)
                    + mol.intor('int1e_igkin', 3))
        self.s1 = -mol.intor('int1e_igovlp', 3)
        self.centers = mol.atom_coords()[[a[0] for a in mol.ao_labels(fmt=None)]]

    def xc(self, dm, field, potential=True):
        """Energy and potential of rho, grad rho and tau - |j|^2/(2 rho)."""
        mf = self.mf
        r, w = mf.grids.coords, mf.grids.weights
        ao = dft.numint.eval_ao(self.mol, r, deriv=1)
        phase = np.exp(-.5j*np.einsum('x,gix->gi', field, np.cross(self.centers, r[:, None])))
        a = .5*np.cross(field, r[:, None]-self.centers)
        f = phase*ao[0]
        pf = phase*(-1j*ao[1:4] + a.transpose(2, 0, 1)*ao[0])
        rho, current = [], []
        for d in dm:
            fd, pd = f @ d, pf @ d
            n = np.einsum('gi,gi->g', fd, f.conj()).real
            z = np.einsum('gi,xgi->xg', fd, pf.conj())
            j = z.real
            t = .5*np.einsum('xgi,xgi->g', pd, pf.conj()).real - .5*(j*j).sum(0)/n
            rho.append(np.vstack((n, 2*z.imag, t)))
            current.append(j)
        rho = np.array(rho)
        n = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[self.kind]
        arg = rho[:, 0] if n == 1 else rho[:, :n]
        e, v = mf._numint.eval_xc_eff(mf.xc, arg, deriv=1, xctype=self.kind, spin=1)[:2]
        energy = w @ (e*rho[:, 0].sum(0))
        if not potential:
            return energy
        out = []
        for s, u in enumerate(v.reshape(2, n, -1)*w):
            half = .5*u[0, :, None]*f
            if n > 1:
                half = half + 1j*np.einsum('xg,xgi->gi', u[1:4], pf)
            m = f.conj().T @ half
            if n == 5:
                x, j = rho[s, 0], current[s]
                m += .25*np.einsum('xgi,g,xgj->ij', pf.conj(), u[4], pf)
                m += f.conj().T @ (.25*(u[4]*(j*j).sum(0)/x**2)[:, None]*f)
                m -= .5*f.conj().T @ np.einsum('xg,xgi->gi', u[4]*j/x, pf)
            out.append(m+m.conj().T)
        return energy, np.array(out)

    def hamiltonian(self, field=(0, 0, 0), operator=None):
        """Overlap matrix and the Fock matrices as a function of the spin densities."""
        field = np.asarray(field, dtype=float)
        h = self.mf.get_hcore()+1j*np.einsum('x,xij->ij', field, self.h1)
        s = self.mf.get_ovlp()+1j*np.einsum('x,xij->ij', field, self.s1)
        eri = {w: g+1j*np.einsum('x,xijkl->ijkl', field, g1)
               for w, (g, g1) in self.integrals.items()}

        def fock(dm):
            f = np.array([h, h])+np.einsum('ijkl,lk->ij', eri[0.], dm.sum(0))
            for c, w in self.terms:
                f -= c*np.einsum('ijkl,sjk->sil', eri[w], dm)
            if self.kind != 'HF':
                f += self.xc(dm, field)[1]
            return f if operator is None else f+operator
        return s, fock

    def density(self, field=(0, 0, 0), operator=None):
        s, fock = self.hamiltonian(field, operator)
        dm, diis = self.dm0.astype(complex), lib.diis.DIIS()
        diis.space = 10
        for it in range(100):
            f = fock(dm)
            err = f @ dm @ s
            err -= err.conj().transpose(0, 2, 1)
            size = abs(err).max()
            if size < 2e-12 or (size < 2e-10 and it > 40):
                return dm
            # near the solution plain iterations avoid the noise of the extrapolation
            if size > 1e-8:
                f = diis.update(f, err)
            dm = []
            for x, n in zip(f, self.mol.nelec):
                c = eigh(x, s)[1][:, :n]
                dm.append(c @ c.conj().T)
            dm = np.array(dm)
        raise RuntimeError(f'unconverged perturbed SCF, {size:.1e}')


def _richardson(f, h):
    """Central differences at two steps, with their extrapolation."""
    d = [(f(x)-f(-x))/(2*x) for x in (h, h/2)]
    return d[1], (4*d[1]-d[0])/3


SHIELDING = [(WATER, None, 0), (WATER, 'hse06', 0), (NH2, 'camb3lyp', 1), (WATER, 'lc_blyp', 0),
             (WATER, 'tpss', 0), (NH2, 'tpssh', 1)]


@pytest.mark.parametrize('atom,xc,spin', SHIELDING)
def test_shielding_finite_field(atom, xc, spin):
    mf = _run(atom, xc, spin, basis='sto-3g')
    res = nmr.shielding(mf, tol=1e-11)
    ref = Perturbed(mf)
    direction = np.array([.48, -.6, .64])
    moments = np.array([nmr._pso(mf.mol, r) for r in mf.mol.atom_coords()])

    def moment(b):
        d = ref.density(b*direction).sum(0)
        return -np.einsum('ij,axji->ax', d.imag, moments)
    coarse, fine = _richardson(moment, 1e-3 if spin else 8e-3)
    para = np.einsum('b,abx->ax', direction, res['para'])
    assert abs(coarse*nmr.PPM-para).max() < 1e-2*max(1, abs(para).max()/100)
    assert abs(fine*nmr.PPM-para).max() < 2e-5*max(1, abs(para).max()/10)


@pytest.mark.parametrize('xc', ['tpssh', 'pbe'])
def test_perturbed_functional_is_variational(xc):
    """The reference potential is the derivative of its own energy at a finite field."""
    ref = Perturbed(_run(NH2, xc, 1, basis='sto-3g'))
    rng = np.random.default_rng(2)
    field, n = np.array([.03, -.05, .04]), ref.mol.nao
    x = rng.normal(size=(2, n, n))+1j*rng.normal(size=(2, n, n))
    x = .02*(x+x.conj().transpose(0, 2, 1))
    dm = ref.dm0 + .02*np.eye(n) + .1*x @ ref.dm0 @ x
    v = ref.xc(dm, field)[1]
    fd = _richardson(lambda h: ref.xc(dm+h*x, field, False), 2e-3)[1]
    assert abs(fd-np.einsum('sij,sji->', v, x).real) < 1e-8


COUPLING = [(WATER, 'camb3lyp', 0), (NH2, None, 1), (NH2, 'camb3lyp', 1), (NH2, 'tpssh', 1)]


@pytest.mark.parametrize('atom,xc,spin', COUPLING)
def test_coupling_finite_moment(atom, xc, spin):
    """Every electronic term from explicit moments on the second nucleus."""
    mf = _run(atom, xc, spin, basis='sto-3g')
    _check_coupling(mf, Perturbed(mf))


def _check_coupling(mf, ref):
    q = nmr.spin_spin(mf, [(0, 1)], tol=1e-11)
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
    unit *= 1e-19/nist.NUC_MAGNETON**2
    a, b = mf.mol.atom_coords()[:2]
    m = np.array([.48, -.6, .64])
    sign = np.array([1, -1])

    pa, pb = nmr._pso(mf.mol, a), nmr._pso(mf.mol, b)
    op = 1j*np.einsum('x,xij->ij', m, pb)*np.ones((2, 1, 1))

    def pso(h):
        d = ref.density(operator=h*op).sum(0)
        return np.einsum('xij,ji->x', 1j*pa, d).real
    assert abs(_richardson(pso, .02)[1]*unit-q['K']['pso'][0] @ m).max() < 1e-5

    full = np.zeros((2, 3, 3, mf.mol.nao, mf.mol.nao))
    contact = []
    for k, r in enumerate((a, b)):
        ops = nmr._spin_operators(mf.mol, r)
        contact.append(ops[0])
        for n, (x, w) in enumerate(nmr._SD):
            full[k, x, w] = full[k, w, x] = ops[n+1]
        for x in range(3):
            full[k, x, x] += ops[0]
    total = 0
    for w in range(3):
        op = np.einsum('x,xij->ij', m, full[1, :, w])*sign[:, None, None]

        def spin_moment(h):
            d = ref.density(operator=h*op)
            return np.einsum('xij,ji->x', full[0, :, w], d[0]-d[1]).real
        total = total+np.array(_richardson(spin_moment, .002))*unit
    k = q['K']
    analytic = (k['fc']+k['sd']+k['fc_sd'])[0] @ m
    size = abs(analytic).max()
    assert abs(total[0]-analytic).max() < 1e-3*size
    assert abs(total[1]-analytic).max() < 1e-5*size

    def contact_moment(h):
        d = ref.density(operator=h*contact[1]*sign[:, None, None])
        return np.einsum('ij,ji->', contact[0], d[0]-d[1]).real
    fc = _richardson(contact_moment, .002)[1]*unit
    assert abs(fc-q['K_iso']['fc'][0]) < 1e-5*size
    assert np.allclose(k['total'], sum(v for t, v in k.items() if t != 'total'))
    return q, fc


def test_operators_and_dso_on_a_grid():
    """Contact, dipolar and diamagnetic operators against direct quadrature."""
    mf = _run(WATER, basis='6-31g')
    mol = mf.mol
    dm = mf.make_rdm1()
    grids = dft.gen_grid.Grids(mol)
    grids.level = 6
    grids.build()
    ao = dft.numint.eval_ao(mol, grids.coords)
    rho = np.einsum('gi,ij,gj->g', ao, dm, ao)*grids.weights
    d = grids.coords-mol.atom_coords()[:, None]
    r = np.linalg.norm(d, axis=2)
    for a in range(mol.natm):
        ops = nmr._spin_operators(mol, mol.atom_coord(a))
        t = .5*(3*np.einsum('gx,gy->gxy', d[a], d[a])/r[a, :, None, None]**5
                - np.eye(3)/r[a, :, None, None]**3)
        t = np.einsum('g,gxy->xy', rho, t)
        got = np.einsum('nij,ji->n', ops[1:], dm)
        assert abs(got-[t[x, w] for x, w in nmr._SD]).max() < 2e-4
        assert abs(ops[1:4].sum(0)).max() < 1e-10
        # contact: 1/2 8 pi/3 rho(R)
        n0 = mol.eval_gto('GTOval', mol.atom_coord(a)[None])[0]
        assert np.isclose(np.sum(ops[0]*dm), 4*np.pi/3*(n0 @ dm @ n0))
    q = nmr.spin_spin(mf, [(0, 1), (1, 2)], terms=['dso'], g_factors={0: 1, 1: 1, 2: 1})
    e = nmr.spin_spin(mf, [(0, 1), (1, 2)], terms=['dso'], nquad=160)
    assert abs(q['K']['dso']-e['K']['dso']).max() < 1e-7
    field = d/r[:, :, None]**3
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4*1e-19
    for (a, b), k in zip(q['pairs'], q['K']['dso']):
        # (e_x x r_A).(e_y x r_B)
        ref = np.einsum('g,gxk,gyk->xy', rho, np.cross(np.eye(3), field[a][:, None]),
                        np.cross(np.eye(3), field[b][:, None]))
        assert abs(ref*unit/nist.NUC_MAGNETON**2-k).max() < 1e-4


@pytest.mark.parametrize('xc', [None, 'camb3lyp', 'tpssh'])
def test_closed_shell_and_gauge_origin(xc):
    mf = _run(WATER, xc)
    res, q = nmr.shielding(mf), nmr.spin_spin(mf)
    u = _run(WATER, xc, unrestricted=True)
    ru, qu = nmr.shielding(u), nmr.spin_spin(u)
    assert abs(res['total']-ru['total']).max() < 1e-5
    assert all(abs(q['K'][t]-qu['K'][t]).max() < 1e-5 for t in q['K'])
    # The gauge origin is the coordinate origin, London orbitals remove it.
    shifted = gto.M(atom=WATER, unit='bohr').atom_coords()+[3., -4., 5.]
    s = _run([[a, r] for a, r in zip('OHH', shifted)], xc)
    rs = nmr.shielding(s)
    assert abs(res['dia']-rs['dia']).max() > 1e-3 or xc is None
    assert abs(res['total']-rs['total']).max() < 1e-5


def test_range_separation_limits():
    """The long-range part vanishes for omega -> 0 and is complete for large omega."""
    def both(xc):
        mf = _run(NH2, xc, 1)
        return nmr.shielding(mf)['total'], nmr.spin_spin(mf, [(0, 1), (1, 2)])['K']['total']
    limits = {'low': ('.2*SR_HF(.00001)+.8*LR_HF(.00001)+.5*pbe,pbe', '.2*HF+.5*pbe,pbe'),
              'high': ('.2*SR_HF(100000)+.8*LR_HF(100000)+.5*pbe,pbe', '.8*HF+.5*pbe,pbe')}
    for rsh, hybrid in limits.values():
        for x, y in zip(both(rsh), both(hybrid)):
            assert abs(x-y).max() < 2e-4*max(1, abs(y).max()/100)


def test_points_ghosts_and_nics():
    h = 1.1*np.array([[np.cos(a), np.sin(a), 0] for a in np.arange(3)*2*np.pi/3])
    atoms = [['C', 1.35*x] for x in h]+[['H', 3.2*x] for x in h]
    rot = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    rot *= np.linalg.det(rot)
    mf = _run([[a, rot @ x] for a, x in atoms], basis='sto-3g', charge=1)
    r = nmr.nics(mf, [0, 1, 2], heights=(-1., 0., 1.))
    assert abs(abs(r['normal'] @ rot[:, 2])-1) < 1e-10
    assert abs(r['center']).max() < 1e-10
    assert np.isclose(r['iso'][0], r['iso'][2]) and np.isclose(r['zz'][0], r['zz'][2])
    assert np.allclose(3*r['iso'], r['zz']+2*r['in_plane'])
    # A nucleus is a point, and a ghost atom without overlap changes nothing.
    on = nmr.shielding(mf, points=mf.mol.atom_coords()[:2])
    assert abs(on['total']-nmr.shielding(mf, [0, 1])['total']).max() < 1e-10
    ghost = [[a, rot @ x] for a, x in atoms]+[['ghost-H', r['coords'][2]]]
    g = _run(ghost, basis={'C': 'sto-3g', 'H': 'sto-3g', 'ghost-H': [[0, [1e8, 1]]]}, charge=1)
    assert abs(-nmr.shielding(g, [6])['total'][0]-r['tensor'][2]).max() < 1e-3
    # Far away the ring is an anisotropic point dipole. Its isotropic shift
    # varies as 3 cos^2 - 1 and averages to zero over three orthogonal axes.
    far = nmr.shielding(mf, points=60*rot.T)['isotropic']
    assert abs(far.sum()) < .02*abs(far[2]) and abs(far[2]+2*far[0]) < .02*abs(far[2])


def test_analyze():
    axes = np.linalg.qr(np.random.default_rng(1).normal(size=(3, 3)))[0]
    anti = np.array([[0, .3, -.2], [-.3, 0, .1], [.2, -.1, 0]])
    a = nmr.analyze(axes @ np.diag([10., 40., 130.]) @ axes.T+anti, axes[:, 2]*4)
    assert np.allclose(a['principal'], [10, 40, 130])
    assert np.allclose([a['isotropic'], a['span'], a['skew'], a['anisotropy'], a['zz'],
                        a['in_plane']], [60, 120, .5, 105, 130, 25])
    assert np.allclose(a['antisymmetric'], [.1, .2, .3])


@pytest.mark.parametrize('spin', [.5, 1.5])
def test_paramagnetic_shielding_from_boltzmann_populations(spin):
    """Mixed derivative of the free energy of B.g.S + S.A.I with a classical moment."""
    rng = np.random.default_rng(3)
    a, g = 40*rng.normal(size=(3, 3)), 2*np.eye(3)+.2*rng.normal(size=(3, 3))
    temp, gn = 310., 5.5856947
    m = np.arange(spin, -spin-1, -1)
    up = np.diag(np.sqrt(spin*(spin+1)-m[1:]*(m[1:]+1)), 1)
    s = np.array([(up+up.T)/2, (up-up.T)/2j, np.diag(m)])
    kt = nist.BOLTZMANN*temp

    def energy(b, i):
        """b in tesla, i dimensionless"""
        field = nist.BOHR_MAGNETON*b @ g + a @ i*1e6*nist.PLANCK
        e = np.linalg.eigvalsh(np.einsum('x,xij->ij', field, s))/kt
        return -np.log(np.exp(-e).mean())
    out = np.zeros((3, 3))
    hb, hi = 5., 2e3
    for x, y in np.ndindex(3, 3):
        eb, ei = np.eye(3)[x]*hb, np.eye(3)[y]*hi
        out[x, y] = (energy(eb, ei)-energy(eb, -ei)-energy(-eb, ei)+energy(-eb, -ei))/(4*hb*hi)
    # E = -g_N mu_N B.(1 - sigma).I
    out *= kt/(gn*nist.NUC_MAGNETON)*1e6
    got = nmr.paramagnetic_shielding(a, gn, temp, spin=spin, g=g)
    assert abs(out/got-1).max() < 1e-3


def test_rejections():
    mf = _run(WATER, basis='sto-3g')
    for kwargs in (dict(points=[[0, 0]]), dict(atoms=[3]), dict(atoms=[0], points=[0, 0, 0]),
                   dict(tol=0)):
        with pytest.raises(ValueError):
            nmr.shielding(mf, **kwargs)
    for kwargs in (dict(pairs=[(0, 0)]), dict(terms=['xx']), dict(nquad=0)):
        with pytest.raises(ValueError):
            nmr.spin_spin(mf, **kwargs)
    with pytest.raises(ValueError):
        nmr.nics(mf, [0, 1])
    with pytest.raises(ValueError, match='charge'):
        nmr.shielding(mf, points=[0., 0., 0.], magnetization='charge')
    with pytest.raises(NotImplementedError):
        nmr.shielding(scf.ROHF(gto.M(atom=NH2, spin=1, verbose=0)).run())
    with pytest.raises(ValueError):
        nmr.paramagnetic_shielding(np.eye(3), 5.6, 0.)
