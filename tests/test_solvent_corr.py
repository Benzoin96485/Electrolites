"""Correlation methods in a polarizable continuum (docs/M3_SOLVENT_CORR.md)."""
import numpy as np
import pytest
from pyscf import ao2mo, cc, dft, gto, mcscf, mp, qmmm, scf
from pyscf.solvent.pcm import PCM

from electrolites import cas_pcm, cc_family, cc_triples, eda_nocv, oomp2, rpa
from electrolites import solvent_corr as sc

WATER = 'O 0 0 0; H .1 .75 .52; H 0 -.78 .6'
NH2 = 'N 0 0 0; H 0 .802 .614; H .1 -.803 .617'
B2PLYP = '.53*HF + .47*B88, .73*LYP'


def pcm(mol, method='C-PCM', eps=78.3553):
    s = PCM(mol)
    s.set(method=method, eps=eps, lebedev_order=11, surface_discretization_method='ISWIG')
    return s


def run(mol, method='C-PCM', xc=None, eps=78.3553, uhf=False, vacuum=False, fit=None):
    uhf = uhf or mol.spin
    if xc is None:
        mf = (scf.UHF if uhf else scf.RHF)(mol)
    else:
        mf = (dft.UKS if uhf else dft.RKS)(mol, xc=xc)
        mf.grids.level, mf.grids.prune = 0, None
    if fit:
        mf = mf.density_fit(auxbasis=fit)
    if not vacuum:
        mf = mf.PCM(pcm(mol, method, eps))
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-13, 1e-8, 200
    mf.run()
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def water():
    return run(gto.M(atom=WATER, basis='6-31g', verbose=0))


@pytest.fixture(scope='module')
def nh2():
    return run(gto.M(atom=NH2, spin=1, basis='6-31g', verbose=0), 'IEF-PCM')


# ------------------------------------------------ determinant reference
class Determinants:
    """Projected CCSD with explicit matrices in the Fock space."""

    def __init__(self, mf):
        c, n = mf.mo_coeff, mf.mo_coeff.shape[1]
        self.c, self.n, self.no = c, n, mf.mol.nelectron//2
        z, a = np.diag([1., -1.]), np.array([[0., 1.], [0., 0.]])
        self.a = []
        for p in range(2*n):
            m = np.ones((1, 1))
            for q in range(2*n):
                m = np.kron(m, z if q < p else a if q == p else np.eye(2))
            self.a.append(m)
        self.one = [[sum(self.a[p+s*n].T @ self.a[q+s*n] for s in (0, 1)) for q in range(n)]
                    for p in range(n)]
        self.h = self.operator(mf.mol.intor('int1e_kin')+mf.mol.intor('int1e_nuc'))
        eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, c), n)
        for p, q, r, s in np.ndindex(n, n, n, n):
            if abs(eri[p, q, r, s]) > 1e-12:
                x = self.one[p][q] @ self.one[r][s]
                if q == r:
                    x = x-self.one[p][s]
                self.h += .5*eri[p, q, r, s]*x
        ref = np.zeros(4**n)
        ref[0] = 1.
        for s in (1, 0):
            for i in reversed(range(self.no)):
                ref = self.a[i+s*n].T @ ref
        self.ref, e = ref, np.concatenate((mf.mo_energy,)*2)
        occ = [i+s*n for s in (0, 1) for i in range(self.no)]
        vir = [i+s*n for s in (0, 1) for i in range(self.no, n)]
        self.exc = [(self.a[v].T @ self.a[o], e[o]-e[v]) for v in vir for o in occ
                    if (v < n) == (o < n)]
        for k, v in enumerate(vir):
            for w in vir[:k]:
                for m, o in enumerate(occ):
                    for u in occ[:m]:
                        if (v < n)+(w < n) == (o < n)+(u < n):
                            self.exc.append((self.a[v].T @ self.a[w].T @ self.a[u] @ self.a[o],
                                             e[o]+e[u]-e[v]-e[w]))
        self.bra = [x @ ref for x, _ in self.exc]

    def operator(self, ao):
        m = self.c.T @ ao @ self.c
        return sum(m[p, q]*self.one[p][q] for p, q in np.ndindex(self.n, self.n))

    def solve(self, v0, linear, factor):
        """CCSD energy in the field v0 + factor B[singles], and the singles term."""
        h0, t = self.h+self.operator(v0), np.zeros(len(self.exc))
        n, no = self.n, self.no
        for _ in range(200):
            tm = sum(x*op for x, (op, _) in zip(t, self.exc))

            def expt(x, sign):
                y, k = x, 1
                while abs(y).max() > 0 and k < 12:
                    y = sign*tm @ y/k
                    x, k = x+y, k+1
                return x
            psi = expt(self.ref, 1)
            mo = np.array([[self.ref @ expt(self.one[p][q] @ psi, -1) for q in range(n)]
                           for p in range(n)])-np.diag([2.]*no+[0.]*(n-no))
            d = self.c @ mo @ self.c.T
            field = linear(d)
            hpsi = expt((h0+factor*self.operator(field)) @ psi, -1)
            r = np.array([b @ hpsi for b in self.bra])
            if abs(r).max() < 1e-11:
                break
            t = t+r/np.array([x for _, x in self.exc])
        assert abs(r).max() < 1e-11
        e = self.ref @ expt(h0 @ psi, -1)-self.ref @ h0 @ self.ref
        return e, .5*float((d*field).sum())


def test_schemes_against_determinants():
    """PTE, PTE(S) and PTES with four electrons, not a two-electron special case."""
    mol = gto.M(atom='H 0 0 0; H 0 .1 1.1; H .9 .3 .2; H 1.1 1.2 -.5', basis='sto-3g', verbose=0)
    mf = run(mol)
    field, det = sc.Field(mf), Determinants(mf)
    v0 = field(mf.make_rdm1())[1]
    e, g = det.solve(v0, field.linear, 0.)
    r = {s: sc.CCSD(mf, s).run() for s in ('pte', 'pte(s)', 'ptes')}
    assert abs(r['pte'].e_corr-e) < 3e-9 and r['pte'].e_solvent == 0
    assert abs(r['pte(s)'].e_corr-e-g) < 3e-9 and abs(g) > 1e-7
    e, g = det.solve(v0, field.linear, .5)
    assert abs(r['ptes'].e_corr-e-g) < 3e-9
    assert abs(r['ptes'].e_solvent-g) < 1e-9
    assert abs(r['ptes'].e_corr-r['pte(s)'].e_corr) > 1e-7


@pytest.mark.parametrize('method', ['C-PCM', 'IEF-PCM'])
def test_pted_full_ci_limit(method):
    """Two electrons: PTED minimizes E_vac + G over all CI vectors."""
    mol = gto.M(atom='He 0 0 0; H 0 .2 .9', charge=1, basis='6-31g', verbose=0)
    mf = run(mol, method)
    ref = cas_pcm.SolvatedCAS(mcscf.CASCI(mf, mol.nao, 2)).run(mf.mo_coeff)
    r = sc.CCSD(mf, 'pted').run()
    assert r.converged and abs(r.e_tot-ref.e_tot) < 1e-8
    assert abs(r.make_rdm1()-ref.dm).max() < 1e-6
    r = sc.CCSD(run(mol, method, uhf=True), 'pted').run()
    assert abs(r.e_tot-ref.e_tot) < 1e-8


@pytest.mark.parametrize('atom,spin', [(WATER, 0), (NH2, 1)])
def test_pted_is_stationary(atom, spin):
    """The density is the derivative of the PTED energy for a perturbation of the
    correlated electrons at fixed orbitals. This needs a stationary field."""
    mf = run(gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0))
    x = mf.mol.intor('int1e_r')[2]
    r = sc.CCSD(mf, 'pted').run()
    d = r._correlation_dm()

    class Perturbed(sc.CCSD):
        def _set_field(self, v):
            super()._set_field(self.h*x if v is None else v+self.h*x)
    e = []
    for h in (2e-3, 1e-3):
        for s in (1, -1):
            p = Perturbed(mf, 'pted')
            p.h = s*h
            e.append(p.run().e_corr)
    slope = [(e[0]-e[1])/4e-3, (e[2]-e[3])/2e-3]
    assert abs(slope[0]-(d*x).sum()) < 5e-5
    assert abs((4*slope[1]-slope[0])/3-(d*x).sum()) < 2e-7


# --------------------------------------------------------------- energies
def test_explicit_surface_charges(water, nh2):
    """PTE is the vacuum method in the external field of the surface charges."""
    for mf in (water, nh2):
        mol, uhf = mf.mol, mf.mol.spin > 0
        field = cas_pcm.ReactionField(mol, mf.with_solvent)
        dm = mf.make_rdm1()
        q = field.charges(field.potential(dm.sum(axis=0) if uhf else dm))
        s = field.static.surface
        emb = qmmm.mm_charge((scf.UHF if uhf else scf.RHF)(mol), s['grid_coords'], q,
                             radii=1/s['charge_exp'], unit='Bohr')
        emb.run(conv_tol=1e-13, conv_tol_grad=1e-8)
        r = sc.CCSD(mf, 'pte').run()
        ref = cc.CCSD(emb).run(conv_tol=1e-10, conv_tol_normt=1e-8)
        assert abs(r.e_corr-ref.e_corr) < 1e-8
        assert abs(r.ccsd_t()-ref.ccsd_t()) < 1e-8
        assert abs(r.e_tot-mf.e_tot-ref.e_corr-ref.ccsd_t()) < 1e-8
        for m in ('mp4', 'qcisd(t)', 'cepa(0)', 'cisd'):
            a, b = sc.cc_family(mf, m), cc_family.kernel(emb, m)
            assert abs(a.e_corr-b.e_corr) < 1e-8 and abs(a.e_hf-mf.e_tot) < 1e-12
        a, b = (x(y, auxbasis='def2-svp-ri').run() for x, y in ((sc.RPA, mf), (rpa.RPA, emb)))
        assert abs(a.e_corr-b.e_corr) < 1e-8 and abs(a.e_hf-mf.e_tot) < 1e-9
        a = sc.MP2(mf, 'def2-svp-ri', kappa=1.1, c_os=1.2, c_ss=.4, frozen=1).run()
        b = sc.MP2(emb, 'def2-svp-ri', kappa=1.1, c_os=1.2, c_ss=.4, frozen=1).run()
        assert abs(a.e_corr-b.e_corr) < 1e-8 and abs(a.e_tot-mf.e_tot-b.e_corr) < 1e-8
        assert abs(cas_pcm.mp2_pte(mf)['e_corr']-mp.MP2(sc.in_field(mf)).kernel()[0]) < 1e-9


def test_in_field(water):
    f = sc.in_field(water)
    dm = water.make_rdm1()
    assert abs(f.energy_tot(dm)-water.e_tot) < 1e-10
    assert abs(f.get_fock(dm=dm)-water.get_fock(dm=dm)).max() < 1e-10
    assert water.with_solvent is not None and not hasattr(f, 'with_solvent')
    # another module: CC3 of two electrons equals full CI in the fixed field
    mf = run(gto.M(atom='H 0 0 0; H 0 0 .8', basis='6-31g', verbose=0))
    e = cc_triples.IterativeCC(sc.in_field(mf), 'cc3').run().e_corr
    assert abs(e-sc.CCSD(mf, 'pte').run().e_corr) < 1e-8


def test_vacuum_limit():
    mol = gto.M(atom=NH2, spin=1, basis='sto-3g', verbose=0)
    mf, vac = run(mol, eps=1.), run(mol, vacuum=True)
    ref = cc.CCSD(vac).run(conv_tol=1e-10, conv_tol_normt=1e-8)
    for s in sc.SCHEMES:
        assert abs(sc.CCSD(mf, s).run().e_tot-ref.e_tot) < 1e-8
    a = sc.OOMP2(mf, 'def2-svp-ri', kappa=1.45).run()
    b = oomp2.OOMP2(vac, 'def2-svp-ri', kappa=1.45).run()
    assert abs(a.e_tot-b.e_tot) < 1e-8 and abs(a.gradient()-b.gradient()).max() < 1e-5
    a, b = sc.RPA(mf).run(), rpa.RPA(vac).run()
    assert abs(a.e_tot-b.e_tot) < 1e-8 and abs(a.gradient()-b.gradient()).max() < 1e-7
    a, b = sc.MP2(mf).run(), sc.MP2(vac).run()
    assert abs(a.e_tot-b.e_tot) < 1e-8 and abs(a.gradient()-b.gradient()).max() < 1e-7


def test_spin_unrestricted_closed_shell(water):
    u = run(water.mol, uhf=True)
    for s in ('ptes', 'pted'):
        assert abs(sc.CCSD(water, s, frozen=1).run().e_tot
                   - sc.CCSD(u, s, frozen=1).run().e_tot) < 1e-8
    for cls in (sc.MP2, sc.RPA, sc.OOMP2):
        a, b = (cls(x, auxbasis='def2-svp-ri').run() for x in (water, u))
        assert abs(a.e_tot-b.e_tot) < 1e-8
        assert abs(a.gradient()-b.gradient()).max() < 1e-6


def test_one_electron():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.1', charge=1, spin=1, basis='6-31g', verbose=0)
    with pytest.raises(ValueError, match='one-electron'):
        sc.MP2(scf.UHF(mol).PCM().run())
    mf = scf.uhf.UHF(mol).PCM(pcm(mol)).run(conv_tol=1e-13, conv_tol_grad=1e-8)
    assert mf.with_solvent.e < -.1
    for cls in (sc.MP2, sc.OOMP2):
        r = cls(mf, 'def2-svp-ri').run()
        assert abs(r.e_corr) < 1e-12 and abs(r.e_tot-mf.e_tot) < 1e-10
        assert abs(r.gradient()-mf.nuc_grad_method().kernel()).max() < 1e-7


def test_size_consistency():
    a, b = 'Li 0 0 0; H 0 .3 1.4;', 'Li 0 0 4000; H 0 .3 4001.4'
    one, two = (run(gto.M(atom=x, basis='6-31g', verbose=0)) for x in (a, a+b))
    for s in ('ptes', 'pted'):
        x, y = (sc.CCSD(m, s).run() for m in (one, two))
        assert abs(y.e_corr-2*x.e_corr) < 1e-7
        # the surface charges of a C-PCM cavity do not add to zero: q^2/R
        assert abs(y.e_ref-2*x.e_ref) < 1e-6
        assert abs(y.e_solvent-2*x.e_solvent) < 1e-8 and abs(x.e_solvent) > 1e-7


# ------------------------------------------------ gradients and densities
def _oomp2(mf, **kw):
    r = sc.OOMP2(mf, 'def2-svp-ri', **kw)
    r.conv_tol_grad = 1e-8
    return r.run()


GRADIENTS = [
    (WATER, 0, dict(method='IEF-PCM'), sc.MP2, dict(kappa=1.1, frozen=1, c_os=1.2, c_ss=.3)),
    (NH2, 1, dict(xc=B2PLYP), sc.MP2, dict(c_os=.27, c_ss=.27, frozen=1)),
    (WATER, 0, dict(xc=B2PLYP, method='SS(V)PE', fit='def2-svp-jkfit'), sc.MP2,
     dict(c_os=.27, c_ss=.27)),
    (NH2, 1, dict(xc='PBE', method='IEF-PCM'), sc.RPA, {}),
    (WATER, 0, {}, _oomp2, dict(kappa=1.45, frozen=1)),
    (NH2, 1, dict(method='IEF-PCM'), _oomp2, {})]


@pytest.mark.parametrize('case', range(len(GRADIENTS)))
def test_gradient(case):
    atom, spin, ref, method, kw = GRADIENTS[case]
    mol = gto.M(atom=atom, spin=spin, basis='6-31g', verbose=0)
    if method is not _oomp2:
        kw = dict(kw, auxbasis='def2-svp-ri')

    def energy(x):
        return method(run(mol.set_geom_(x, unit='Bohr', inplace=False), **ref), **kw).run().e_tot
    grid = {} if ref.get('xc') is None else dict(grid_response=True)
    g = method(run(mol, **ref), **kw).run().gradient(**grid)
    assert abs(g.sum(axis=0)).max() < 1e-9
    x = mol.atom_coords()
    d = np.random.default_rng(case).normal(size=x.shape)
    d /= np.linalg.norm(d)
    s = [(energy(x+h*d)-energy(x-h*d))/(2*h) for h in (4e-3, 2e-3)]
    ref = (g*d).sum()
    assert abs(s[0]-ref) < 4e-6 and abs(s[1]-ref) < 1e-6
    assert abs((4*s[1]-s[0])/3-ref) < 1e-8


@pytest.mark.parametrize('name', ['mp2', 'rpa', 'oomp2'])
def test_relaxed_dipole(name):
    """The solute dipole from energies in finite fields, solvent response included."""
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    z = mol.intor('int1e_r')[2]
    h0 = scf.hf.get_hcore(mol)

    def solve(f):
        mf = scf.RHF(mol) if name != 'mp2' else dft.RKS(mol, xc=B2PLYP).set(
            grids=dft.gen_grid.Grids(mol).set(level=0))
        mf.get_hcore = lambda *args: h0+f*z
        mf = mf.PCM(pcm(mol))
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-8)
        if name == 'mp2':
            return sc.MP2(mf, 'def2-svp-ri', c_os=.27, c_ss=.27).run()
        return sc.RPA(mf).run() if name == 'rpa' else _oomp2(mf)
    d = [(solve(f).e_tot-solve(-f).e_tot)/(2*f) for f in (4e-3, 2e-3)]
    ref = (solve(0.).make_rdm1()*z).sum()
    assert abs(d[1]-ref) < 1e-4
    assert abs((4*d[1]-d[0])/3-ref) < 1e-6


# -------------------------------------------------------------- EDA-NOCV
def test_eda_nocv():
    mol = gto.M(atom='O -1.551 -.1145 0; H -1.934 .7625 0; H -.5997 .0407 0;'
                     'O 1.3506 .1115 0; H 1.6804 -.3737 -.7586; H 1.6804 -.3737 .7586',
                basis='6-31g', verbose=0)
    frags = [[0, 1, 2], [3, 4, 5]]
    mf = run(mol)
    r = eda_nocv.eda(mf, frags, conv_tol=1e-12)
    terms = ('electrostatic', 'pauli', 'orbital', 'dispersion', 'solvent', 'numerical')
    assert abs(sum(r[k] for k in terms)-r['interaction']) < 1e-9
    assert abs(sum(r['solvent_components'].values())-r['solvent']) < 1e-10
    assert abs(r['quadrature_residual']) < 1e-9 and abs(r['numerical']) < 1e-8
    assert mf.with_solvent.mol is mol
    # fragments with the cavity of the dimer: zero nuclear charges
    e = 0.
    for f in frags:
        m = mol.copy()
        m._atm = mol._atm.copy()
        m._atm[np.setdiff1d(range(6), f), gto.CHARGE_OF] = 0
        m.nelec, m._enuc = (5, 5), None
        frag = scf.RHF(m).PCM(pcm(m)).run(conv_tol=1e-12, init_guess='hcore')
        e += frag.with_solvent.e
        assert len(frag.with_solvent.surface['area']) == len(mf.with_solvent.surface['area'])
    assert abs(mf.with_solvent.e-e-r['solvent']) < 1e-7
    # own basis and cavity
    own = eda_nocv.eda(mf, frags, counterpoise=False, conv_tol=1e-12)
    e = sum(run(gto.M(atom=[mol._atom[i] for i in f], unit='Bohr', basis='6-31g',
                      verbose=0)).e_tot for f in frags)
    assert abs(own['interaction']-mf.e_tot+e) < 1e-8
    assert abs(own['interaction']-r['interaction_uncorrected']) < 1e-9
    # vacuum limit
    a = eda_nocv.eda(run(mol, eps=1.), frags, conv_tol=1e-12)
    b = eda_nocv.eda(run(mol, vacuum=True), frags, conv_tol=1e-12)
    assert 'solvent' not in b and abs(a['solvent']) < 1e-12
    assert all(abs(a[k]-b[k]) < 1e-7 for k in ('electrostatic', 'pauli', 'orbital'))


# ----------------------------------------------------------------- errors
def test_errors(water):
    mol = water.mol
    with pytest.raises(ValueError, match='scheme'):
        sc.CCSD(water, 'ptd')
    with pytest.raises(ValueError, match='solvent is needed'):
        sc.in_field(scf.RHF(mol).run())
    with pytest.raises(ValueError, match='converge the SCF'):
        sc.CCSD(scf.RHF(mol).PCM())
    with pytest.raises(NotImplementedError, match='Hartree-Fock'):
        sc.CCSD(dft.RKS(mol).PCM().run(max_cycle=1), 'pte')
    with pytest.raises(NotImplementedError, match='PCM'):
        sc.in_field(scf.RHF(mol).ddCOSMO().run())
    with pytest.raises(NotImplementedError):
        sc.CCSD(water, 'ptes').run().make_rdm1()
    with pytest.raises(ValueError, match='CCSD equations'):
        sc.CCSD(water).ccsd_t()
    with pytest.raises(KeyError):
        sc.double_hybrid(mol, 'unknown')


def test_double_hybrid():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    a = sc.double_hybrid(mol, 'b2-plyp', pcm(mol), grid_level=0, ri_auxbasis='def2-svp-ri').run()
    mf = dft.RKS(mol, xc=B2PLYP).PCM(pcm(mol))
    mf.grids.level = 0
    mf.run(conv_tol=1e-11)
    b = sc.MP2(mf, 'def2-svp-ri', c_os=.27, c_ss=.27).run()
    assert abs(a.e_tot-b.e_tot) < 1e-8


# -------------------------------------------------------------------- GPU
def _gpu():
    cp = pytest.importorskip('cupy')
    try:
        cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    import gpu4pyscf
    return gpu4pyscf


@pytest.mark.parametrize('system', ['water', 'nh2'])
def test_gpu(system):
    _gpu()
    from gpu4pyscf import dft as gdft
    from gpu4pyscf import scf as gscf
    from gpu4pyscf.solvent.pcm import PCM as GPCM
    spin = int(system == 'nh2')
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)
    method = 'IEF-PCM' if spin else 'C-PCM'

    def gpu(xc=None):
        if xc:
            mf = (gdft.UKS if spin else gdft.RKS)(mol, xc=xc)
            mf.grids.atom_grid, mf.grids.prune = (50, 194), None
        else:
            mf = (gscf.UHF if spin else gscf.RHF)(mol)
        s = GPCM(mol)
        s.set(method=method, lebedev_order=11, surface_discretization_method='ISWIG')
        return mf.PCM(s).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    a, b = run(mol, method), gpu()
    ri = 'def2-svp-ri'
    for s in sc.SCHEMES:
        x, y = (sc.CCSD(m, s, frozen=1, auxbasis=ri).run() for m in (a, b))
        assert y.converged and abs(x.e_tot-y.e_tot) < 1e-7
        assert abs(x.e_solvent-y.e_solvent) < 1e-9 and abs(x.ccsd_t()-y.ccsd_t()) < 1e-7
    assert abs(sc.cc_family(a, 'qcisd').e_tot-sc.cc_family(b, 'qcisd').e_tot) < 1e-7
    for f in (lambda m: sc.MP2(m, ri, kappa=1.1).run(), lambda m: sc.RPA(m, auxbasis=ri).run(),
              _oomp2):
        x, y = f(a), f(b)
        assert abs(x.e_tot-y.e_tot) < 1e-7
        assert abs(x.gradient()-y.gradient()).max() < 1e-6
    k = (dft.UKS if spin else dft.RKS)(mol, xc=B2PLYP)
    k.grids.atom_grid, k.grids.prune = (50, 194), None
    k = k.PCM(pcm(mol, method)).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    x, y = (sc.MP2(m, ri, c_os=.27, c_ss=.27).run() for m in (k, gpu(B2PLYP)))
    assert abs(x.e_tot-y.e_tot) < 1e-7 and abs(x.gradient()-y.gradient()).max() < 1e-6


def test_gpu_vacuum_and_smd():
    _gpu()
    from gpu4pyscf import scf as gscf
    from gpu4pyscf.mp import dfmp2

    from electrolites import dfmp2_grad
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = gscf.RHF(mol).run(conv_tol=1e-12)
    pt = dfmp2.DFMP2(mf, auxbasis='def2-svp-ri').run()
    r = sc.MP2(mf, 'def2-svp-ri').run()
    assert abs(r.e_tot-float(pt.e_tot)) < 1e-9
    assert abs(r.gradient()-dfmp2_grad.Gradients(pt).kernel()).max() < 1e-7

    def smd(x):
        m = mol.set_geom_(x, unit='Bohr', inplace=False)
        f = gscf.RHF(m).SMD()
        f.with_solvent.solvent = 'water'
        return sc.MP2(f.run(conv_tol=1e-12, conv_tol_grad=1e-8), 'def2-svp-ri').run()
    x = mol.atom_coords()
    r = smd(x)
    assert abs(r.e_ref-float(r._scf.e_tot)) < 1e-12 and abs(r._scf.field.e_cds) > 1e-5
    d = np.random.default_rng(0).normal(size=x.shape)
    d /= np.linalg.norm(d)
    s = [(smd(x+h*d).e_tot-smd(x-h*d).e_tot)/(2*h) for h in (4e-3, 2e-3)]
    assert abs((4*s[1]-s[0])/3-(r.gradient()*d).sum()) < 1e-6


def test_gpu_eda():
    _gpu()
    from gpu4pyscf import scf as gscf
    from gpu4pyscf.solvent.pcm import PCM as GPCM
    mol = gto.M(atom='He 0 0 0; H 0 0 1.4; F 0 0 2.33', basis='6-31g', verbose=0)
    s = GPCM(mol)
    s.set(method='C-PCM', lebedev_order=11, surface_discretization_method='ISWIG')
    gpu = gscf.RHF(mol).PCM(s).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    a, b = (eda_nocv.eda(m, [[0], [1, 2]], conv_tol=1e-12) for m in (run(mol), gpu))
    for k in ('electrostatic', 'pauli', 'orbital', 'solvent', 'interaction'):
        assert abs(a[k]-b[k]) < 1e-7
