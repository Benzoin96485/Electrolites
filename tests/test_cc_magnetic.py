"""Complex finite-field CCSD, FCI, exact limits and invariances for cc_magnetic."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import cc, gto, lib, scf
from pyscf.cc import gccsd
from pyscf.data import nist
from scipy.linalg import eigh

from electrolites import cc_magnetic, epr_response, nmr
from tests.test_nmr_response import NH2, WATER, Perturbed, _run

B, M = np.array([.48, -.6, .64]), np.array([.36, .8, -.48])
CH2 = 'C .1 0 0; H 0 -1.87 .7; H .1 1.87 .75'


class PerturbedCC(Perturbed):
    """CCSD on complex London orbitals over general spin orbitals, with PySCF's
    GCCSD iterations. No response or multiplier equations are used."""

    def __init__(self, mf, frozen=0, doubles=False, fixed=False):
        super().__init__(mf)
        self.frozen, self.doubles, self.fixed, self.guess = frozen, doubles, fixed, None

    def orbitals(self, field, operator):
        """(spin orbitals over 2 nao, Fock matrix), frozen orbitals removed."""
        s, fock = self.hamiltonian(field, operator)
        nao = self.mol.nao
        f = fock(self.dm0 if self.fixed else self.density(field, operator))
        c = []
        for k, n in enumerate(self.mol.nelec):
            x = eigh(fock(self.dm0)[k]-(0 if operator is None else operator[k])
                     if self.fixed else f[k], s)[1]
            full = np.zeros((2*nao, nao), complex)
            full[k*nao:(k+1)*nao] = x
            c.append((full[:, self.frozen:n], full[:, n:]))
        c = np.hstack((c[0][0], c[1][0], c[0][1], c[1][1]))
        g = np.zeros((2*nao, 2*nao), complex)
        g[:nao, :nao], g[nao:, nao:] = f
        return c, c.conj().T @ g @ c

    def integrals_mo(self, c, field):
        nao = self.mol.nao
        g, g1 = self.integrals[0.]
        eri = g+1j*np.einsum('x,xijkl->ijkl', field, g1)
        v = 0
        for s in (0, 1):
            for u in (0, 1):
                a, b = c[s*nao:(s+1)*nao], c[u*nao:(u+1)*nao]
                v = v+np.einsum('mp,nr,mnkl,kq,ls->pqrs', a.conj(), a, eri, b.conj(), b,
                                optimize=True)
        return v-v.transpose(0, 1, 3, 2)

    def e_corr(self, field=(0, 0, 0), operator=None):
        if operator is not None and np.ndim(operator) == 2:
            operator = np.array([operator, operator])
        c, f = self.orbitals(field, operator)
        v = self.integrals_mo(c, field)
        no = sum(self.mol.nelec)-2*self.frozen
        o, w = slice(0, no), slice(no, None)
        eris = gccsd._PhysicistsERIs()
        eris.fock, eris.mo_energy = f, f.diagonal().real
        for name in ('oooo', 'ooov', 'oovv', 'ovov', 'ovvo', 'ovvv', 'vvvv'):
            setattr(eris, name, v[tuple(o if x == 'o' else w for x in name)])
        e = eris.mo_energy
        gap = lib.direct_sum('i-a->ia', e[o], e[w])
        gap = gap[:, None, :, None]+gap[None, :, None, :]
        solver = SimpleNamespace(stdout=None, verbose=0, level_shift=0, cc2=False)
        t1, t2 = np.zeros((no, len(e)-no), complex), eris.oovv.conj()/gap
        diis = lib.diis.DIIS()
        diis.space, last = 8, 0.
        for _ in range(200):
            x1, x2 = gccsd.update_amps(solver, t1, t2, eris)
            if self.doubles:
                x1 = 0*x1
            err = np.linalg.norm(x2-t2)+np.linalg.norm(x1-t1)
            # DIIS drops overlaps below 1e-14, hence the scale
            vec = diis.update(1e4*np.hstack((x1.ravel(), x2.ravel())))/1e4
            t1, t2 = vec[:t1.size].reshape(t1.shape), vec[t1.size:].reshape(t2.shape)
            energy = gccsd.energy(solver, t1, t2, eris).real
            if err < 1e-10 and abs(energy-last) < 1e-13:
                return energy
            last = energy
        raise RuntimeError('finite-field CCSD not converged')

    def mixed(self, b, operator, hb=8e-3, hm=8e-3):
        """Second derivative of the correlation energy, extrapolated in both steps."""
        def second(x, y):
            return sum(p*q*self.e_corr(p*x*b, q*y*operator) for p in (1, -1)
                       for q in (1, -1))/(4*x*y)
        full, half = second(hb, hm), second(hb/2, hm/2)
        return half, (4*half-full)/3


def _moment(mol, atom, direction=M):
    return np.einsum('x,xij->ij', direction, nmr._pso(mol, mol.atom_coord(atom)))


@pytest.mark.parametrize('atom,spin,frozen,method', [(WATER, 0, 0, 'ccsd'), (WATER, 0, 1, 'ccd'),
                                                     (NH2, 1, 1, 'ccsd')])
def test_shielding_finite_field(atom, spin, frozen, method):
    mf = _run(atom, None, spin, basis='sto-3g')
    st = cc_magnetic.solve(mf, method, frozen=frozen)
    ref = PerturbedCC(mf, frozen, method == 'ccd')
    assert abs(ref.e_corr()-st.e_corr) < 1e-9
    res, bare = cc_magnetic.shielding(st, [0]), nmr.shielding(mf, [0], tol=1e-11)
    assert abs(res['scf']-bare['total']).max() < 1e-5
    corr = B @ (res['para']-bare['para'])[0] @ M
    raw, best = ref.mixed(B, 1j*_moment(mf.mol, 0), *(2*[2e-3 if spin else 8e-3]))
    assert abs(raw*nmr.PPM-corr) < 5e-3*abs(corr)
    assert abs(best*nmr.PPM-corr) < 2e-4


@pytest.mark.parametrize('orbitals,frozen', [('relaxed', 1), ('unrelaxed', 0)])
def test_spin_orbit_finite_fields(orbitals, frozen):
    """Field x spin-orbit and nuclear moment x spin-orbit mixed derivatives."""
    mf = _run(NH2, None, 1, basis='sto-3g')
    mol = mf.mol
    st = cc_magnetic.solve(mf, frozen=frozen, orbitals=orbitals, tol=1e-10)
    dm, dms = epr_response._densities(mf)
    z = epr_response._spin_orbit(mf, dm, dms, 'exact')
    soc = 1e4j*.5*np.einsum('x,sxij->sij', M, z)
    fixed = orbitals == 'unrelaxed'
    ref = PerturbedCC(mf, frozen, fixed=fixed)
    scale = 1e6*nist.G_ELECTRON         # ppm of g for S = 1/2
    g = cc_magnetic.g_tensor(st)
    corr = g.contributions['soc_1e']+g.contributions['soc_2e']
    if not fixed:
        scf = epr_response.g_tensor(mf, 'giao', conv_tol=1e-11)
        corr = corr-scf.contributions['soc_1e']-scf.contributions['soc_2e']
        fd = ref.mixed(B, soc, 2e-3, 2e-3)[1]
    else:
        assert abs(g.origin-epr_response._origin(mol, dm, dms, 'spin')).max() < 1e-12
        with mol.with_common_orig(g.origin):
            zeeman = -.5j*np.einsum('x,xij->ij', B, mol.intor('int1e_cg_irxp', comp=3, hermi=2))
        zeeman = np.array([zeeman, zeeman])
        fd = _pair(ref, zeeman, soc)
    # the operator of a unit spin component is z, twice the one in soc
    assert abs(2e-4*fd*scale-B @ corr @ M) < 2e-5*abs(B @ corr @ M)

    a = cc_magnetic.hyperfine(st, [0])[0]
    corr = a['A_orb']
    if not fixed:
        corr = corr-epr_response.hyperfine_soc(mf, [0], conv_tol=1e-11).A[0]
    pso = 1j*_moment(mol, 0, B)
    fd = _pair(ref, np.array([pso, pso]), soc)
    unit = epr_response._hyperfine_unit(nist.G_ELECTRON, .5)*a['g_N']
    assert abs(1e-4*fd*unit-M @ corr @ B) < 2e-5*abs(M @ corr @ B)


def _pair(ref, x, y, step=2e-3, energy=None):
    """Mixed derivative for two static operators, extrapolated."""
    energy = energy or (lambda v: ref.e_corr(operator=v))
    d = [sum(p*q*energy(h*(p*x+q*y)) for p in (1, -1) for q in (1, -1))/(4*h*h)
         for h in (step, step/2)]
    return (4*d[1]-d[0])/3


@pytest.mark.parametrize('orbitals', ['relaxed', 'unrelaxed'])
def test_fermi_contact(orbitals):
    """Spin-odd perturbations of a closed shell, and the order of the two nuclei."""
    mf = _run(WATER, None, 0, basis='sto-3g')
    st = cc_magnetic.solve(mf, orbitals=orbitals, tol=1e-10)
    r = cc_magnetic.spin_spin(st, [(1, 0), (0, 1), (2, 1)])
    assert abs(r['K_fc'][0]-r['K_fc'][1]) < 1e-7*abs(r['K_fc'][0])
    ref = PerturbedCC(mf, fixed=orbitals == 'unrelaxed')
    x, y = (np.array([a, -a]) for a in (nmr._spin_operators(mf.mol, mf.mol.atom_coord(k))[0]
                                        for k in (0, 1)))
    fd = _pair(ref, x, y, 1e-3)
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
    unit *= 1e-19/nist.NUC_MAGNETON**2
    corr = r['K_fc'][0]
    if orbitals == 'relaxed':
        corr -= nmr.spin_spin(mf, [(1, 0)], terms=('fc',), tol=1e-11)['K_iso']['fc'][0]
    assert abs(fd*unit-corr) < 1e-5*abs(corr)


@pytest.mark.parametrize('atom,spin,frozen', [(WATER, 0, 1), (NH2, 1, 0)])
def test_first_order_density(atom, spin, frozen):
    """Energy derivative for a random operator, and PySCF's unrelaxed density."""
    mf = _run(atom, None, spin, basis='sto-3g')
    st = cc_magnetic.solve(mf, frozen=frozen)
    ref = PerturbedCC(mf, frozen)
    x = np.random.default_rng(3).normal(size=(2, *mf.get_ovlp().shape))
    x = x+x.swapaxes(1, 2)
    dm = np.asarray(mf.make_rdm1())
    dm = np.array([dm, dm])/2 if dm.ndim == 2 else dm
    d = [(ref.e_corr(operator=h*x)-ref.e_corr(operator=-h*x))/(2*h) for h in (4e-4, 2e-4)]
    assert abs((4*d[1]-d[0])/3-np.einsum('sij,sij->', st.dm-dm, x)) < 1e-7
    mycc = (cc.UCCSD if spin else cc.CCSD)(mf, frozen=frozen or None)
    mycc.conv_tol, mycc.conv_tol_normt = 1e-11, 1e-8
    mycc.kernel()
    d = np.array(mycc.make_rdm1(ao_repr=True))
    d = np.array([d, d])/2 if d.ndim == 2 else d
    assert abs(d-cc_magnetic.solve(mf, frozen=frozen, orbitals='unrelaxed').dm).max() < 1e-7


def _dipolar(mol, k):
    """The traced (kk) component of the spin-spin kernel over products (mn|ls)."""
    n = mol.nao
    v = mol.intor('int2e_ip1ip2').reshape(3, 3, n, n, n, n)[k, k]
    v = v+v.transpose(1, 0, 2, 3)
    return v+v.transpose(0, 1, 3, 2)


class SpinSpin(PerturbedCC):
    """The operator x sum_i<j 2 (2 sz sz - sx sx - sy sy) d(i, j) joins the Hamiltonian."""

    def hamiltonian(self, field=(0, 0, 0), operator=None):
        s, fock = super().hamiltonian(field)

        def total(dm):
            d = self.x*(dm[0]-dm[1])
            v = np.einsum('ijkl,lk->ij', self.v, d)-np.einsum('ijkl,jk->il', self.v, d)
            return fock(dm)+np.array([v, -v])
        return s, total

    def integrals_mo(self, c, field):
        n = self.mol.nao
        out, v = super().integrals_mo(c, field), 0
        for p, q, r, s, f in ((0, 0, 0, 0, 1), (1, 1, 1, 1, 1), (0, 1, 0, 1, -1), (1, 0, 1, 0, -1),
                              (0, 1, 1, 0, -1), (1, 0, 0, 1, -1)):
            a = [c[k*n:(k+1)*n] for k in (p, r, q, s)]
            v = v+f*np.einsum('mp,nr,mnkl,kq,ls->pqrs', a[0].conj(), a[1], self.x*self.v,
                              a[2].conj(), a[3], optimize=True)
        return out+v-v.transpose(0, 1, 3, 2)


@pytest.mark.parametrize('frozen', [0, 1])
def test_spin_spin_splitting(frozen):
    """Relaxed two-particle density against the energy with the two-electron operator."""
    mf = _run(CH2, None, 2, basis='sto-3g')
    r = cc_magnetic.zfs_spin_spin(cc_magnetic.solve(mf, frozen=frozen))
    det = epr_response.zfs(mf, spin_spin='direct', soc=None).contributions['spin_spin']
    ref, d = SpinSpin(mf, frozen), []
    for k in range(3):
        ref.v = _dipolar(mf.mol, k)
        e = []
        for h in (1e-3, -1e-3, 5e-4, -5e-4):
            ref.x = h
            e.append(ref.e_corr())
        d.append((4*(e[2]-e[3])/1e-3-(e[0]-e[1])/2e-3)/3)
    unit = (nist.G_ELECTRON*nist.ALPHA)**2/8*nist.HARTREE2WAVENUMBER
    fd = np.array(d)*unit
    corr = (r.contributions['spin_spin']-det).diagonal()
    assert abs(corr).max() > 1e-3
    assert abs(fd-corr).max() < 1e-6


class Pair(PerturbedCC):
    """Exact two-electron energies in the space of the reference's M_S."""

    def e_tot(self, field=(0, 0, 0), operator=None):
        if operator is not None and np.ndim(operator) == 2:
            operator = np.array([operator, operator])
        s = self.hamiltonian(field)[0]
        nao = self.mol.nao
        x = eigh(s)[1]
        x = x/np.sqrt(np.einsum('pi,pq,qi->i', x.conj(), s, x).real)
        c = np.zeros((2*nao, 2*nao), complex)
        c[:nao, :nao] = c[nao:, nao:] = x
        h = self.mf.get_hcore()+1j*np.einsum('x,xij->ij', field, self.h1)
        g = np.zeros((2*nao, 2*nao), complex)
        for k in (0, 1):
            part = slice(k*nao, (k+1)*nao)
            g[part, part] = h if operator is None else h+operator[k]
        h, v = c.conj().T @ g @ c, self.integrals_mo(c, field)
        a, b = np.triu_indices(2*nao, 1)
        keep = (b < nao) if self.mol.spin == 2 else (a < nao) & (b >= nao)
        a, b = a[keep], b[keep]
        i = np.eye(2*nao)

        def one(p, q, r, t):
            return h[np.ix_(p, r)]*i[np.ix_(q, t)]
        full = one(a, b, a, b)+one(b, a, b, a)-one(a, b, b, a)-one(b, a, a, b)
        full += v[a[:, None], b[:, None], a, b]
        return np.linalg.eigvalsh(full)[0]


def test_two_electrons():
    """CCSD equals FCI: H2 shielding and coupling, for relaxed and fixed orbitals."""
    mf = _run('H 0 .1 -.2; H .3 0 1.3', None, 0)
    mol, ref = mf.mol, Pair(mf)
    st = cc_magnetic.solve(mf, tol=1e-10)
    assert abs(ref.e_tot()+mol.energy_nuc()-st.e_tot) < 1e-10
    para = B @ cc_magnetic.shielding(st, [0])['para'][0] @ M
    pso = 1j*_moment(mol, 0)
    d = [sum(p*q*ref.e_tot(p*h*B, q*h*pso) for p in (1, -1) for q in (1, -1))/(4*h*h)
         for h in (2e-2, 1e-2)]
    assert abs((4*d[1]-d[0])/3*nmr.PPM-para) < 1e-5
    x, y = (np.array([a, -a]) for a in (nmr._spin_operators(mol, mol.atom_coord(k))[0]
                                        for k in (0, 1)))
    fd = _pair(ref, x, y, 2e-3, lambda v: ref.e_tot(operator=v))
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
    unit *= 1e-19/nist.NUC_MAGNETON**2
    k = [cc_magnetic.spin_spin(s)['K_fc'][0]
         for s in (st, cc_magnetic.solve(mf, orbitals='unrelaxed', tol=1e-10))]
    assert abs(np.array(k)-fd*unit).max() < 1e-6*abs(fd*unit)


def test_two_electron_triplet():
    """Triplet HeH+: g, A(SOC) and the spin-spin tensor against FCI."""
    mf = _run('He 0 .1 -.2; H .3 0 1.3', None, 2, basis='6-31g**', charge=1)
    mol, ref = mf.mol, Pair(mf)
    out = [cc_magnetic.solve(mf, orbitals=k, tol=1e-10) for k in ('relaxed', 'unrelaxed')]
    assert abs(ref.e_tot()+mol.energy_nuc()-out[0].e_tot) < 1e-9
    z = epr_response._spin_orbit(mf, *epr_response._densities(mf), 'exact')
    soc = .5e4j*np.einsum('x,sxij->sij', M, z)
    pso = 1j*_moment(mol, 1, B)
    fd = 1e-4*_pair(ref, np.array([pso, pso]), soc, 2e-2, lambda v: ref.e_tot(operator=v))
    a = [cc_magnetic.hyperfine(s, [1])[0] for s in out]
    unit = epr_response._hyperfine_unit(nist.G_ELECTRON, 1.)*a[0]['g_N']
    for x in a:
        assert abs(M @ x['A_orb'] @ B-fd*unit) < 1e-6*abs(fd*unit)+1e-9
    g = [cc_magnetic.g_tensor(s, 'nuclear').shift_ppm for s in out]
    assert abs(g[0]-g[1]).max() < 1e-4

    # expectation value over the pair of alpha electrons
    c = np.asarray(mf.mo_coeff[0])
    n = mol.nao
    h = c.T @ mf.get_hcore() @ c
    p, q = np.triu_indices(n, 1)

    def two(v):
        v = np.einsum('mnkl,mp,nr,kq,ls->pqrs', v, c, c, c, c, optimize=True)
        return (v-v.transpose(0, 1, 3, 2))[p[:, None], q[:, None], p, q]
    i = np.eye(n)
    full = two(mol.intor('int2e'))
    for x, y, r, t, f in ((p, q, p, q, 1), (q, p, q, p, 1), (p, q, q, p, -1), (q, p, p, q, -1)):
        full = full+f*h[np.ix_(x, r)]*i[np.ix_(y, t)]
    v = np.linalg.eigh(full)[1][:, 0]
    d = np.array([v @ two(_dipolar(mol, k)) @ v for k in range(3)])
    d *= .5*2*(nist.G_ELECTRON*nist.ALPHA)**2/8*nist.HARTREE2WAVENUMBER
    for s in out:
        r = cc_magnetic.zfs_spin_spin(s).contributions['spin_spin'].diagonal()
        assert abs(r-d).max() < 1e-7


def test_invariances():
    """Translation, rotation, UHF against RHF, and RHF against spin-orbital symmetry."""
    shift = np.array([3., -4., 5.])

    def moved(atom, spin, **kw):
        mol = gto.M(atom=atom, unit='bohr', basis='sto-3g', spin=spin, verbose=0)
        mol = mol.set_geom_(mol.atom_coords()+shift, unit='bohr', inplace=False)
        mf = (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
        return cc_magnetic.solve(mf, **kw)
    a = cc_magnetic.solve(_run(WATER, None, 0, basis='sto-3g'), frozen=1)
    x = cc_magnetic.shielding(a)['total']
    assert abs(cc_magnetic.shielding(moved(WATER, 0, frozen=1))['total']-x).max() < 1e-5
    b = cc_magnetic.solve(_run(WATER, None, 0, basis='sto-3g', unrestricted=True), frozen=1)
    assert abs(cc_magnetic.shielding(b)['total']-x).max() < 1e-5
    k = [cc_magnetic.spin_spin(s, [(1, 0)])['J_fc'][0] for s in (a, b)]
    assert abs(k[0]-k[1]) < 1e-5

    p, q = cc_magnetic.solve(_run(NH2, None, 1, basis='sto-3g')), moved(NH2, 1)
    for mean_field in ('scf', 'correlated'):
        g = [cc_magnetic.g_tensor(s, mean_field=mean_field).shift_ppm for s in (p, q)]
        assert abs(g[0]-g[1]).max() < 1e-3
    g = [cc_magnetic.hyperfine(s) for s in (p, q)]
    assert max(abs(x['A_total']-y['A_total']).max() for x, y in zip(*g)) < 1e-5


def test_rejects():
    mf = _run(WATER, None, 0, basis='sto-3g')
    st = cc_magnetic.solve(mf, orbitals='unrelaxed')
    for f in (cc_magnetic.g_tensor, cc_magnetic.hyperfine, cc_magnetic.zfs_spin_spin):
        with pytest.raises(ValueError, match='unpaired'):
            f(st)
    with pytest.raises(NotImplementedError, match='London'):
        cc_magnetic.shielding(st)
    for kw in (dict(method='ccsdt'), dict(orbitals='x'), dict(method='ccd', orbitals='unrelaxed'),
               dict(device='tpu')):
        with pytest.raises(ValueError):
            cc_magnetic.solve(mf, **kw)
    with pytest.raises(NotImplementedError):
        cc_magnetic.solve(scf.RHF(mf.mol).density_fit().run())
    with pytest.raises(MemoryError):
        cc_magnetic.solve(mf, max_memory=1)
