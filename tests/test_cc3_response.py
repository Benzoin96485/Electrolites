"""CC3 response against the defining commutators in determinant space.

``Reference`` evaluates the CC3 equations with an external field as written,
with matrices between all Slater determinants. T3 is an explicit unknown
there, and every derivative is a complex step or a finite difference.
"""
import sys
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc, gto, scf
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).parent))
from test_cc_triples import CHAIN, WATER, Engine, _run      # noqa: E402

from electrolites.cc3_response import CC3, polarizability   # noqa: E402

FIVE = '; '.join(CHAIN.split('; ')[:5])
FREQ = [0., .07, .15j, .09+.03j]


class Reference(Engine):
    def __init__(self, calc):
        super().__init__(calc.factors)
        self.sizes = np.cumsum([len(self.gap[r]) for r in (1, 2, 3)])
        dim = len(self.H)
        self.sparse = [csr_matrix(self.ops[r].reshape(-1, dim*dim).T) for r in (1, 2, 3)]
        self.fields = []
        for x in calc.fields:
            m = 0.
            for s, (o, v) in enumerate(zip(calc.eq.occ, calc.eq.vir)):
                a = np.block([[x['oo'][o, o], x['ov'][o, v]],
                              [x['vo'][o, v].T, x['vv'][v, v]]])
                m = m+np.tensordot(a, self.E[s], 2)
            self.fields.append(m-self.ref @ m @ self.ref*np.eye(len(m)))

    def lagrangian(self, t, field=None):
        """Energy, and the residuals as one vector."""
        x = 0*self.H if field is None else field
        t1, t2, t3 = (csr_matrix((s @ a).reshape(x.shape)) for s, a in
                      zip(self.sparse, np.split(t, self.sizes[:2])))

        def exp(sign, op, v):
            out = term = v
            for m in range(1, 7):
                term = sign*op @ term/m
                out = out+term
            return out

        def hat(a, op=t1):
            return lambda v: exp(-1, op, a @ exp(1, op, v))

        def com(a, b):
            return lambda v: a(b @ v)-b @ a(v)
        ham = self.H+x
        low = hat(ham, t1+t2)(self.ref)+com(hat(ham), t3)(self.ref)
        high = (com(lambda v: self.F @ v, t3)(self.ref)+com(hat(self.H-self.F), t2)(self.ref)
                + com(hat(x), t3)(self.ref)+.5*com(com(hat(x), t2), t2)(self.ref))
        return self.ref @ hat(ham, t1+t2)(self.ref), np.concatenate(
            [self.bra[1] @ low, self.bra[2] @ low, self.bra[3] @ high])

    def ground(self, field=None, t=None):
        """Newton iterations with the diagonal Jacobian and DIIS."""
        from pyscf import lib
        gap = np.concatenate([self.gap[r] for r in (1, 2, 3)])
        t, diis = np.zeros(len(gap)) if t is None else t, lib.diis.DIIS()
        diis.space = 10
        for _ in range(300):
            e, r = self.lagrangian(t, field)
            if abs(r).max() < 1e-12:
                return e, t
            t = diis.update(1e4*(t-r/gap))/1e4
        raise RuntimeError('no convergence')

    def prepare(self):
        self.e, self.t = self.ground()
        rows = []
        for m in range(len(self.t)):
            z = self.t.astype(complex)
            z[m] += 1e-30j
            e, r = self.lagrangian(z)
            rows.append(np.r_[e.imag, r.imag]*1e30)
        rows = np.array(rows).T
        self.grad, self.jac = rows[0], rows[1:]
        self.lam = np.linalg.solve(self.jac.T, -self.grad)
        self.xi = [self.lagrangian(self.t, x)[1] for x in self.fields]
        return self

    def value(self, t, field):
        e, r = self.lagrangian(t, field)
        return e+self.lam @ r

    def dipole(self):
        return -np.array([self.value(self.t, x)-self.value(self.t, None) for x in self.fields])

    def second(self, i, x, j, y):
        """Mixed derivative along (field i, x) and (field j or None, y)."""
        out = 0.
        zero = 0*self.H
        fi, fj = (zero if k is None else self.fields[k] for k in (i, j))
        for cx, x0 in ((1, np.real(x)), (1j, np.imag(x))):
            for cy, y0 in ((1, np.real(y)), (1j, np.imag(y))):
                if cx == 1j and not x0.any() or cy == 1j and not y0.any():
                    continue
                f0, f1 = (fi if cx == 1 else zero), (fj if cy == 1 else zero)
                for h, w in ((.01, 2/3), (-.01, -2/3), (.02, -1/12), (-.02, 1/12)):
                    z = self.value(self.t+1e-30j*x0+h*y0, 1e-30j*f0+h*f1)
                    out = out+cx*cy*w*z.imag*1e30/.01
        return out

    def alpha(self, w):
        n = len(self.t)
        xi = np.array(self.xi).T
        x = -np.linalg.solve(self.jac-w*np.eye(n), xi).T
        y = -np.linalg.solve(self.jac+w*np.eye(n), xi).T
        a = np.array([[self.second(i, y[i], j, x[j]) for j in range(3)] for i in range(3)])
        return -.5*(a+a.T)

    def spectrum(self):
        w, r = np.linalg.eig(self.jac)
        k = np.argsort(w.real)
        return w[k], r[:, k], np.linalg.inv(r[:, k])

    def residue(self, w, r, left):
        n = len(self.t)
        y = -np.linalg.solve(self.jac+w*np.eye(n), np.array(self.xi).T).T
        a = np.array([self.second(i, y[i], None, r) for i in range(3)])
        s = np.outer(a, [left @ x for x in self.xi])
        return .5*(s+s.T)


def check(calc, ref, freqs, states):
    """Ground state, dipole, polarizability, excitation energies, residues."""
    assert abs(calc.e_corr-ref.e) < 1e-10
    assert_allclose(calc.dipole-calc.scf_dipole, ref.dipole(), atol=1e-9)
    a = calc.polarizability(freqs)
    assert a['residual'] < 1e-9
    for w, x in zip(freqs, a['alpha']):
        assert_allclose(x, ref.alpha(w), atol=1e-8)
    w, r, left = ref.spectrum()
    for s in states:
        for n, e in enumerate(s['energy']):
            k = abs(w-e).argmin()
            assert abs(w[k]-e) < 1e-8
            if 'residue' in s:
                exact = ref.residue(w[k].real, r[:, k].real, left[k].real)
                assert_allclose(s['residue'][n], exact, atol=1e-7)


@pytest.fixture(scope='module')
def five():
    return CC3(_run(FIVE, kind='uhf', spin=1), tol=1e-10)


def test_open_shell_commutators(five):
    """Three alpha and two beta electrons, mixed-spin triples only."""
    ref = Reference(five).prepare()
    check(five, ref, FREQ, [five.states(4, tol=1e-9)])
    # Curvature of the re-solved energy in a static field, orbitals fixed.
    alpha = five.polarizability()['alpha']
    for axis in (0, 2):
        x, curve = ref.fields[axis], []
        for h in (2e-3, 4e-3):
            e = [ref.ground(c*h*x, ref.t)[0] for c in (-1, 1)]
            curve.append((2*ref.e-sum(e))/h**2)
        assert abs(curve[0]-alpha[axis, axis]) < 2e-3
        assert abs((4*curve[0]-curve[1])/3-alpha[axis, axis]) < 2e-6


def test_same_spin_triples():
    """H6+ has triples of three alpha electrons."""
    calc = CC3(_run(CHAIN, kind='uhf', spin=1, charge=1), tol=1e-10)
    check(calc, Reference(calc).prepare(), [.07], [calc.states(2, tol=1e-9)])


@pytest.fixture(scope='module')
def six():
    return CC3(_run(CHAIN), tol=1e-10)


def test_closed_shell(six):
    """Both multiplicities against the commutators and against UHF."""
    singlet, triplet = six.singlets(3, tol=1e-9), six.triplets(3, tol=1e-9)
    w = Reference(six).prepare().spectrum()[0]
    for e in (*singlet['energy'], *triplet['energy']):
        assert abs(w-e).min() < 1e-8
    u = CC3(_run(CHAIN, kind='uhf'), tol=1e-10)
    assert abs(u.e_corr-six.e_corr) < 1e-10
    assert_allclose(polarizability(u.mf, FREQ, tol=1e-10)['alpha'], six.polarizability(FREQ)['alpha'],
                    atol=1e-8)
    s = u.states(5, tol=1e-9)
    both = np.sort(np.r_[singlet['energy'], triplet['energy']])[:5]
    assert_allclose(s['energy'], both, atol=1e-8)
    for e, f in zip(singlet['energy'], singlet['oscillator_strength']):
        k = np.nonzero(abs(s['energy']-e) < 1e-7)[0]
        if len(k):
            assert abs(s['oscillator_strength'][k[0]]-f) < 1e-7


def test_residues_and_poles(six):
    s = six.singlets(1, tol=1e-9)
    w, got = s['energy'][0], []
    for d in (1e-3, 2e-3):
        a = six.polarizability([w-d, w+d])['alpha']
        got.append(.5*d*(a[0]-a[1]))
    assert_allclose((4*got[0]-got[1])/3, s['residue'][0], atol=1e-6)


def test_two_electrons():
    """CC3 is CCSD and full CI for two electrons."""
    calc = CC3(_run('H 0 0 0; H 0 .3 .8', basis='6-31g'), tol=1e-10)
    ref = Reference(calc)
    e, c = np.linalg.eigh(ref.ham)
    d = np.array([c.T @ x @ c[:, 0] for x in ref.fields])
    w = e-e[0]
    for z, a in zip(FREQ, calc.polarizability(FREQ)['alpha']):
        weight = 2*w[1:]/(w[1:]**2-z**2)
        assert_allclose(a, (d[:, 1:]*weight) @ d[:, 1:].T, atol=1e-8)
    for s in (calc.singlets(3, tol=1e-9), calc.triplets(3, tol=1e-9)):
        for e in s['energy']:
            assert abs(w-e).min() < 1e-8


def test_atom_and_empty_spin():
    """A threefold state is completed. Two parallel electrons have no beta."""
    s = CC3(_run('He 0 0 0', basis='cc-pvdz'), tol=1e-9).singlets(2)
    assert list(s['multiplicity']) == [1, 3]
    assert_allclose(s['residue'][1], np.eye(3)*s['residue'][1][0, 0], atol=1e-8)
    calc = CC3(_run('H 0 0 0; H 0 .3 .9', basis='6-31g', kind='uhf', spin=2), tol=1e-9)
    e = np.linalg.eigvalsh(Reference(calc).ham)
    assert_allclose(calc.states(3, tol=1e-9)['energy'], e[1:4]-e[0], atol=1e-8)


def test_separated_systems():
    """Intensive energies and strengths, additive polarizability."""
    a = '; '.join(CHAIN.split('; ')[:4])
    b = 'H 0 0 9000; H 0 .2 9000.9'
    both, one, two = (CC3(_run(x), tol=1e-10) for x in (a+'; '+b, a, b))
    alpha = [c.polarizability(.1)['alpha'] for c in (both, one, two)]
    assert_allclose(alpha[0], alpha[1]+alpha[2], atol=1e-6)
    s, t = both.singlets(2, tol=1e-9), one.singlets(1, tol=1e-9)
    k = abs(s['energy']-t['energy'][0]).argmin()
    assert abs(s['energy'][k]-t['energy'][0]) < 1e-7
    assert abs(s['oscillator_strength'][k]-t['oscillator_strength'][0]) < 1e-6


def test_degenerate_states_and_invariance():
    """A linear molecule along z and along an oblique axis."""
    u = np.array([2., 1., -2.])/3
    runs = [CC3(_run([('Li', (0, 0, 0)), ('H', 1.6*x)], basis='6-31g'), tol=1e-9, frozen=1)
            for x in (np.array([0, 0, 1.]), u)]
    a, b = (c.polarizability(.05)['alpha'] for c in runs)
    assert abs(a[0, 0]-a[1, 1]) < 1e-8
    assert_allclose(b, a[0, 0]*(np.eye(3)-np.outer(u, u))+a[2, 2]*np.outer(u, u), atol=1e-7)
    s, t = (c.singlets(3, tol=1e-9) for c in runs)
    assert sorted(s['multiplicity']) == [1, 2]
    assert_allclose(s['energy'], t['energy'], atol=1e-8)
    assert_allclose(s['oscillator_strength'], t['oscillator_strength'], atol=1e-7)
    # A shift of the origin adds a multiple of the overlap to the dipole.
    calc = runs[1]
    ao = calc.mf.mol.intor('int1e_r')+3*calc.mf.get_ovlp()
    calc.fields = [calc.field(x) for x in ao]
    assert_allclose(calc.polarizability(.05)['alpha'], b, atol=1e-7)


def test_ccsd_and_fitting():
    """Without triples: the CCSD module. Frozen core and fitted integrals."""
    from electrolites import cc_polarizability as cp
    mf = _run(WATER, basis='6-31g')
    mycc = cc.CCSD(mf, frozen=1).run(conv_tol=1e-12, conv_tol_normt=1e-10)
    calc = CC3(mf, 'ccsd', frozen=1, tol=1e-9)
    assert abs(calc.e_tot-mycc.e_tot) < 1e-9
    ref = cp.polarizability(mycc, [0., .08], tol=1e-9)
    ref = ref['alpha'] if isinstance(ref, dict) else ref
    assert_allclose(calc.polarizability([0., .08])['alpha'], ref, atol=1e-7)
    singlet = mycc.eomee_ccsd_singlet(nroots=3)[0]
    assert_allclose(calc.singlets(3, strengths=False)['energy'], singlet, atol=1e-5)
    from electrolites.cc_triples import IterativeCC
    fit = IterativeCC(mf, 'cc3', frozen=1, auxbasis='auto')
    fit.conv_tol, fit.conv_tol_normt = 1e-11, 1e-9
    fit.run()
    assert abs(CC3(mf, frozen=1, auxbasis='auto').e_corr-fit.e_corr) < 1e-9


def test_published_water():
    """CC3/aug-cc-pVDZ with a frozen core: 7.511 eV in the QUEST database."""
    mol = gto.M(atom='O 0 0 -.06990253; H 0 .75753211 .51843474; H 0 -.75753211 .51843474',
                basis='aug-cc-pvdz', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    s = CC3(mf, frozen=1, tol=1e-6).singlets(1, tol=1e-5, strengths=False, extra=1)
    assert abs(s['energy'][0]*27.211386-7.511) < 7e-4


def test_errors(five, six):
    with pytest.raises(ValueError, match='RHF reference'):
        five.singlets()
    with pytest.raises(ValueError, match='singlets'):
        six.states()
    with pytest.raises(ValueError, match='method'):
        CC3(six.mf, 'cc2')
    with pytest.raises(ValueError, match='positive integer'):
        six.singlets(0)
    with pytest.raises(ValueError, match='at most'):
        six.singlets(10)
    with pytest.raises(ValueError, match='RHF or UHF'):
        CC3(scf.ROHF(five.mf.mol).run())
    with pytest.raises(MemoryError):
        CC3(six.mf, max_memory=1)


def test_gpu(five, six):
    try:
        import cupy
        cupy.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip('no GPU')
    for c in (five, six):
        g = CC3(c.mf, device='gpu', tol=1e-10)
        assert_allclose(g.polarizability(FREQ[2:])['alpha'],
                        c.polarizability(FREQ[2:])['alpha'], atol=1e-8)
        name = 'singlets' if c is six else 'states'
        x, y = getattr(g, name)(2, tol=1e-9), getattr(c, name)(2, tol=1e-9)
        assert_allclose(x['energy'], y['energy'], atol=1e-8)
        assert_allclose(x['residue'], y['residue'], atol=1e-7)
