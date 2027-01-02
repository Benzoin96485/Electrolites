"""Densities, dipoles and gradients of MPn, QCI, CI and coupled-pair methods
against finite differences, FCI and PySCF. See docs/M6_CC_FAMILY_GRAD.md."""
import functools

import numpy as np
import pytest
from pyscf import ci, fci, gto, mcscf, scf
from pyscf.data import nist

from electrolites import cc_family as cf
from electrolites import cc_family_grad as cg

ATOMS = {
    'water': ('RHF', 0, 'O 0 0 0; H .1 .76 .6; H 0 -.8 .55'),
    'nh2': ('UHF', 1, 'N 0 0 0; H .1 .8 .63; H 0 -.85 .6'),
    'ch2': ('UHF', 2, 'C 0 0 0; H .05 .98 .5; H 0 -.95 .52'),
    'n2': ('RHF', 0, 'N 0 0 0; N 0 .1 1.1'),
}


@functools.lru_cache
def reference(name, fitted=False):
    kind, spin, atom = ATOMS[name]
    mol = gto.M(atom=atom, basis='6-31g' if name != 'ch2' else 'sto-3g', spin=spin, verbose=0)
    return _run(mol, kind, fitted)


def _run(mol, kind, fitted=False, field=None, dm0=None):
    mf = getattr(scf, kind)(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if field is not None:
        h = scf.hf.get_hcore(mol)+np.einsum('x,xij->ij', field, mol.intor('int1e_r'))
        mf.get_hcore = lambda *args: h
    mf.run(dm0, conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=200)
    assert mf.converged
    return mf


def _energy(mf, method, **kw):
    r = cf.kernel(mf, method, conv_tol=1e-11, conv_tol_normt=1e-9, **kw)
    assert r.converged
    return r.e_tot


@pytest.mark.parametrize('name, method, frozen, aux, options', [
    ('water', 'mp3', 1, None, {}),
    ('nh2', 'mp4(sdq)', 1, 'cc-pvdz-ri', {}),
    ('water', 'mp4', 1, None, {}),
    ('nh2', 'mp4', 0, None, {}),
    ('water', 'ccd', 0, 'cc-pvdz-ri', {}),
    ('nh2', 'ccd', 1, None, {}),
    ('water', 'qcisd', 1, None, {}),
    ('nh2', 'qcisd', 0, 'cc-pvdz-ri', {}),
    ('water', 'qcisd(t)', 0, None, {}),
    ('nh2', 'qcisd(t)', 1, None, {}),
    ('ch2', 'cisd', 1, None, {}),
    ('nh2', 'cepa(0)', 1, None, {}),
    ('nh2', 'acpf', 1, 'cc-pvdz-ri', {}),
    ('water', 'aqcc', 1, None, {}),
    ('nh2', 'cepa(1)', 1, None, {}),
    ('nh2', 'cepa(1)', 1, None, {'localize': True}),
    ('water', 'cepa(1)', 0, 'cc-pvdz-ri', {'localize': True}),
    ('nh2', 'qcisd', 1, 'cc-pvdz-ri', {'scf': 'fitted'}),
])
def test_finite_differences(name, method, frozen, aux, options):
    """Gradient along a random direction and dipole along a random field,
    both with the error of the two-point formula at two steps."""
    options = dict(options)
    fitted = options.pop('scf', None) is not None
    kw = dict(frozen=frozen, auxbasis=aux, **options)
    mf = reference(name, fitted)
    mol, kind = mf.mol, ATOMS[name][0]
    r = cg.kernel(mf, method, **kw)
    assert r.converged
    assert abs(r.e_tot-_energy(mf, method, **kw)) < 1e-9
    assert abs(r.e_density-r.e_corr) < 1e-9
    assert abs(np.einsum('sij,ji->s', r.dm1, mf.get_ovlp())-mol.nelec).max() < 1e-10
    assert abs(r.de.sum(0)).max() < 1e-9                                # translation
    assert abs(np.cross(mol.atom_coords(), r.de).sum(0)).max() < 2e-6   # rotation, SCF gradient

    rng, dm0 = np.random.default_rng(5), mf.make_rdm1()
    x, f = rng.normal(size=(mol.natm, 3)), rng.normal(size=3)
    x, f = x/np.linalg.norm(x), f/np.linalg.norm(f)

    def moved(h):
        new = mol.set_geom_(mol.atom_coords()+h*x, unit='Bohr', inplace=False)
        return _energy(_run(new, kind, fitted, dm0=dm0), method, **kw)

    def polarized(h):
        return _energy(_run(mol, kind, fitted, h*f, dm0), method, **kw)

    nuclear = f @ np.einsum('i,ix->x', mol.atom_charges(), mol.atom_coords())
    for energy, exact, step in ((moved, np.sum(r.de*x), 4e-3),
                                (polarized, nuclear-r.dipole @ f/nist.AU2DEBYE, 1e-3)):
        a, b = ((energy(h)-energy(-h))/(2*h)-exact for h in (step, 2*step))
        assert abs(b) < 5e-5 and abs(4*a-b)/3 < 1.5e-7, (a, b)


def test_quadratic_transpose():
    """d<l|Q(t, t)>/dt against differences, which are exact for a quadratic
    form, and <l|Q|t> from its integral derivative."""
    rng = np.random.default_rng(2)
    for name in ('water', 'nh2'):
        mf = reference(name)
        xp, c, eps, nocc, restricted = cf._reference(mf, 1)
        eng = cf._Engine(cf._integrals(mf, xp, c, nocc, restricted, None), eps, restricted, xp)

        def random():
            x1 = [rng.normal(size=(len(o), len(v))) for o, v in zip(eng.eo, eng.ev)]
            x2 = {}
            for s, u in cf._PAIRS:
                y = rng.normal(size=(nocc[s], nocc[u], len(eng.ev[s]), len(eng.ev[u])))
                y = y-y.transpose(1, 0, 2, 3) if s == u else y
                x2[s, u] = y-y.transpose(0, 1, 3, 2) if s == u else y
            if restricted:
                x1[1] = x1[0]
                x2[0, 1] = x2[0, 1]+x2[0, 1].transpose(1, 0, 3, 2)
                eng.pack2(x2)
            return x1, x2

        def full(r):
            r1, r2 = r
            return (r1*2, eng.pack2(r2)) if restricted else (r1, r2)

        t, d, lam = random(), random(), random()

        def q(h):
            x = cg._plus((1., t), (h, d))
            return cg._dot(*lam, *full(eng.residual(*x, dress=x, bare=False)))
        exact = cg._dot(*full(cg._Quadratic(eng, *t)(*lam)), *d)
        assert abs((q(1)-q(-1))/2-exact) < 1e-10*abs(q(1))

        # <l|L + Q|t> is linear in the integrals
        for add, value in (
                (cg._add_quadratic, q(0)),
                (cg._add_bare, cg._dot(*lam, *full(eng.residual(*t))))):
            bar = cg._ExactBar(eng.ints, restricted)
            add(eng, cg._adder(eng, bar), *lam, *t)
            e = sum(np.vdot(w, eng.ints.eri[p]) for p, w in bar.w.items())
            assert abs(e-value) < 1e-10*abs(value)


def test_two_electrons_equal_fci():
    """Singlet: gradient and density of full CI. Triplet: its energy
    differences."""
    atom = 'H 0 0 0; H 0 .2 .9'
    mol = gto.M(atom=atom, basis='cc-pvdz', verbose=0)
    mf = _run(mol, 'RHF')
    mc = mcscf.CASCI(mf, mol.nao, 2)
    mc.fcisolver.conv_tol = 1e-14
    mc.kernel()
    de = mc.nuc_grad_method().kernel()
    for method in ('cisd', 'qcisd', 'qcisd(t)', 'acpf', 'aqcc', 'cepa(1)'):
        r = cg.kernel(mf, method)
        assert abs(r.de-de).max() < 1e-7
        assert abs(r.dm1.sum(0)-mc.make_rdm1()).max() < 1e-7

    def exact(z):
        m = gto.M(atom=f'H 0 0 0; H 0 0 {z}', unit='Bohr', basis='6-31g', spin=2, verbose=0)
        solver = fci.FCI(_run(m, 'UHF'))
        solver.conv_tol = 1e-14
        return solver.kernel()[0]
    m = gto.M(atom='H 0 0 0; H 0 0 1.7', unit='Bohr', basis='6-31g', spin=2, verbose=0)
    a, b = ((exact(1.7+h)-exact(1.7-h))/(2*h) for h in (.004, .008))
    for method in ('cisd', 'cepa(1)'):
        assert abs(cg.kernel(_run(m, 'UHF'), method).de[1, 2]-(4*a-b)/3) < 1e-7


def test_cisd_of_pyscf():
    """The default response tolerance of PySCF limits the agreement."""
    for name in ('water', 'nh2'):
        mf = reference(name)
        ref = ci.CISD(mf, frozen=1).run(conv_tol=1e-12, max_cycle=200)
        r = cg.kernel(mf, 'cisd', frozen=1)
        assert abs(r.e_tot-ref.e_tot) < 1e-9
        assert abs(r.de-ref.nuc_grad_method().kernel()).max() < 1e-6


def test_restricted_equals_unrestricted():
    mf = reference('water')
    up = mf.to_uhf()
    for method in ('mp4', 'qcisd(t)', 'aqcc', 'cepa(1)'):
        for aux in (None, 'cc-pvdz-ri'):
            a, b = (cg.kernel(x, method, frozen=1, auxbasis=aux) for x in (mf, up))
            assert abs(a.de-b.de).max() < 1e-8 and abs(a.dm1-b.dm1).max() < 1e-8


def test_energy_only_methods():
    for method in ('nacpf', 'acpf/2', 'ncepa/1', 'ncepa/2', 'ncepa/3', 'cpf/1', 'ncpf/1'):
        with pytest.raises(NotImplementedError):
            cg.kernel(reference('water'), method)


def test_localized_orbitals_with_free_rotations():
    """The bond orbitals of N2 can rotate about the axis. The canonical pi
    orbitals are degenerate, where CEPA(1) has no derivative."""
    mf = reference('n2')
    with pytest.raises(ValueError, match='degenerate'):
        cg.kernel(mf, 'cepa(1)', frozen=2)
    r = cg.kernel(mf, 'cepa(1)', frozen=2, localize=True)
    axis = mf.mol.atom_coords()[1]
    axis = axis/np.linalg.norm(axis)

    def energy(h):
        x = mf.mol.atom_coords()
        x[1] += h*axis
        new = mf.mol.set_geom_(x, unit='Bohr', inplace=False)
        return _energy(_run(new, 'RHF'), 'cepa(1)', frozen=2, localize=True)
    a, b = ((energy(h)-energy(-h))/(2*h) for h in (.004, .008))
    assert abs(r.de[1] @ axis-(4*a-b)/3) < 1.5e-7
    assert abs(r.de[1]-r.de[1] @ axis*axis).max() < 1e-7


def test_unsupported_input():
    mf = reference('water')
    for bad in ('ccsd', 'mp5'):
        with pytest.raises(ValueError):
            cg.kernel(mf, bad)
    with pytest.raises(ValueError):
        cg.kernel(mf, 'acpf', localize=True)
    with pytest.raises(MemoryError):
        cg.kernel(mf, 'mp3', max_memory=1)
    with pytest.raises(NotImplementedError):
        cg.kernel(mf.mol.RKS(), 'mp3')
    r = cg.kernel(mf, 'ccd', max_cycle=2, gradient=False)
    assert not r.converged and r.de is None


def test_gpu_matches_the_host():
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for name in ('water', 'nh2'):
        for fitted in (False, True):
            mf = reference(name, fitted)
            gpu = mf.to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-8)
            for method in ('mp4', 'qcisd(t)', 'aqcc'):
                a, b = (cg.kernel(x, method, auxbasis='cc-pvdz-ri', frozen=1) for x in (mf, gpu))
                assert a.converged and b.converged and abs(b.e_density-b.e_corr) < 1e-8
                assert abs(a.de-b.de).max() < 1e-6 and abs(a.dm1-b.dm1).max() < 1e-6
    with pytest.raises(NotImplementedError):
        cg.kernel(gpu, 'mp3')
