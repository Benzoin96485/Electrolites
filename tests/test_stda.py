"""sTDA and sTD-DFT against explicit sums, exact limits and invariances.

The explicit vacuum checks use arbitrary round hardnesses. The solvent
checks use the rounded Table III values independently of the built-in table.
"""
import numpy as np
import pytest
from pyscf import dft, gto, lo, scf
from pyscf.data.nist import HARTREE2EV

from benchmarks import stda as bench
from electrolites import stda

ETA = dict(H=6., C=5., N=7., O=8., Ne=11.)
WATER = 'O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692'
PEROXIDE = 'O 0 .7375 -.0528; O 0 -.7375 -.0528; H .819 .817 .422; H -.819 -.817 .422'
FULL = dict(ethresh=1e6)


def _run(atom, xc=None, spin=0, unrestricted=False, basis='6-31g'):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    if xc:
        mf = (dft.UKS if spin or unrestricted else dft.RKS)(mol, xc=xc)
        mf.grids.level = 1
    else:
        mf = (scf.UHF if spin or unrestricted else scf.RHF)(mol)
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def water():
    return _run(WATER, 'pbe0')


@pytest.fixture(scope='module')
def peroxide():
    return _run(PEROXIDE, 'b3lyp', basis='sto-3g')


@pytest.fixture(scope='module')
def radical():
    return _run('O 0 0 0; H 0 .3 .93', 'pbe0', spin=1)


def _explicit(mf, singlet=True, hardness=ETA):
    """Literal double sums over atoms for every pair of configurations."""
    mol = mf.mol
    ax, alpha, beta = stda.parameters(mf)
    eta = [2*hardness[mol.atom_symbol(i)]/HARTREE2EV for i in range(mol.natm)]
    slices = mol.aoslice_by_atom()[:, 2:]
    xyz = mol.atom_coords()
    loewdin = np.linalg.inv(lo.orth.lowdin(mf.get_ovlp()))
    restricted = mf.mo_occ.ndim == 1
    s = (2. if singlet else 0.) if restricted else 1.
    config, charges, energy = [], [], []
    for m, (occ, e, c) in enumerate(zip(*(np.atleast_2d(k) for k in (mf.mo_occ, mf.mo_energy)),
                                        [mf.mo_coeff] if restricted else mf.mo_coeff)):
        cl = loewdin @ c
        charges.append(np.array([cl[p:q].T @ cl[p:q] for p, q in slices]))
        energy.append(e)
        no = np.count_nonzero(occ)
        config += [(m, i, a) for i in range(no) for a in range(no, len(e))]

    def damped(x, y, scale, power):
        r = np.linalg.norm(xyz[x]-xyz[y])
        hard = scale*.5*(eta[x]+eta[y])
        return 0. if not hard else (r**power+hard**-power)**(-1/power)

    atoms = range(mol.natm)
    gk = [[damped(x, y, 1., alpha) for y in atoms] for x in atoms]
    gj = [[damped(x, y, ax, beta) for y in atoms] for x in atoms]
    a = np.zeros((len(config),)*2)
    b = np.zeros_like(a)
    for p, (m, i, k) in enumerate(config):
        for q, (n, j, h) in enumerate(config):
            u, v = charges[m], charges[n]
            if p == q:
                a[p, q] = energy[m][k]-energy[m][i]
            for x in atoms:
                for y in atoms:
                    a[p, q] += s*u[x, i, k]*gk[x][y]*v[y, j, h]
                    b[p, q] += s*u[x, i, k]*gk[x][y]*v[y, h, j]
                    if m == n:
                        a[p, q] -= u[x, i, j]*gj[x][y]*u[y, k, h]
                        b[p, q] -= ax*u[x, i, h]*gk[x][y]*u[y, k, j]
    return config, a, b


@pytest.mark.parametrize('case', ['singlet', 'triplet', 'uks'])
def test_explicit_sums(case, peroxide, radical):
    mf = radical if case == 'uks' else peroxide
    config, a, b = _explicit(mf, case != 'triplet')
    got = stda.matrices(mf, ETA, singlet=case != 'triplet', block_size=7, **FULL)
    assert [tuple(k) for k in got['configurations']] == config
    assert abs(got['a']-a).max() < 1e-11 and abs(got['b']-b).max() < 1e-11
    # Nonsymmetric eigenproblem instead of the symmetric reduction.
    for tda, matrix in ((True, a), (False, np.block([[a, b], [-b, -a]]))):
        ref = np.sort(np.linalg.eigvals(matrix).real)[-len(a):]
        r = stda.analyze(mf, ETA, tda=tda, singlet=case != 'triplet', **FULL)
        assert abs(r['energy']-ref).max() < 1e-8
        if case == 'triplet':
            assert not r['f_length'].any() and not r['R_velocity'].any()


@pytest.mark.parametrize('tda', [True, False])
def test_strengths(peroxide, tda):
    mf, mol = peroxide, peroxide.mol
    r = stda.analyze(mf, ETA, tda=tda, origin=np.zeros(3), **FULL)
    no = mol.nelectron//2
    ci, ca = mf.mo_coeff[:, :no], mf.mo_coeff[:, no:]
    shape = (-1, no, ca.shape[1])
    x, y = r['x'].reshape(shape), r['y'].reshape(shape)
    with mol.with_common_orig(np.zeros(3)):
        pos, grad, ang = (mol.intor(k, comp=3) for k in ('int1e_r', 'int1e_ipovlp', 'int1e_cg_irxp'))
    d, v, m = (np.sqrt(2)*np.einsum('nia,ui,xuv,va->nx', t, ci, o, ca, optimize=True)
               for t, o in ((x+y, pos), (y-x, grad), (x-y, ang)))
    e = r['energy']
    assert np.allclose(r['f_length'], 2/3*e*(d*d).sum(1), atol=1e-10)
    assert np.allclose(r['f_velocity'], 2/3*(v*v).sum(1)/e, atol=1e-10)
    assert np.allclose(r['R_length'], .5*(d*m).sum(1), atol=1e-10)
    assert np.allclose(r['R_velocity'], .5*(v*m).sum(1)/e, atol=1e-10)
    assert abs(r['R_velocity']).max() > 1e-3
    moved = stda.analyze(mf, ETA, tda=tda, origin=(1., -2., 3.), **FULL)
    assert np.allclose(moved['R_velocity'], r['R_velocity'], atol=1e-9)
    # The complete set of roots fulfils the sum rules of the bare transitions.
    bare = np.sqrt(2)*np.einsum('ui,xuv,va->xia', ci, pos, ca)
    if tda:
        assert np.allclose(d.T @ d, np.einsum('xia,yia->xy', bare, bare), atol=1e-9)


def _brute_selection(a, ethresh, pthresh, ptlimit):
    d = np.diag(a)
    keep, shift = list(np.where(d <= ethresh)[0]), np.zeros(len(d))
    primary = list(keep)
    for c in np.where((d > ethresh) & (d <= ptlimit))[0]:
        terms = np.array([a[p, c]**2/(d[c]-d[p]) for p in primary])
        if terms.sum() > pthresh:
            keep.append(c)
        else:
            shift[primary] -= terms
    keep = np.sort(keep)
    return keep, shift[keep]


@pytest.mark.parametrize('case,limit', [('water', None), ('water', 45.), ('uks', None)])
def test_selection(case, limit, water, radical):
    mf = radical if case == 'uks' else water
    full = stda.matrices(mf, ETA, **FULL)
    keep, shift = _brute_selection(full['a'], 20/HARTREE2EV, 2e-5,
                                   np.inf if limit is None else limit/HARTREE2EV)
    got = stda.matrices(mf, ETA, ethresh=20., pthresh=2e-5, ptlimit=limit, block_size=3)
    order = np.lexsort(got['configurations'].T[::-1])
    assert np.array_equal(got['configurations'][order], full['configurations'][keep])
    assert 0 < got['primary'].sum() < len(order) < len(full['a'])
    assert np.allclose(got['pt_shift'][order], shift, atol=1e-13) and shift.min() < -1e-5
    grid = np.ix_(order, order)
    assert np.allclose(got['a'][grid], full['a'][np.ix_(keep, keep)]+np.diag(shift), atol=1e-12)
    assert np.allclose(got['b'][grid], full['b'][np.ix_(keep, keep)], atol=1e-12)
    plain = stda.matrices(mf, ETA, ethresh=20., pthresh=2e-5, ptlimit=limit, pt_shift=False)
    assert np.allclose(plain['a'][grid], full['a'][np.ix_(keep, keep)], atol=1e-12)


@pytest.mark.parametrize('tda', [True, False])
def test_threshold_limit(water, tda):
    ref = stda.analyze(water, ETA, tda=tda, nroots=3, **FULL)
    errors = []
    for pthresh in (1e-2, 1e-4, 1e-6, 1e-8):
        r = stda.analyze(water, ETA, tda=tda, nroots=3, ethresh=14., pthresh=pthresh)
        errors.append(abs(r['energy']-ref['energy']).max())
    assert errors[0] > 5e-6 and errors[2] < errors[0]/10 and errors[3] < 1e-8
    # The limit in ethresh, without any perturbative selection.
    errors = [abs(stda.analyze(water, ETA, tda=tda, nroots=3, ethresh=k, ptlimit=k, pt_shift=False)['energy']
                  - ref['energy']).max() for k in (14., 60., 700.)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-10


@pytest.mark.parametrize('tda', [True, False])
def test_unrestricted_closed_shell(water, tda):
    u = _run(WATER, 'pbe0', unrestricted=True)
    r = stda.analyze(u, ETA, tda=tda, **FULL)
    s, t = (stda.analyze(water, ETA, tda=tda, singlet=k, **FULL) for k in (True, False))
    assert abs(r['energy']-np.sort(np.r_[s['energy'], t['energy']])).max() < 1e-7
    for key in ('f_length', 'f_velocity'):
        for lo_, hi in ((0., .5), (.5, .8), (.8, 1.2), (1.2, 100.)):
            sums = [k[key][(k['energy'] > lo_) & (k['energy'] < hi)].sum() for k in (r, s)]
            assert abs(sums[0]-sums[1]) < 1e-5


def test_rigid_motion(peroxide):
    rng = np.random.default_rng(4)
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    q *= np.linalg.det(q)
    mol = peroxide.mol
    xyz = mol.atom_coords(unit='Ang')
    ref = stda.analyze(peroxide, ETA, tda=False, ethresh=30.)
    for matrix, sign in ((q, 1), (-q, -1)):
        atom = list(zip(mol.elements, xyz @ matrix.T+[3., -5., 2.]))
        mf = _run(atom, basis='sto-3g')
        base = _run(PEROXIDE, basis='sto-3g')
        a, b = (stda.analyze(k, ETA, tda=False, ethresh=30.) for k in (base, mf))
        assert abs(a['energy']-b['energy']).max() < 1e-7
        for key in ('f_length', 'f_velocity', 'R_length', 'R_velocity'):
            factor = sign if key[0] == 'R' else 1
            assert abs(a[key]-factor*b[key]).max() < 1e-5
    assert len(ref['energy'])


@pytest.mark.parametrize('tda', [True, False])
def test_size_consistency(tda):
    one = _run('H 0 0 0; O 0 0 .97; H .9 0 1.2', basis='sto-3g')
    distance = 1e5
    two = _run(f'H 0 0 0; O 0 0 .97; H .9 0 1.2; H 0 {distance} 0; O 0 {distance} .97; '
               f'H .9 {distance} 1.2', basis='sto-3g')
    a = stda.analyze(one, ETA, tda=tda, **FULL)
    b = stda.analyze(two, ETA, tda=tda, multipoles=False, **FULL)
    for e, f in zip(a['energy'], a['f_length']):
        near = abs(b['energy']-e) < 1e-6
        assert near.sum() >= 2
        assert abs(b['f_length'][near].sum()-2*f) < 1e-4
    # The remaining roots are charge transfer at the orbital gap minus 1/R.
    no = one.mol.nelectron//2
    gap = np.sort((one.mo_energy[None, no:]-one.mo_energy[:no, None]).ravel())
    r = distance/.529177210903
    ref = np.sort(np.r_[a['energy'], a['energy'], gap-1/r, gap-1/r])
    assert abs(b['energy']-ref).max() < 1e-6


def test_single_atom():
    # Interatomic terms vanish and orthogonality removes K.
    mf = _run('Ne 0 0 0', 'pbe0')
    r = stda.analyze(mf, ETA, **FULL)
    gap = np.sort((mf.mo_energy[None, 5:]-mf.mo_energy[:5, None]).ravel())
    assert abs(r['energy']-gap+.5*ETA['Ne']/HARTREE2EV).max() < 1e-9


def test_gammas():
    mol = gto.M(atom='O 0 0 0; H 0 0 60', basis='sto-3g', spin=1, verbose=0)
    k, j = stda.gammas(mol, stda.Parameters(.25, 1.54, .6575), ETA)
    eta = 2*np.array([8., 6.])/HARTREE2EV
    assert np.allclose(np.diag(k), eta) and np.allclose(np.diag(j), .25*eta)
    r = 60/.529177210903
    assert abs(k[0, 1]*r-1) < 5e-3
    # Large published exponents and near contacts stay finite.
    k, j = stda.gammas(mol, stda.Parameters(.56, 300., 300.), [8., 6.])
    assert np.isfinite(k).all() and abs(k[0, 1]*r-1) < 1e-10


def test_parameters(water):
    assert np.allclose(stda.parameters(water), (.25, 1.54, .6575))
    assert np.allclose(stda.parameters(scf.RHF(water.mol)), (1., 1.9, 2.03))
    assert np.allclose(stda.parameters(dft.RKS(water.mol, xc='pbe')), (0., 1.42, .2))
    assert np.allclose(stda.parameters(dft.RKS(water.mol, xc='camb3lyp')), (.38, .9, 1.86))
    assert np.allclose(stda.parameters(dft.RKS(water.mol, xc='wb97x')), (.56, 4.58, 8.))
    with pytest.raises(ValueError, match='no published'):
        stda.parameters(dft.RKS(water.mol, xc='hse06'))


@pytest.mark.parametrize('name', bench.FAST)
def test_orca(name):
    r = bench.compare(name)
    assert r['parameters'] < 1e-10 and r['roots'][0] == r['roots'][1] and r['same_selection']
    assert r['orbital_ev'] < 1e-3 and r['energy_ev'] < 1e-4
    assert r['f_length'] < 1e-5 and r['f_velocity'] < 1e-5
    assert r['R_length_cgs'] < 2e-3 and r['R_velocity_cgs'] < 2e-3


def test_hardness_table():
    eta = stda.HARDNESS
    assert len(eta) == 103 and list(eta)[::51] == ['H', 'Te', 'Lr']
    # The article fits each period linearly in 1/r and 1/r grows evenly along each
    # subshell. This detects the misprints of its Table II for N, Pb and Md.
    values = np.array(list(eta.values()))
    for first, last in ((3, 10), (11, 18), (21, 30), (39, 48), (57, 71), (81, 86), (97, 102)):
        step = np.diff(values[first-1:last])
        assert np.ptp(step) < 3e-3
    # Experimental I - A of hydrogen in eV against the one-center repulsion.
    assert abs(2*eta['H']-(13.598-.754)) < .03


def test_mo_window(water):
    e, no = water.mo_energy*HARTREE2EV, 5
    full = stda.matrices(water, ETA, **FULL)
    r = stda.matrices(water, ETA, mo_window=30., **FULL)
    config = full['configurations']
    keep = (e[config[:, 1]] >= e[no]-30.) & (e[config[:, 2]] <= e[no-1]+30.)
    assert 0 < keep.sum() < len(keep) and np.array_equal(r['configurations'], config[keep])
    assert np.allclose(r['a'], full['a'][np.ix_(keep, keep)], atol=1e-12)


def test_orca_parameters():
    mol = gto.M(atom='H 0 0 0; F 0 0 .9', basis='sto-3g', verbose=0)
    for ref in bench.cases().values():
        par = stda.parameters(dft.RKS(mol, xc=ref['xc'].lower().replace('-', '')))
        assert np.allclose(par, [ref[k] for k in par._fields], atol=1e-10)


def test_gpu(water, radical):
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    from gpu4pyscf import dft as gpu_dft
    for ref, module in ((water, gpu_dft.RKS), (radical, gpu_dft.UKS)):
        mf = module(ref.mol, xc='pbe0')
        mf.grids.level = 3
        mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
        # The same orbitals on the host give a direct comparison.
        same = ref.copy()
        same.mo_coeff, same.mo_occ, same.mo_energy = (k.get() for k in (mf.mo_coeff, mf.mo_occ, mf.mo_energy))
        for tda in (True, False):
            options = dict(tda=tda, ethresh=25., pthresh=2e-5)
            a, b = (stda.matrices(k, ETA, **options) for k in (mf, same))
            assert isinstance(a['a'], cp.ndarray)
            assert np.array_equal(a['configurations'], b['configurations'])
            for key in ('a',) if tda else ('a', 'b'):
                assert abs(a[key].get()-b[key]).max() < 1e-11
            a, b = (stda.analyze(k, ETA, **options) for k in (mf, same))
            assert a['backend'] == 'gpu' and b['backend'] == 'cpu'
            for key in ('energy', 'f_length', 'f_velocity', 'R_length', 'R_velocity'):
                assert abs(a[key]-b[key]).max() < 1e-9


def test_errors(water, radical):
    for bad in (dict(H=6.), dict(H=6., O=-1.), [1., 2.]):
        with pytest.raises(ValueError, match='hardness'):
            stda.analyze(water, bad)
    for options in (dict(ethresh=0.), dict(ethresh=1e-3), dict(pthresh=-1.), dict(ptlimit=1.),
                    dict(nroots=0), dict(nroots=10**6), dict(block_size=0), dict(tda=1),
                    dict(mo_window=-1.)):
        with pytest.raises(ValueError):
            stda.analyze(water, ETA, **options)
    with pytest.raises(ValueError, match='restricted'):
        stda.analyze(radical, ETA, singlet=False)
    with pytest.raises(MemoryError):
        stda.analyze(water, ETA, max_memory=1e-3)
    with pytest.raises(NotImplementedError):
        stda.analyze(_run('O 0 0 0; H 0 .3 .93', spin=1).to_rhf().set(converged=True), ETA)
    with pytest.raises(ValueError, match='converged'):
        stda.analyze(scf.RHF(water.mol), ETA)


@pytest.mark.parametrize('atom,spin,singlet,method', [
    ('S', 0, True, 'C-PCM'), ('S', 0, False, 'COSMO'), ('P', 1, True, 'C-PCM')])
def test_polarized_explicit_sums(atom, spin, singlet, method, monkeypatch):
    mol = gto.M(atom=atom+' 0 0 0; H .06 1.01 .89; H -.08 -1.05 .8',
                spin=spin, basis='sto-3g', verbose=0)
    mf = dft.KS(mol, xc='pbe0').PCM()
    mf.with_solvent.set(method=method, eps=78., lebedev_order=11)
    mf.grids.level = 1
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    assert mf.converged and mf.scf_summary['e_solvent'] < -1.e-4
    # Grimme (2013), Sec. V.G: solvent in SCF, no response to a transition.
    def unexpected(*args, **kwargs):
        pytest.fail('solvent response evaluated in a simplified matrix')

    monkeypatch.setattr(mf.with_solvent, '_B_dot_x', unexpected)
    expected = dict(H=6.4300, P=4.7258, S=5.2960)
    config, a, b = _explicit(mf, singlet, expected)
    options = dict(solvent='orbitals', singlet=singlet, block_size=7, **FULL)
    got = stda.matrices(mf, **options)
    assert got['solvent'] == dict(mode='orbitals', method=method, eps=78., linear_response=False)
    assert np.array_equal(got['configurations'], config)
    assert abs(got['a']-a).max() < 1.e-11 and abs(got['b']-b).max() < 1.e-11
    for tda, matrix in ((True, a), (False, np.block([[a, b], [-b, -a]]))):
        result = stda.analyze(mf, tda=tda, **options)
        ev = np.linalg.eigvals(matrix)
        assert abs(ev.imag).max() < 1.e-10
        assert abs(result['energy']-np.sort(ev.real)[-len(a):]).max() < 1.e-9
        assert result['solvent'] == got['solvent']


def test_limit_and_solvent_guards():
    mol = gto.M(atom='S 0 0 0; H .06 1.01 .89; H -.08 -1.05 .8', basis='sto-3g', verbose=0)
    bare = scf.RHF(mol).run(conv_tol=1.e-12)
    mf = bare.PCM()
    with pytest.raises(ValueError, match='rerun SCF'):
        stda.matrices(mf, solvent='orbitals', **FULL)
    mf.with_solvent.set(eps=1., lebedev_order=11)
    mf.run(conv_tol=1.e-12)
    ref = stda.analyze(bare, **FULL)
    limit = stda.analyze(mf, solvent='orbitals', **FULL)
    assert abs(ref['energy']-limit['energy']).max() < 1.e-8
    assert 'solvent' not in ref
    with pytest.raises(NotImplementedError, match='orbitals'):
        stda.analyze(mf, **FULL)
    with pytest.raises(ValueError, match='solvated SCF'):
        stda.matrices(bare, solvent='orbitals')
    with pytest.raises(ValueError, match='linear response'):
        stda.analyze(mf, solvent='lr')
    mf.with_solvent.eps = 78.
    with pytest.raises(ValueError, match='dielectric'):
        stda.matrices(mf, solvent='orbitals')
    mf.with_solvent.build()
    with pytest.raises(ValueError, match='rerun SCF'):
        stda.matrices(mf, solvent='orbitals')
    mf.with_solvent.kernel(mf.make_rdm1())
    with pytest.raises(ValueError, match='stale solvent energy'):
        stda.matrices(mf, solvent='orbitals')
    mf.with_solvent.frozen = True
    with pytest.raises(ValueError, match='frozen'):
        stda.matrices(mf, solvent='orbitals')
    mf.with_solvent.method = 'SMD'
    with pytest.raises(NotImplementedError, match='C-PCM'):
        stda.matrices(mf, solvent='orbitals')


def test_cosmo_static_scaling():
    # ORCA manual Eq. (2.112), used to match the CPCMC controls.
    mol = gto.M(atom='S 0 0 0; H .06 1.01 .89; H -.08 -1.05 .8', basis='sto-3g', verbose=0)
    eps = 6.5
    roots = []
    for method, dielectric in [('COSMO', eps), ('C-PCM', (2*eps+1)/3)]:
        mf = scf.RHF(mol).PCM()
        mf.with_solvent.set(method=method, eps=dielectric, lebedev_order=11)
        mf.run(conv_tol=1.e-12)
        roots.append(stda.analyze(mf, solvent='orbitals', tda=False, **FULL)['energy'])
    assert abs(roots[0]-roots[1]).max() < 1.e-9


def test_configuration_tiles(monkeypatch, radical):
    ref = stda.matrices(radical, ETA, ethresh=20., pthresh=2.e-5)
    original = stda._Integrals.rows
    shapes = []

    def rows(self, *args, **kwargs):
        for i, j, v, w in original(self, *args, **kwargs):
            shapes.append(v.shape)
            yield i, j, v, w

    monkeypatch.setattr(stda._Integrals, 'rows', rows)
    small = stda.matrices(radical, ETA, ethresh=20., pthresh=2.e-5, block_size=4)
    assert np.max(shapes) == 4 and len(shapes) > 10
    assert np.array_equal(ref['configurations'], small['configurations'])
    for name in ('a', 'b', 'pt_shift'):
        assert abs(ref[name]-small[name]).max() < 1.e-13
