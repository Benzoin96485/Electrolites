"""Correlation methods in a polarizable continuum (docs/M3_SOLVENT_CORR.md)."""
import numpy as np
import pytest
from pyscf import dft, gto, mp, qmmm, scf
from pyscf.solvent.pcm import PCM

from electrolites import cas_pcm, eda_nocv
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


def test_vacuum_limit():
    mol = gto.M(atom=NH2, spin=1, basis='sto-3g', verbose=0)
    mf, vac = run(mol, eps=1.), run(mol, vacuum=True)
    a, b = sc.MP2(mf).run(), sc.MP2(vac).run()
    assert abs(a.e_tot-b.e_tot) < 1e-8 and abs(a.gradient()-b.gradient()).max() < 1e-7
    # The shared response driver must not retain derivative intermediates.
    for result in (a, b):
        assert result.__dict__.get('_gradient_inputs') is None
        assert not {'prel', 'gam', 'w'}.intersection(result._ints)
    assert abs(a.make_rdm1()-b.make_rdm1()).max() < 1e-7


def test_spin_unrestricted_closed_shell(water):
    u = run(water.mol, uhf=True)
    a, b = (sc.MP2(x, auxbasis='def2-svp-ri').run() for x in (water, u))
    assert abs(a.e_tot-b.e_tot) < 1e-8
    assert abs(a.gradient()-b.gradient()).max() < 1e-6


def test_one_electron():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.1', charge=1, spin=1, basis='6-31g', verbose=0)
    with pytest.raises(ValueError, match='one-electron'):
        sc.MP2(scf.UHF(mol).PCM().run())
    mf = scf.uhf.UHF(mol).PCM(pcm(mol)).run(conv_tol=1e-13, conv_tol_grad=1e-8)
    assert mf.with_solvent.e < -.1
    r = sc.MP2(mf, 'def2-svp-ri').run()
    assert abs(r.e_corr) < 1e-12 and abs(r.e_tot-mf.e_tot) < 1e-10
    assert abs(r.gradient()-mf.nuc_grad_method().kernel()).max() < 1e-7


GRADIENTS = [
    (WATER, 0, dict(method='IEF-PCM'), sc.MP2, dict(kappa=1.1, frozen=1, c_os=1.2, c_ss=.3)),
    (NH2, 1, dict(xc=B2PLYP), sc.MP2, dict(c_os=.27, c_ss=.27, frozen=1)),
    (WATER, 0, dict(xc=B2PLYP, method='SS(V)PE', fit='def2-svp-jkfit'), sc.MP2,
     dict(c_os=.27, c_ss=.27)),
]


@pytest.mark.parametrize('case', range(len(GRADIENTS)))
def test_gradient(case):
    atom, spin, ref, method, kw = GRADIENTS[case]
    mol = gto.M(atom=atom, spin=spin, basis='6-31g', verbose=0)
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


def test_relaxed_dipole():
    """The solute dipole from energies in finite fields, solvent response included."""
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    z = mol.intor('int1e_r')[2]
    h0 = scf.hf.get_hcore(mol)

    def solve(f):
        mf = dft.RKS(mol, xc=B2PLYP).set(
            grids=dft.gen_grid.Grids(mol).set(level=0))
        mf.get_hcore = lambda *args: h0+f*z
        mf = mf.PCM(pcm(mol))
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-8)
        return sc.MP2(mf, 'def2-svp-ri', c_os=.27, c_ss=.27).run()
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
    for scale in (True, 1j, np.nan, np.inf):
        with pytest.raises(ValueError, match='MP2 spin scale'):
            sc.MP2(water, c_ss=scale)
    with pytest.raises(ValueError, match='solvent is needed'):
        sc.in_field(scf.RHF(mol).run())
    with pytest.raises(ValueError, match='converge the SCF'):
        sc.MP2(scf.RHF(mol).PCM())
    with pytest.raises(NotImplementedError, match='PCM'):
        sc.in_field(scf.RHF(mol).ddCOSMO().run())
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


def test_solvent_benchmark_files(tmp_path):
    """Exercise the ORCA parser on minimal records without running ORCA."""
    import json

    from benchmarks import solvent_corr as bench

    archive = json.loads(bench.DATA.read_text())
    bench.inputs(tmp_path)
    assert {p.parent.name for p in tmp_path.glob('*/calc.inp')} == set(archive)
    with pytest.raises(FileExistsError):
        bench.inputs(tmp_path)
    for name, values in archive.items():
        folder = tmp_path/name
        if name.startswith('eda'):
            lines = [f'Bond Energy {values["interaction"]:.17e}',
                     f'Orbital Energy {values["orbital_ts"]:.17e}',
                     f'Electrostatic Energy {values["electrostatic"]:.17e}',
                     f'Pauli Energy {values["pauli_kinetic_potential"]:.17e}',
                     f'Delta E^0(XC) {values["delta_xc0"]:.17e}',
                     f'Delta CPCM Dielectric {values["solvent"]:.17e}']
        else:
            lines = [f'FINAL SINGLE POINT ENERGY {values["e_tot"]:.17e}']
            if 'gradient' in values:
                g = '\n'.join(f'{x:.17e}' for x in values['gradient'])
                (folder/'calc.engrad').write_text(f'gradient in Eh/bohr\n{g}\natomic\n')
        (folder/'calc.out').write_text('\n'.join(lines)+'\nORCA TERMINATED NORMALLY\n')
    gradient = tmp_path/'nh2_mp2_cpcm'/'calc.engrad'
    original = gradient.read_text()
    gradient.write_text('gradient in Eh/bohr\n0.0\n')
    with pytest.raises(ValueError, match='incomplete gradient'):
        bench.collect(tmp_path)
    gradient.write_text(original)
    bench.collect(tmp_path)
    assert json.loads((tmp_path/bench.DATA.name).read_text()) == archive
    with pytest.raises(FileExistsError):
        bench.collect(tmp_path)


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
    x, y = (sc.MP2(m, ri, kappa=1.1).run() for m in (a, b))
    assert abs(x.e_tot-y.e_tot) < 1e-7
    assert abs(x.gradient()-y.gradient()).max() < 1e-6
    k = (dft.UKS if spin else dft.RKS)(mol, xc=B2PLYP)
    k.grids.atom_grid, k.grids.prune = (50, 194), None
    k = k.PCM(pcm(mol, method)).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    x, y = (sc.MP2(m, ri, c_os=.27, c_ss=.27).run() for m in (k, gpu(B2PLYP)))
    assert abs(x.e_tot-y.e_tot) < 1e-7 and abs(x.gradient()-y.gradient()).max() < 1e-6


def test_gpu_vacuum():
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
