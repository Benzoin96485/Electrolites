"""HF-3c, PBEh-3c, HSE-3c and B3LYP-3c (A06)."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import dft, gto, lib, scf

pytest.importorskip('pyscf.dispersion')

from electrolites.composite_3c import (  # noqa: E402
    basis_3c, composite, correction_gradient, correction_hessian, corrections)

DATA = json.loads((Path(__file__).parents[1]/'benchmarks'/'data'
                   / 'composite_3c_orca7.json').read_text())['rows']
METHODS = ('HF-3c', 'PBEh-3c', 'HSE-3c', 'B3LYP-3c')
WATER = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .6'
PH3 = 'P 0 0 0; H 1.1 .2 .8; H -.6 1.1 .75; H -.55 -1.05 .8'
SIH4 = 'Si 0 0 0; H .87 .87 .85; H -.85 -.86 .86; H -.85 .86 -.85; H .86 -.85 -.86'


def molecule(atom, **kwargs):
    return gto.M(atom=atom, basis={'default': [[0, [1., 1.]]]}, verbose=0, **kwargs)


def tight(mf, grid=(60, 194)):
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-7
    if hasattr(mf, 'grids'):
        mf.grids.atom_grid, mf.grids.prune = grid, None
    return mf


def benchmark():
    import importlib.util
    path = Path(__file__).parents[1]/'benchmarks'/'composite_3c.py'
    spec = importlib.util.spec_from_file_location('bench_3c', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('method,name,scf_tol', [
    ('HF-3c', 'lih', 1e-8), ('HF-3c', 'beh2', 1e-8), ('HF-3c', 'naf_mg', 1e-8),
    ('HF-3c', 'water_dimer', 1e-8), ('HF-3c', 'bf3_he_ne', 1e-8), ('HF-3c', 'no2', 1e-8),
    ('HF-3c', 'csf', 1e-8), ('HF-3c', 'h2s_hcl', 1e-8), ('PBEh-3c', 'water_dimer', 1e-7),
    ('PBEh-3c', 'formamide_hf', 1e-7), ('B3LYP-3c', 'h2s_hcl', 1e-7)])
def test_components_equal_orca(method, name, scf_tol):
    bench, ref = benchmark(), DATA[f'{method}_{name}']
    e = bench.run(method, name, basis=bench.orca_d(method))
    assert e['nao'] == ref['nao']
    assert abs(e['scf'] - ref['scf']) < scf_tol
    assert abs(e['d3'] - ref['d3']) < 1e-9
    assert abs(e['gcp'] - ref['gcp']) < 3e-9
    assert abs(e['srb'] - ref['srb']) < 3e-8


def test_heavy_element_scf_equals_orca():
    e, ref = benchmark().run('HF-3c', 'geh4'), DATA['HF-3c_geh4']
    assert abs(e['scf'] - ref['scf']) < 1e-8
    assert abs(e['srb'] - ref['srb']) < 1e-9
    assert abs(e['gcp'] - ref['gcp']) < 3e-9


def test_srb_equation():
    # E = -s sum (Z_A Z_B)^1.5 exp(-gamma R0^0.75 R) with positive falling pairs
    e = [corrections(molecule(f'C 0 0 0; O 0 0 {r}'), 'HF-3c')['srb'] for r in (1.2, 1.4, 1.6)]
    assert e[0] < e[1] < e[2] < 0
    assert abs(np.log(e[0]/e[1]) - np.log(e[1]/e[2])) < 1e-10
    assert corrections(molecule('K 0 0 0; F 0 0 2.2'), 'HF-3c')['srb'] == 0


def test_pbeh_functional():
    # Exchange enhancement and PBE correlation with beta = 0.03, written out.
    composite(molecule(PH3), 'PBEh-3c')
    n = np.array([.02, .3, 1.7])
    g = np.array([.01, .5, 2.])
    exc = dft.libxc.eval_xc('PBEH3C', np.array([n, g, 0*g, 0*g]), deriv=0)[0]
    kf = (3*np.pi**2*n)**(1/3)
    s2, kappa, mu = (g/(2*kf*n))**2, 1.0245, 10/81
    ex = -3*kf/(4*np.pi)*(1 + kappa - kappa/(1 + mu*s2/kappa))
    ec = dft.libxc.eval_xc(',PW_MOD', n, deriv=0)[0]
    beta, gamma = .03, (1 - np.log(2))/np.pi**2
    t2 = (g/(2*np.sqrt(4*kf/np.pi)*n))**2
    a = beta/gamma/(np.exp(-ec/gamma) - 1)
    ec = ec + gamma*np.log(1 + beta/gamma*t2*(1 + a*t2)/(1 + a*t2 + a*a*t2*t2))
    assert abs(exc - .58*ex - ec).max() < 1e-10
    assert abs(dft.libxc.hybrid_coeff('PBEH3C') - .42) < 1e-14


@pytest.mark.parametrize('method,atom,spin', [
    ('HF-3c', WATER, 0), ('HF-3c', 'O 0 0 0; H 0.1 0 .98', 1), ('PBEh-3c', PH3, 0),
    ('PBEh-3c', 'O 0 0 0; H 0.1 0 .98', 1), ('B3LYP-3c', WATER, 0),
    ('HSE-3c', WATER, 0), ('HSE-3c', 'N 0 0 0; H .3 .8 .4; H -.2 -.7 .6', 1)])
def test_gradient(method, atom, spin):
    mf = tight(composite(molecule(atom, spin=spin), method))
    if method == 'HSE-3c':
        # Reduce the residual orbital gradient before testing the
        # extrapolated directional derivative in open shells.
        mf.conv_tol_grad, mf.max_cycle = 1e-8, 120
    mf.kernel()
    assert mf.converged and abs(mf.get_grad(mf.mo_coeff, mf.mo_occ)).max() < 1e-6
    grad = mf.nuc_grad_method()
    if hasattr(grad, 'grid_response'):
        grad.grid_response = True
    g = grad.kernel()
    assert abs(g.sum(axis=0)).max() < 1e-8
    x, scan = mf.mol.atom_coords(), mf.as_scanner()
    v = np.random.default_rng(3).normal(size=x.shape)
    v /= np.linalg.norm(v)
    err = []
    for h in (2e-3, 1e-3):
        e = [scan(mf.mol.set_geom_(x + t*h*v, unit='Bohr', inplace=False)) for t in (1, -1)]
        err.append((e[0] - e[1])/(2*h) - (g*v).sum())
    assert abs(err[0]) < 1e-6 and abs(err[1]) < 2e-7
    assert abs((4*err[1] - err[0])/3) < 3e-8


@pytest.mark.parametrize('method', METHODS)
def test_correction_derivatives(method):
    mol = molecule('Cl 0 0 0; C 0 .2 1.8; F 1.2 0 2.3; H -.9 .6 2.2; H 0 -1.8 3.')
    parts = corrections(mol, method, grad=True)
    for key, energy in corrections(mol, method).items():
        assert abs(energy - parts[key][0]) < 1e-14
    x, h = mol.atom_coords(), 1e-3

    def energies(y):
        out = corrections(mol.set_geom_(y, unit='Bohr', inplace=False), method)
        return np.array([out[k] for k in ('d3', 'gcp', 'srb')])
    for i, k in ((0, 2), (3, 0)):
        d = np.zeros_like(x)
        d[i, k] = h
        fd = (8*(energies(x+d) - energies(x-d)) - energies(x+2*d) + energies(x-2*d))/(12*h)
        an = np.array([parts[p][1][i, k] for p in ('d3', 'gcp', 'srb')])
        assert abs(fd - an).max() < 1e-8
    hess = correction_hessian(mol, method)
    assert abs(hess - correction_hessian(mol, method, step=4e-3)).max() < 1e-6
    assert abs(hess.sum(axis=1)).max() < 1e-7
    # rotation and translation
    q = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
    moved = mol.set_geom_(x@q + 1.7, unit='Bohr', inplace=False)
    g = correction_gradient(mol, method)
    assert abs(energies(x) - energies(x@q + 1.7)).max() < 1e-12
    assert abs(correction_gradient(moved, method) - g@q).max() < 1e-11


def test_hessian_and_energy_of_hf3c():
    mf = tight(composite(molecule(WATER), 'HF-3c'))
    mf.conv_tol, mf.conv_tol_grad = 1e-14, 1e-10
    mf.kernel()
    hess = mf.Hessian().kernel()
    grad = mf.nuc_grad_method().as_scanner()
    x = mf.mol.atom_coords()
    for i, k in ((0, 1), (1, 2)):
        fd = []
        for h in (2e-3, 1e-3):
            d = np.zeros_like(x)
            d[i, k] = h
            g = [grad(mf.mol.set_geom_(x + t*d, unit='Bohr', inplace=False))[1] for t in (1, -1)]
            fd.append((g[0] - g[1])/(2*h) - hess[i, :, k])
        assert abs(fd[1]).max() < 5e-6
        assert abs(4*fd[1] - fd[0]).max()/3 < 5e-8   # the error is quadratic in h
    plain = scf.RHF(mf.mol).run(conv_tol=1e-12)
    parts = mf.components_3c()
    assert abs(plain.e_tot - parts['scf']) < 1e-9
    assert abs(sum(corrections(mf.mol, 'HF-3c').values()) + plain.e_tot - mf.e_tot) < 1e-9
    assert abs(mf.undo_3c().energy_tot() - plain.e_tot) < 1e-9


@pytest.mark.parametrize('method', METHODS)
def test_unrestricted_and_size_consistency(method):
    atom = WATER if method == 'HF-3c' else SIH4
    single = tight(composite(molecule(atom), method)).run()
    double = tight(composite(molecule(atom), method, unrestricted=True)).run()
    assert abs(single.e_tot - double.e_tot) < 1e-9
    assert abs(single.nuc_grad_method().kernel()
               - double.nuc_grad_method().kernel()).max() < 1e-6
    mol = molecule(atom)
    x = mol.atom_coords(unit='Angstrom')
    atoms = [(mol.atom_symbol(i), x[i] + [0, 0, 1000.*k]) for k in (0, 1) for i in range(mol.natm)]
    pair = tight(composite(molecule(atoms), method)).run()
    assert abs(pair.e_tot - 2*single.e_tot) < 1e-7


def test_conversions_keep_corrections():
    mol = molecule(WATER)
    ref = tight(composite(mol, 'HF-3c')).run()
    total = sum(corrections(mol, 'HF-3c').values())
    second = ref.newton().run()
    assert abs(second.e_tot - ref.e_tot) < 1e-9
    assert abs(second.nuc_grad_method().kernel() - ref.nuc_grad_method().kernel()).max() < 1e-6
    fit = tight(composite(mol, 'HF-3c', density_fit=True, auxbasis='def2-universal-jkfit')).run()
    late = tight(composite(mol, 'HF-3c')).density_fit(auxbasis='def2-universal-jkfit').run()
    assert abs(fit.e_tot - late.e_tot) < 1e-10 and 1e-9 < abs(fit.e_tot - ref.e_tot) < 1e-3
    assert abs(fit.components_3c()['scf'] + total - fit.e_tot) < 1e-10
    pcm = tight(composite(mol, 'HF-3c')).PCM().run()
    bare = tight(scf.RHF(ref.mol)).PCM().run()
    assert abs(pcm.e_tot - bare.e_tot - total) < 1e-9
    diff = pcm.nuc_grad_method().kernel() - bare.nuc_grad_method().kernel()
    assert abs(diff - correction_gradient(mol, 'HF-3c')).max() < 1e-6
    with pytest.raises(NotImplementedError):
        ref.to_uhf()


def test_geometry_optimization():
    pytest.importorskip('geometric')
    from pyscf.geomopt.geometric_solver import optimize
    mf = tight(composite(molecule(WATER), 'HF-3c'))
    mol = optimize(mf, maxsteps=20)
    grad = tight(composite(mol, 'HF-3c')).run().nuc_grad_method().kernel()
    assert abs(grad).max() < 4.5e-4


def test_basis_sets():
    h = basis_3c(['H'], 'PBEh-3c')[0]['H']
    sv = [b for b in gto.basis.load('def2-svp', 'H') if b[0] == 0]
    assert np.allclose([p[0] for s in h for p in s[1:]],
                       [1.44*p[0] for s in sv for p in s[1:]], rtol=1e-6)
    # the scaling raises the energy of the hydrogen atom by about 1 mEh
    e = [scf.UHF(gto.M(atom='H', spin=1, basis={'H': b}, verbose=0)).kernel() for b in (h, sv)]
    assert 5e-4 < e[0] - e[1] < 2e-3
    assert all(s[0] == 0 for s in basis_3c(['He'], 'PBEh-3c')[0]['He'])
    p = basis_3c(['Li', 'Be', 'Na', 'Mg', 'Cl'], 'HF-3c')[0]
    for element, exponent in zip(('Li', 'Be', 'Na', 'Mg'), (.10, .25, .05, .20)):
        assert p[element][-1] == [1, [exponent, 1.]]
    assert p['Cl'][-1] == [2, [.65, 1.]]
    override = basis_3c(['Li', 'Mg'], 'HF-3c', polarization={'Mg': .35})[0]
    assert override['Mg'][-1] == [1, [.35, 1.]]
    assert override['Li'] == p['Li']
    d = basis_3c(['B', 'C', 'F', 'Ne', 'Fe'], 'B3LYP-3c')[0]
    assert [d[x][-1][1][0] for x in ('B', 'C', 'F', 'Ne')] == [.5, .8, .8, 1.888]
    assert sum(2*s[0] + 1 for s in d['Fe']) == 31    # as in the gCP parametrization
    own = [[0, [1., 1.]]]
    assert basis_3c(['C'], 'PBEh-3c', basis={'C': own})[0]['C'] == own
    # Mole.build and user overrides must never change a cached parameter set.
    c = basis_3c(['Yb'], 'HF-3c')[1]['Yb']
    c[1][0][0] = 99
    assert basis_3c(['Yb'], 'HF-3c')[1]['Yb'][1][0][0] == -1
    mol = molecule('Yb 0 0 0; F 0 0 2.; F 2. 0 0', spin=0)
    mf = composite(mol, 'HF-3c')
    assert mf.mol.nelectron == 70 - 28 + 18


def test_dz_shells_are_the_energy_minimum(monkeypatch):
    """Atomic energies and stationarity that define the DZ sets of B-Ne."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1]/'benchmarks'))
    import dz_basis as dz
    for z, x in zip(range(5, 11), ('B', 'C', 'N', 'O', 'F', 'Ne')):
        sp = [s for s in basis_3c([x], 'PBEh-3c')[0][x] if s[0] < 2]
        assert abs(dz.Atom(sp, z).scf()[0] - dz.ENERGY_DZ[x]) < 6e-7   # article: six decimals
        s, p = [np.array(b[1:]) for b in sp if b[0] == 0], [np.array(b[1:]) for b in sp if b[0]]
        par = np.log(np.concatenate([
            *(b[:, 0] for b in s), s[0][1:, 1]/s[0][0, 1], *(b[:, 0] for b in p),
            p[0][1:, 1]/p[0][0, 1]]))
        assert abs(dz.gradient(par, z)).max() < 1e-7
    # the closed-form atomic energy against PySCF, closed shell
    ne = gto.M(atom='Ne', basis={'Ne': sp}, verbose=0)
    assert abs(scf.RHF(ne).run(conv_tol=1e-12).e_tot - dz.Atom(sp, 10).scf()[0]) < 1e-9


def test_errors():
    for step in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError, match='step'):
            correction_hessian(molecule(WATER), 'HF-3c', step=step)
    with pytest.raises(ValueError, match='unknown composite'):
        composite(molecule(WATER), 'HSE-unknown')
    with pytest.raises(ValueError, match='minix_ecp'):
        composite(molecule('Pb 0 0 0; O 0 0 1.9'), 'HF-3c', minix_ecp='wrong')
    with pytest.raises(ValueError, match='minix_ecp'):
        basis_3c(['Xe'], 'B3LYP-3c', minix_ecp='orca7')
    with pytest.raises(ValueError, match='H-Rn'):
        basis_3c(['U'], 'HF-3c')
    with pytest.raises(ValueError, match='ghost'):
        basis_3c(['X-H'], 'HF-3c')
    with pytest.raises(ValueError, match='unrestricted'):
        composite(molecule('H 0 0 0', spin=1), 'HF-3c', unrestricted=False)
    with pytest.raises(ValueError, match='density_fit'):
        composite(molecule(WATER), 'HF-3c', auxbasis='weigend')
    with pytest.raises(ValueError, match='polarization'):
        basis_3c(['C'], 'HF-3c', polarization={'C': 1.})
    with pytest.raises(ValueError, match='positive'):
        basis_3c(['Mg'], 'HF-3c', polarization={'Mg': -1.})


def test_lithium_needs_recent_library():
    from pyscf.dispersion.dftd3 import libdftd3
    mol = molecule('Li 0 0 0; H 0 0 1.6')
    if libdftd3.dftd3_get_version() < 10600:
        with pytest.raises(RuntimeError, match='1.7'):
            corrections(mol, 'PBEh-3c')
    else:
        assert abs(corrections(mol, 'PBEh-3c')['gcp'] - DATA['PBEh-3c_lih']['gcp']) < 1e-9


def test_gpu():
    cupy = pytest.importorskip('cupy')
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for method, atom, spin in (('HF-3c', WATER, 0), ('PBEh-3c', PH3, 0), ('B3LYP-3c', PH3, 0),
                               ('PBEh-3c', 'N 0 0 0; H 0 .8 .6; H 0 -.8 .63', 1)):
        # NH2 has no degenerate hole, whose orientation would change the grid error.
        mol = molecule(atom, spin=spin)
        cpu = tight(composite(mol, method)).run()
        gpu = tight(composite(mol, method, gpu=True)).run()
        assert abs(cpu.e_tot - float(gpu.e_tot)) < 1e-8
        g = lib.asarray(cpu.nuc_grad_method().kernel())
        assert abs(g - cupy.asnumpy(gpu.nuc_grad_method().kernel())).max() < 1e-6
        assert abs(gpu.to_cpu().run().e_tot - cpu.e_tot) < 1e-8
        if spin == 0:
            h = cpu.Hessian().kernel()
            # Plain PBE0 differs by 4e-5 between the two programs on this grid.
            tol = 1e-6 if method == 'HF-3c' else 1e-4
            assert abs(h - cupy.asnumpy(gpu.Hessian().kernel())).max() < tol
