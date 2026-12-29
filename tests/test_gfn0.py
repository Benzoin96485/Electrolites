"""Native GFN0 terms, independent solves and gas-phase gradients."""
from importlib.util import find_spec
import json
from math import erf, pi, sqrt

import numpy as np
import pytest

from benchmarks import gfn0 as bench
from electrolites import gfn0_data, xtb

DATA = json.loads(bench.ARCHIVE.read_text())
ORCA = json.loads(bench.ARCHIVE.with_name('xtb_orca7.json').read_text())['cases']
CASES = {**bench.cases(), **bench.probes()}


def require_gfn0():
    if not gfn0_data.archive_path().is_file():
        pytest.skip('run python -m electrolites.gfn0_data --download for optional data')
    for dep in ('torch', 'dxtb', 'tad_mctc', 'tad_dftd4'):
        if find_spec(dep) is None:
            pytest.skip('install electrolites[gfn]')
    from electrolites.gfn0 import GFN0
    return GFN0


@pytest.fixture
def driver():
    return require_gfn0()


def test_archive():
    assert DATA['version'] == bench.VERSION
    assert DATA['cases'].keys() == CASES.keys()
    assert len(CASES) == 120
    for name, case in CASES.items():
        ref = DATA['cases'][name]
        assert ref['sha256'] == bench.digest(case)
        assert abs(sum(ref['terms'].values())-ref['energy']) < 4.e-12
        assert abs(sum(ref['charges'])-case[0]) < 5.e-8
        np.testing.assert_allclose(np.sum(ref['gradient'], axis=0), 0., atol=5.e-12)
        if name in bench.ORCA:
            row = ORCA[f'{name}-external-0-gas']
            assert abs(ref['energy']-row['energy']) < 1.e-10
            np.testing.assert_allclose(ref['gradient'], row['gradient'], atol=1.e-10, rtol=0)


def test_guard_archive(tmp_path, monkeypatch):
    path = tmp_path/'parameters.tar.gz'
    monkeypatch.setenv('ELECTROLITES_GFN0_DATA', str(path))
    with pytest.raises(FileNotFoundError, match='download'):
        gfn0_data.parameters()
    path.write_bytes(b'wrong release')
    for f in (gfn0_data.parameters, gfn0_data.download):
        with pytest.raises(ValueError, match='SHA256'):
            f()


def test_independent_parameter_copy(driver):
    assert gfn0_data.download() == gfn0_data.archive_path()
    table, _ = gfn0_data.parameters()
    assert len(table) == 86
    table['O']['slater'][1] = -1
    assert gfn0_data.parameters()[0]['O']['slater'][1] > 0


def check_record(driver, name, device):
    ref = DATA['cases'][name]
    mf = driver(bench.molecule(CASES[name]), device=device).run()
    err = bench.errors(mf, mf.gradient(), ref)
    small = 6.e-9 if name in ('clm', 'mg') else 2.e-10
    assert err['energy'] < small and err['gradient'] < 2.e-10, (name, err)
    assert max(err[k] for k in ref['terms']) < small, (name, err)
    assert max(err[k] for k in ('occupations', 'charges', 'dipole')) < 6.e-9, (name, err)
    # Li2's highest virtual lies near +469 eV.
    assert err['levels_ev'] < (2.5e-6 if name == 'li2' else 1.e-7), (name, err)


def test_unpaired_closed_and_ionic(driver):
    for name in bench.cases():
        check_record(driver, name, 'cpu')


def test_supported_elements(driver):
    for name in bench.probes():
        check_record(driver, name, 'cpu')


def test_cuda(driver):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    for name in ('water', 'fecl2', 'cuhp', 'li2', 'probe_Yb', 'clm'):
        check_record(driver, name, 'cuda')


@pytest.mark.parametrize('name', ['water', 'oh', 'fecl2', 'cuhp', 'probe_Ce', 'ammonium', 'mg'])
def test_orbitals_populations_and_response(driver, name):
    case = CASES[name]
    mf = driver(bench.molecule(case)).run()
    s, h, c = mf.get_ovlp(), mf.get_hcore(), mf.mo_coeff
    np.testing.assert_allclose(mf.get_fock(), h, atol=0., rtol=0)
    np.testing.assert_allclose(c.T@s@c, np.eye(len(c)), atol=1.e-11, rtol=0)
    np.testing.assert_allclose(h@c, (s@c)*mf.mo_energy, atol=1.e-11, rtol=0)
    np.testing.assert_allclose(np.sum(mf.occupations, axis=1), mf.nelec, atol=1.e-11, rtol=0)
    dm = mf.make_rdm1(spin_resolved=True)
    np.testing.assert_allclose(np.einsum('sij,ji->s', dm, s), mf.nelec, atol=1.e-11, rtol=0)
    assert abs(np.sum(h*mf.make_rdm1())-mf.components['hamiltonian']) < 1.e-12
    for charges in (mf.charges, mf.mulliken_charges, mf.dispersion_charges):
        assert abs(sum(charges)-case[0]) < 1.e-11
    assert abs(sum(mf.spins)-case[1]+1) < 1.e-11
    assert bench.direction(case, driver, mf.gradient()) < 1.e-9


@pytest.mark.parametrize('name', ['hf', 'cuhp', 'bf'])
def test_both_diatomic_charge_solutions(driver, name):
    """Eliminate q_B = Q-q_A before differentiating the scalar quadratic."""
    mf = driver(bench.molecule(CASES[name])).run()
    table, _ = gfn0_data.parameters()
    records = [table[s] for s in mf.basis.symbols]
    r = np.linalg.norm(mf.xyz[0]-mf.xyz[1])
    rc = sum(p['covalentRadD3'] for p in records)
    raw = .5*(1+erf(7.5*(1-r/rc)))
    cn = np.logaddexp(0., 8.)-np.logaddexp(0., 8.-raw)
    for q, names in ((mf.charges, ('eeqChi', 'eeqkCN', 'eeqGam', 'eeqAlp')),
                     (mf.dispersion_charges, ('d4_chi', 'd4_kcn', 'd4_gam', 'd4_alp'))):
        chi, k, gam, w = np.array([[p[t] for t in names] for p in records]).T
        u, v = chi-k*sqrt(cn)
        a, b = gam+sqrt(2/pi)/w
        c = erf(r/np.linalg.norm(w))/r
        x = (v-u+(b-c)*mf.charge)/(a+b-2*c)
        y = mf.charge-x
        np.testing.assert_allclose(q, [x, y], atol=1.e-13, rtol=0)
        if q is mf.charges:
            val = u*x+v*y+.5*(a*x*x+b*y*y)+c*x*y
            assert abs(val-mf.components['electrostatic']) < 1.e-13


def test_entropy_and_equivalent_occupations(driver):
    mf = driver(bench.molecule(CASES['oh'])).run()
    # In the common-orbital OH doublet, the beta pi pair shares one electron.
    assert abs(mf.components['entropy']+300*3.166808578545117e-6*2*np.log(2.)) < 1.e-12
    np.testing.assert_allclose(mf.occupations[1, 2:4], .5, atol=1.e-11, rtol=0)


def test_api(driver):
    mol = bench.molecule(CASES['water'])
    mf = driver(mol).run()
    native = xtb.run(mol, gfn=0, backend='native', grad=True)
    assert native.method == 'GFN0-xTB' and native.gradient_method == 'analytic'
    assert abs(native.energy-mf.e_tot) < 1.e-13
    np.testing.assert_allclose(native.gradient, mf.gradient(), atol=1.e-12, rtol=0)
    np.testing.assert_allclose(native.dipole, native.charges@mol.atom_coords())
    assert np.max(abs(mf.charges-mf.mulliken_charges)) > .01
    central = xtb.run(mol, gfn=0, backend='native', grad='central')
    np.testing.assert_allclose(native.gradient, central.gradient, atol=2.e-8, rtol=0)


def test_changes_and_errors(driver):
    mol = bench.molecule(CASES['water'])
    for kw in (dict(device='meta'), dict(temperature=-1.), dict(temperature=np.nan)):
        with pytest.raises(ValueError):
            driver(mol, **kw)
    with pytest.raises(ValueError, match='polarization'):
        xtb.run(mol, 0, backend='native', spin_polarized=True)
    with pytest.raises(ValueError, match='overlap'):
        driver(bench.molecule((0, 1, 'H 0 0 0;H 0 0 .000001'))).run()
    mf = driver(mol)
    with pytest.raises(RuntimeError, match='run'):
        mf.gradient()
    mf.run()
    mf.temperature *= 2
    with pytest.raises(RuntimeError, match='rerun'):
        mf.gradient()
    mf.run()
    mol.set_geom_(mol.atom_coords()*.99, unit='Bohr')
    with pytest.raises(RuntimeError, match='rerun'):
        mf.gradient()


def test_permutation_translation_and_rotation(driver):
    case = CASES['ammonium']
    a = driver(bench.molecule(case), temperature=2000.).run()
    symbols, xyz, q, spin = bench.geom(case)
    order = np.array([3, 1, 4, 2, 0])
    rotation = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))[0]
    delta = np.array([3., -1., 2.])
    mol = bench.gto.M(atom=[(symbols[i], xyz[i]@rotation+delta) for i in order],
                      unit='Bohr', basis=[[0, [1., 1.]]], charge=q, spin=spin, verbose=0)
    b = driver(mol, temperature=2000.).run()
    assert abs(a.e_tot-b.e_tot) < 1.e-12
    np.testing.assert_allclose(a.gradient()[order]@rotation, b.gradient(), atol=2.e-12, rtol=0)
    np.testing.assert_allclose(a.dipole()@rotation+q*delta, b.dipole(), atol=1.e-12, rtol=0)
    np.testing.assert_allclose(a.charges[order], b.charges, atol=1.e-12, rtol=0)
