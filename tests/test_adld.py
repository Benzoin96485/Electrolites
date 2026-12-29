"""D3 and D4 atomic shares and EDA-NOCV differences."""
import ctypes
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites import adld, eda_nocv

pytest.importorskip('pyscf.dispersion')
from pyscf.dispersion import dftd3, dftd4  # noqa: E402

WATER = 'O 0 0 0; H 0 0 .96; H .93 0 -.24; O 0 0 2.9; H .8 .4 3.3; H -.8 .4 3.3'
W2 = [[0, 1, 2], [3, 4, 5]]
METHANE = ('C 0 0 0; H .629 .629 .629; H -.629 -.629 .629; H -.629 .629 -.629; '
           'H .629 -.629 -.629')
DATA = json.loads((Path(__file__).parents[1]/'benchmarks/data/adld_orca7.json').read_text())
VERSIONS = [('d3bj', False), ('d3bj', True), ('d3zero', True), ('d4', False), ('d4', True)]


def molecule(atom, unit='Angstrom', **kw):
    return gto.M(atom=atom, unit=unit, verbose=0, **{'basis': '6-31g', **kw})


def model(mol, version, atm, xc='pbe'):
    cls = dftd4.DFTD4Dispersion if version == 'd4' else dftd3.DFTD3Dispersion
    return cls(mol, xc, version=version, atm=atm)


def custom_d3(mol, *param):
    """Rational damping with s6, s8, s9, a1, a2, alpha."""
    d = model(mol, 'd3bj', False)
    new = dftd3.libdftd3
    new.dftd3_new_rational_damping.restype = type(d._param)
    err = new.dftd3_new_error()
    try:
        handle = new.dftd3_new_rational_damping(err, *map(ctypes.c_double, param))
        dftd3.error_check(err)
    finally:
        new.dftd3_delete_error(ctypes.byref(err))
    new.dftd3_delete_param(ctypes.byref(d._param))
    d._param = handle
    return adld.library_model(mol, d).shares


# ------------------------------------------------------------------- D3 and D4
@pytest.mark.parametrize('version, atm', VERSIONS)
def test_sums_symmetry_and_motion(version, atm):
    mol = molecule(WATER)
    d = adld.library_model(mol, model(mol, version, atm))
    energy = float(model(mol, version, atm).get_dispersion()['energy'])
    assert abs(d.atoms.sum() - energy) < 1e-14
    assert abs(np.triu(d.pairs).sum() - energy) < 1e-14
    assert abs(d.fragments(W2).sum() - energy) < 1e-14
    assert abs(d.shares - d.shares.T).max() < 1e-16 and not d.shares.diagonal().any()
    assert (abs(d.three_body).max() > 1e-9) == atm
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    order = [4, 0, 2, 5, 1, 3]
    x = mol.atom_coords()@q + [3., -5., 7.]
    moved = molecule([(mol.atom_symbol(i), x[i]) for i in order], 'Bohr')
    e = adld.library_model(moved, model(moved, version, atm))
    assert abs(e.shares - d.shares[np.ix_(order, order)]).max() < 1e-13
    ch4 = molecule(METHANE)
    h = adld.library_model(ch4, model(ch4, version, atm)).atoms[1:]
    assert np.ptp(h) < 1e-15


def test_d3_pairs_and_triples_from_coefficients():
    """C6 and C8 from undamped energies, then explicit pair and triple sums."""
    mol = molecule(WATER)
    x = mol.atom_coords()
    n = mol.natm
    r = np.linalg.norm(x[:, None] - x, axis=2) + np.eye(n)
    off = 1 - np.eye(n)
    c6 = -2*custom_d3(mol, 1., 0., 0., 0., 0., 14.)*r**6
    c8 = -2*custom_d3(mol, 0., 1., 0., 0., 0., 14.)*r**8
    s8, a1, a2 = .7875, .4289, 4.4407                      # PBE, D3(BJ)
    f = a1*np.sqrt(c8/(c6 + np.eye(n))) + a2
    ref = -.5*off*(c6/(r**6 + f**6) + s8*c8/(r**8 + f**8))
    d = adld.library_model(mol, model(mol, 'd3bj', False))
    assert abs(d.shares - ref).max() < 1e-12
    # the three-body exponent is (alpha + 2)/3: alpha = -2 gives the constant 1/7
    e3 = custom_d3(mol, 0., 0., 1., 0., 0., -2.)
    atoms = np.zeros(n)
    edges = np.zeros((n, n))
    for a, b, c in itertools.combinations(range(n), 3):
        u, v, w = r[a, b]**2, r[b, c]**2, r[c, a]**2
        angle = 3*(u+v-w)*(v+w-u)*(w+u-v)/(8*u*v*w) + 1
        e = np.sqrt(c6[a, b]*c6[b, c]*c6[c, a])*angle/(u*v*w)**1.5/7
        atoms[[a, b, c]] += e/3
        for i, j in itertools.permutations((a, b, c), 2):
            edges[i, j] += e/6
    assert abs(e3.sum(axis=1) - atoms).max() < 1e-12*max(1, abs(atoms).max())
    assert abs(e3 - edges).max() < 1e-12*max(1, abs(atoms).max())


def test_d4_triple_is_shared_equally():
    mol = molecule(WATER[:WATER.index('; O')])
    d = adld.library_model(mol, model(mol, 'd4', True))
    e3 = d.energy - adld.library_model(mol, model(mol, 'd4', False)).energy
    assert abs(d.three_body.sum(axis=1) - e3/3).max() < 1e-16 and abs(e3) > 1e-12


def test_distant_fragments():
    a, b = [(s, np.array(r)) for s, r in gto.format_atom(METHANE)], []
    b = [(s, r + [0, 0, 45.]) for s, r in a]
    dimer, mono = molecule(a + b, 'Bohr'), molecule(a, 'Bohr')
    whole, part = (adld.library_model(m, model(m, 'd3bj', True)) for m in (dimer, mono))
    parts = [list(range(5)), list(range(5, 10))]
    x = adld.difference(whole, [part, part], parts)
    e = x.fragments(parts)
    assert abs(e[0, 0]) + abs(e[1, 1]) < 1e-13
    c6 = 2*sum(-custom_d3(dimer, 1., 0., 0., 0., 0., 14.)[i, j]*np.linalg.norm(
        dimer.atom_coord(i) - dimer.atom_coord(j))**6 for i in parts[0] for j in parts[1])
    assert abs(e[0, 1]*45**6/-c6 - 1) < .03
    assert abs(x.energy - e[0, 1]) < 1e-13


@pytest.mark.parametrize('system', ['water', 'methane'])
def test_orca_d3_d4(system):
    ref = DATA['dft_d'][system]
    mol = molecule(ref['geometry'])
    for name, atoms in ref['atoms'].items():
        version, _, atm = name.partition('+')
        d = adld.library_model(mol, model(mol, version, bool(atm)))
        assert abs(d.atoms - atoms).max() < 1e-9                 # printed to 1e-9


def test_published_benzene_lithium():
    """Li in C6H6-Li and C6H6-Li+, B3LYP-D3(BJ) and D4, kcal/mol, printed with two decimals
    (Regni et al. 2025, Supporting Information, tables S1, S2 and S12)."""
    ring = """C 1.31455 -.4565 .00055; C 1.05272 .91022 .00303; C -.2619 1.3667 .00264
        C -1.31455 .45648 -.00046; C -1.05271 -.91024 -.0032; C .2619 -1.36671 -.00264
        H 2.33657 -.81161 -.00589; H 1.87126 1.61775 -.00183; H -1.87122 -1.61775 -.0124
        H .46562 -2.42928 -.01146; H -.46562 2.4293 -.00253; H -2.33652 .81168 -.00783"""
    ref = {1.9: (-1.83, -.53, -.49), 2.1: (-1.78, -.54, -.49), 2.3: (-1.81, -.87, -.80),
           2.5: (-1.81, -1.10, -1.01), 2.689: (-2.73, -3.70, -3.41),
           2.9: (-3.82, -3.48, -3.21), 3.1: (-3.60, -3.13, -2.89), 3.3: (-3.15, -2.75, -2.54),
           3.5: (-2.67, -2.36, -2.18), 3.7: (-2.21, -1.98, -1.82)}
    for r, values in ref.items():
        for version, charge in itertools.product(('d3bj', 'd4'), (0, 1)):
            x = values[0] if version == 'd3bj' else values[1+charge]
            mol = gto.M(atom=f'{ring}; Li 0 0 {r}', charge=charge, spin=1 - charge, verbose=0)
            cls = dftd4.DFTD4Dispersion if version == 'd4' else dftd3.DFTD3Dispersion
            d = adld.library_model(mol, cls(mol, 'b3lyp', version=version, atm=version == 'd4'))
            assert abs(d.atoms[12]*627.5095 - x) < .005


def test_mean_field_settings():
    mol = molecule(WATER)
    mf = dft.RKS(mol, xc='pbe')
    for disp in ('d3bj', 'd3zero', 'd4'):
        mf.disp = disp
        assert abs(adld.dispersion(mf).energy - float(mf.get_dispersion())) < 1e-13
        assert adld.decompose(mf).model.startswith(disp)
    assert abs(adld.dispersion(mf, atm=True).three_body).max() > 1e-10
    mf.disp = None
    with pytest.raises(ValueError, match='D3 or D4'):
        adld.dispersion(mf)
    with pytest.raises(ValueError, match='no dispersion model'):
        adld.decompose(mf)
    with pytest.raises(NotImplementedError, match='D3 and D4'):
        adld.decompose(mf, 'nl')


def test_eda_nocv():
    mol = molecule(WATER)
    mf = scf.RHF(mol)
    mf.disp = 'd3bj'
    mf.run(conv_tol=1e-11)
    res = eda_nocv.eda(mf, W2)
    x = res['adld']
    assert abs(x.energy - res['dispersion']) < 1e-14
    own = [adld.dispersion(f['mf_own']).atoms for f in res['fragments']]
    assert abs(x.atoms - (adld.dispersion(mf).atoms - np.concatenate(own))).max() < 1e-14
    assert 'Dispersion interaction by atom' in eda_nocv.table(res)
    assert 'adld' not in eda_nocv.eda(mf, W2, adld=False)


def test_input_errors():
    mol = molecule(WATER)
    d3, d4 = (adld.library_model(mol, model(mol, v, True), v) for v in ('d3bj', 'd4'))
    with pytest.raises(ValueError, match='different models'):
        adld.difference(d3, [d4])
    with pytest.raises(ValueError, match='does not match'):
        adld.difference(d3, [d3], [[0, 1]])
    with pytest.raises(ValueError, match='elements'):
        adld.difference(d3, [d3], [[1, 0, 2, 3, 4, 5]])
    with pytest.raises(ValueError):
        d3.fragments([[0, 1], [2, 3]])
    with pytest.raises(ValueError, match='atom counts'):
        adld.library_model(molecule(METHANE), model(mol, 'd4', True))
    invalid = model(mol, 'd3bj', True)
    invalid.get_dispersion = lambda: {'energy': np.nan}
    with pytest.raises(RuntimeError, match='nonfinite'):
        adld.library_model(mol, invalid)


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu(), reason='no CUDA device')


@gpu
def test_gpu_d4():
    from gpu4pyscf import dft as gdft
    mol = molecule(WATER)
    mf = gdft.RKS(mol, xc='pbe')
    mf.disp = 'd4'
    d = adld.dispersion(mf)
    assert d.model == 'd4+ATM'
    assert abs(d.shares - adld.library_model(mol, model(mol, 'd4', True)).shares).max() < 1e-15
