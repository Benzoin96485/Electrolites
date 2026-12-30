"""openCOSMO-RS: ORCA's program on fixed segments, thermodynamic identities, SCF segments."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import cosmors

FIXTURES = Path(__file__).parent.parent/'benchmarks/data'
DATA = json.loads((FIXTURES/'cosmors_orca7.json').read_text())
AUDIT = json.loads((FIXTURES/'cosmors_audit.json').read_text())['cases']
BOHR = .529177210903


def stored(name, e_gas=None, rings=0, parameters=None, *, bohr=BOHR):
    s = DATA['segments'][name]
    e = None if e_gas is None else s['e']-e_gas+s['e_correction']
    return cosmors.Segments(bohr*np.reshape(s['coords'], (-1, 3)), bohr**2*np.array(s['area']),
                            s['charge'], s['atom'], s['z'], bohr**3*s['volume'], e, rings,
                            parameters)


def plain(sigma, area, volume=30., z=(8,), **parameters):
    """Segments so far apart that averaging does not change them."""
    n = len(sigma)
    x = np.zeros((n, 3))
    x[:, 0] = 50.*np.arange(n)
    area = np.full(n, area/n)
    return cosmors.Segments(x, area, sigma*area, np.arange(n) % len(z), z, volume, 0.,
                            parameters=parameters)


def test_statistics_against_orca():
    """Executable parameter precision, grid, ring counts and printed volumes."""
    water = stored('solvent water', parameters='orca7')
    for name in ('methanol', 'acetone'):
        case = DATA['cases'][f'{name} in water']
        out = cosmors.gsolv(stored(name, case['e_gas'], parameters='orca7'), water)
        assert out['dgsolv_kcal'] == pytest.approx(case['dgsolv'], abs=2e-5)
        assert out['molar_volume'] == pytest.approx(18.07, abs=.01)
    case = DATA['cases']['benzene in benzene']
    solute = stored('benzene', case['e_gas'], parameters='orca7')
    solvent = stored('solvent benzene', parameters='orca7')
    out = cosmors.gsolv(solute, solvent)
    assert out['dgsolv_kcal'] == pytest.approx(case['dgsolv'], abs=2e-5)
    for count, value in case['dgsolv_with_count'].items():
        ring = cosmors.gsolv(stored('benzene', case['e_gas'], int(count), 'orca7'), solvent)
        assert ring['dgsolv_kcal']-out['dgsolv_kcal'] == pytest.approx(
            value-case['dgsolv'], abs=2e-6)


@pytest.mark.parametrize('name', ['methanol', 'acetone'])
def test_activity_reference(name):
    """opencosmorspy 1.0.0 with the paper's parameters, see cosmors_orca.py."""
    pair = [stored(name), stored('solvent water')]
    expected = AUDIT[name+'-in-water']['activities']['sample']
    assert cosmors.ln_gamma(pair, [.1, .9]) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize('name', ['methanol', 'acetone', 'benzene'])
def test_orca_correlation_controls(name):
    """Change fCorr in isolation. At zero both grid conventions give the same result."""
    solvent = 'benzene' if name == 'benzene' else 'water'
    case = DATA['cases'][f'{name} in {solvent}']
    reference = AUDIT[f'{name}-in-{solvent}']
    for f in [0., 1.2, 2.4]:
        for grid in ['orthogonal', 'surroundings']:
            p = dict(cosmors.ORCA7, f_corr=f, grid=grid)
            a = stored(name, case['e_gas'], parameters=p)
            b = stored('solvent '+solvent, parameters=p)
            out = cosmors.gsolv(a, b)['dgsolv_kcal']
            err = abs(out-reference[f'fCorr={f}']['orca'])
            if f == 0. or grid == 'surroundings':
                assert err < 2e-5
            else:
                assert err > 1e-3


def test_orthogonalization_and_grid_order():
    """Unbinned results are independent of the choice of descriptor grid."""
    pair = [stored('methanol'), stored('solvent water')]
    alt = [stored(name, parameters={'grid': 'surroundings'})
           for name in ('methanol', 'solvent water')]
    m = pair[0]
    assert m.sigma_orthogonal == pytest.approx(m.surroundings-.816*m.sigma, abs=1e-15)
    for molecule in [m, alt[0]]:
        (s, o, _, _), a = molecule.types()
        assert a @ s == pytest.approx(m.area @ m.sigma, abs=1e-14)
        assert a @ o == pytest.approx(m.area @ m.sigma_orthogonal, abs=1e-14)
    for step in (None, .001):
        a, b = [cosmors.ln_gamma(p, [0., 1.], step=step) for p in (pair, alt)]
        if step is None:
            assert a == pytest.approx(b, abs=1e-12)
        else:
            assert abs(a[0]-b[0]) > 1e-5


def test_two_uniform_molecules():
    """Neutral reference liquid: every segment pair has a closed-form energy."""
    s = .007
    a, b = plain(np.full(6, s), 60.), plain(np.zeros(4), 40.)
    p = cosmors.PARAMETERS
    e = .5*p['a_eff']*p['alpha']*s*s*(1.+p['f_corr']*(1.-cosmors.ORTHOGONAL))
    out = cosmors.ln_gamma([a, b], [0., 1.], reference='conductor', combinatorial=False)
    assert out[0] == pytest.approx(60./p['a_eff']*e/(cosmors.R*298.15), rel=1e-12)
    assert abs(out[1]) < 1e-12
    # Pure a: ln g per segment is half of the energy of the pair a-a.
    same = cosmors.ln_gamma([a, b], [1., 0.], reference='conductor', combinatorial=False)[0]
    assert same == pytest.approx(60./p['a_eff']*4.*e/(2.*cosmors.R*298.15), rel=1e-11)


def test_hydrogen_bond_and_temperature():
    p = cosmors.PARAMETERS
    donor, other = plain(np.full(3, -.015), 30., z=(1,)), plain(np.full(3, -.015), 30., z=(6,))
    acceptor = plain(np.full(3, .014), 30.)
    for t in (298.15, 350., 1000.):
        hb = [cosmors.ln_gamma([m, acceptor], [0., 1.], t, reference='conductor',
                               combinatorial=False, step=None)[0] for m in (donor, other)]
        strength = p['c_hb']*max(0., 1.-p['c_hb_t']+p['c_hb_t']*298.15/t)
        e = -p['a_eff']*strength*(.015-p['sigma_hb'])*(.014-p['sigma_hb'])
        assert hb[0]-hb[1] == pytest.approx(30./p['a_eff']*e/(cosmors.R*t), abs=1e-10)


def test_mixture_identities():
    molecules = [stored('methanol'), stored('solvent water')]
    # Pure liquids, Gibbs-Duhem, and symmetry of the order.
    for row in np.eye(2):
        assert abs(cosmors.ln_gamma(molecules, row)[row == 1.]).max() < 1e-11
    x, h = .35, 1e-3
    g = [cosmors.ln_gamma(molecules, [x+k*h, 1.-x-k*h]) for k in (-2, -1, 1, 2)]
    slope = (8.*(g[2]-g[1])-g[3]+g[0])/(12.*h)
    assert abs(x*slope[0]+(1.-x)*slope[1]) < 1e-8 < abs(slope).max()
    a = cosmors.ln_gamma(molecules, [x, 1.-x])
    b = cosmors.ln_gamma(molecules[::-1], [1.-x, x])
    assert abs(a-b[::-1]).max() < 1e-11
    # A copy of the same molecule makes an ideal mixture.
    copy = cosmors.ln_gamma([molecules[0]]*2, [.3, .7])
    assert abs(copy).max() < 1e-11
    # The grid of the segment types.
    exact = cosmors.ln_gamma(molecules, [0., 1.], step=None)[0]
    error = [abs(cosmors.ln_gamma(molecules, [0., 1.], step=s)[0]-exact) for s in (.001, .0001)]
    assert error[0] < 2e-2 and error[1] < 1e-3


def test_profile():
    m = stored('acetone')
    grid, area = m.profile()
    assert area.sum() == pytest.approx(m.area.sum(), rel=1e-12)
    moments = m.moments()
    assert (grid*area).sum() == pytest.approx(moments[1], abs=1e-12)
    # Printed by ORCA from its histogram.
    ref = [103.88939189931536, -.00001868500878, .00460711628120, .00003362912951]
    assert [(area*grid**i).sum() for i in range(4)] == pytest.approx(ref, abs=1e-5)
    hb = [(area*np.maximum(grid-t, 0.)).sum() for t in (.0085, .01, .012, .014)]
    assert hb == pytest.approx([.07707902, .05252627, .02451713, .00774268], abs=1e-7)
    assert m.hb_moments()[0] == pytest.approx(hb, abs=2e-3)
    assert m.hb_moments(step=.001)[0] == pytest.approx(hb, abs=1e-12)
    assert m.moments(3, step=.001) == pytest.approx(ref, abs=1e-5)
    assert m.moments(0)[0] == pytest.approx(m.atom_areas().sum())


def test_rings():
    pytest.importorskip('rdkit')
    from rdkit import Chem
    from rdkit.Chem import AllChem
    for smiles, count in (('CC', 0), ('c1ccccc1', 6), ('C1CCOC1', 5), ('c1ccc2ccccc2c1', 10),
                          ('C1CC1CCC1CC1', 6)):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=1)
        x = mol.GetConformer().GetPositions()/BOHR
        assert cosmors.ring_atoms([a.GetAtomicNum() for a in mol.GetAtoms()], x) == count


@pytest.mark.parametrize('cavity', ['ISWIG', 'DROP'])
def test_segments(cavity):
    mol = gto.M(atom='O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46', basis='6-31g', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-11
    out = cosmors.segments(mf, cavity=cavity, lebedev_order=17)
    assert abs(out.charge.sum()) < 1e-12
    gas, solution = out.scf['gas'], out.scf['conductor']
    assert -.1 < out.scf['outlying_charge'] < 0.
    # The corrected charges minimize the energy of the conductor at the given total charge.
    from pyscf.solvent.pcm import modified_Bondi
    from scipy.special import erf
    s = solution.with_solvent._host
    assert set(np.round(BOHR*np.array(s['R_J']), 9)) == {1.3, 1.72}
    assert not np.allclose(s['R_J'][0], 1.2*modified_Bondi[8])
    d = np.linalg.norm(s['grid_coords'][:, None]-s['grid_coords'], axis=2)
    np.fill_diagonal(d, 1.)
    x = s['charge_exp']
    a = erf(x[:, None]*x/np.sqrt(x[:, None]**2+x**2)*d)/d
    np.fill_diagonal(a, x*np.sqrt(2./np.pi)/s['switch_fun'])
    v = mol.intor('int1e_grids', grids=s['grid_coords'])
    v = -np.einsum('gij,ij->g', v, solution.make_rdm1())
    v += (mol.atom_charges()/np.linalg.norm(s['grid_coords'][:, None]-mol.atom_coords(),
                                            axis=2)).sum(axis=1)
    field = a @ out.charge+v
    assert abs(field-field.mean()).max() < 1e-7
    # Energy: E0[D] + q.v/2 with the corrected charges.
    e0 = gas.energy_tot(solution.make_rdm1())
    assert out.e_diel == pytest.approx(e0+.5*out.charge @ v-gas.e_tot, abs=1e-8)


def test_input():
    water = stored('solvent water')
    with pytest.raises(ValueError, match='neutral'):
        cosmors.segments(scf.RHF(gto.M(atom='O 0 0 0; H 0 0 1', charge=-1, verbose=0)))
    with pytest.raises(ValueError, match='radius'):
        cosmors.segments(scf.RHF(gto.M(atom='He 0 0 0', verbose=0)))
    with pytest.raises(ValueError, match='tau'):
        cosmors.gsolv(plain(np.zeros(3), 40., z=(53,)), water)
    with pytest.raises(ValueError, match='mole fractions'):
        cosmors.ln_gamma([water], [.5])
    with pytest.raises(ValueError, match='same parameters'):
        cosmors.ln_gamma([water, plain(np.zeros(3), 40., alpha=1.)], [.5, .5])
    with pytest.raises(ValueError, match='conductor'):
        cosmors.gsolv(water, water)


def test_small_and_large_segments():
    high = plain(np.array([.5]), 1.)
    p = cosmors.PARAMETERS
    exact = p['alpha']*.5**2*(1.+p['f_corr']*(1.-.816))/(cosmors.R*cosmors.T0)
    # A direct exponential underflows on this deliberately extreme one-term sum.
    got = cosmors.ln_gamma([high], [1.], reference='conductor')
    assert got[0] == pytest.approx(exact, abs=1e-10)
    clipped = plain(np.array([-.2, .2]), 2.)
    grid, weight = clipped.profile()
    assert grid[weight > 0.] == pytest.approx([-.03, .03])
    assert weight[weight > 0.] == pytest.approx([1., 1.])


def test_published_elements_and_hb():
    water = stored('solvent water')
    iodine = plain(np.array([.012]), 5., z=(53,))
    bromine = plain(np.array([.012]), 5., z=(35,))
    silicon = plain(np.array([.012]), 5., z=(14,))
    donor = plain(np.array([-.012]), 5., z=(1,), eta=0., omega_ring=0., tau={'H': .1})
    assert cosmors.gsolv(bromine, water)['surface'] == pytest.approx(-5.*.171)
    assert cosmors.gsolv(donor, iodine)['surface'] == pytest.approx(-.5)
    assert np.isfinite(cosmors.ln_gamma([water, iodine], [.4, .6])).all()
    assert cosmors.ln_gamma([donor, iodine], [0., 1.])[0] < cosmors.ln_gamma(
        [donor, silicon], [0., 1.])[0]
    iodine.parameters['tau']['I'] = .891
    assert cosmors.gsolv(iodine, water)['surface'] == pytest.approx(-5.*.891)
    assert 'I' not in cosmors.PARAMETERS['tau']


def test_qspr_water_and_override():
    a, b = stored('acetone', DATA['cases']['acetone in water']['e_gas']), stored('solvent water')
    m0, _, m2, _, m4 = b.moments(4)
    v = .6977*m0-.3161e4*m2+.03244e8*m4+.9431*3-.07067
    assert b.molar_volume() == pytest.approx(v, abs=1e-10)
    assert stored('solvent water', parameters='orca7').molar_volume() == cosmors.WATER
    dg = cosmors.gsolv(a, b, molar_volume=cosmors.WATER)['dgsolv']-cosmors.gsolv(a, b)['dgsolv']
    assert dg == pytest.approx(cosmors.R*cosmors.T0*np.log(cosmors.WATER/v), abs=1e-11)


def test_element_grids_and_translation():
    xyz = DATA['cases']['methanol in water']['solvent']
    mol = gto.M(atom=xyz, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    a = cosmors.segments(mf)
    surface = a.scf['conductor'].with_solvent._host
    moved = mol.set_geom_(mol.atom_coords()+np.array([8., 6., -4.])/BOHR,
                          unit='Bohr', inplace=False)
    b = cosmors.segments(scf.RHF(moved).run(conv_tol=1e-11))
    assert surface['ng'] == (194, 110, 110)
    assert a.area.min() >= .0357*BOHR**2
    assert a.volume == pytest.approx(b.volume, abs=1e-11)
    assert a.area == pytest.approx(b.area, abs=1e-11)
    assert a.charge == pytest.approx(b.charge, abs=1e-9)
    assert a.e_diel == pytest.approx(b.e_diel, abs=1e-10)
    assert a.scf['gas'] is mf and not hasattr(mf, 'with_solvent')
    with pytest.raises(NotImplementedError, match='gas-phase SCF'):
        a.scf['conductor'].with_solvent.settings()
    uncentered = cosmors.segments(b.scf['gas'], volume_origin='zero')
    assert abs(uncentered.volume-b.volume) > 1e-3
    c = cosmors.segments(mf, area_cutoff=0.)
    assert c.area.min() < a.area.min() and len(c.area) > len(a.area)


def test_orca_reader(tmp_path):
    # An asymmetric quadrature on a single atom centred at x=2 bohr.
    file = tmp_path/'test.orcacosmo'
    text = """#ENERGY
FINAL SINGLE POINT ENERGY -15.006
#COSMO
1 # Number of atoms
2 # Number of surface points
1.333333333 # Volume
2 # Area
-0.006 # CPCM dielectric energy
# CARTESIAN COORDINATES (A.U.) + RADII (A.U.) + ATOMIC NUMBER
# sep
2 0 0 2 6
X Y Z area potential charge w_leb Switch_F G_width atom
4 0 0 1.5 .1 -.02 .01 1 2 0
0 0 0 0.5 .2 .01 .01 1 2 0
#COSMO_corrected
Corrected dielectric energy = -0.005
Total C-PCM charge = 0
C-PCM corrected charges:
-.018
.018
"""
    file.write_text(text)
    a = cosmors.read_orcacosmo(file, gas_energy=-15.)
    assert a.charge == pytest.approx([-.018, .018])
    assert a.area == pytest.approx(BOHR**2*np.array([1.5, .5]))
    assert a.volume == pytest.approx(4./3.*BOHR**3)
    assert a.e_diel == pytest.approx(-.005)
    assert a.e_conductor == pytest.approx(-15.005)
    file.write_text(text.replace('1.333333333 # Volume', '2 # Volume'))
    b = cosmors.read_orcacosmo(file, volume_origin='file', parameters='orca7')
    assert b.volume == pytest.approx(2.*BOHR**3) and b.e_diel is None
    assert b.e_conductor == a.e_conductor
    for bad in (text.replace('#COSMO_corrected', ''), text.replace('.018\n', '.028\n', 1),
                text.replace('1 2 0\n', '1 2 1\n'), text.replace('4 0 0 ', '3 0 0 '),
                text.replace('2 # Area', '4 # Area'), text.replace('1.5 .1', 'NaN .1')):
        file.write_text(bad)
        with pytest.raises(ValueError):
            cosmors.read_orcacosmo(file)


def test_more_input_checks():
    water = stored('solvent water')
    for step, limit in ((0., .03), (.01, .025), (.1, .03)):
        with pytest.raises(ValueError):
            water.profile(step, limit)
    for setting in ({'parameters': 'wrong'}, {'radii': {'Xx': 1.}},
                    {'area_cutoff': -.1}, {'volume_origin': 'file'}, {'cavity': 'wrong'},
                    {'lebedev_order': 12}, {'cavity': 'DROP', 'area_cutoff': .005}):
        with pytest.raises(ValueError):
            cosmors.segments(scf.RHF(gto.M(atom='O 0 0 0', verbose=0)), **setting)
    for key, value in (('step', np.nan), ('temperature', -1.), ('backend', 'cpu2')):
        with pytest.raises(ValueError):
            cosmors.ln_gamma([water], [1.], **{key: value})
    with pytest.raises(ValueError, match='finite'):
        plain(np.array([np.inf]), 1.)
    with pytest.raises(ValueError, match='integer'):
        cosmors.Segments([[0., 0., 0.]], [1.], [0.], [0], [1], 1., rings=1.1)
