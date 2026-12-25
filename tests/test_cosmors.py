"""openCOSMO-RS: ORCA's program on fixed segments, thermodynamic identities, SCF segments."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import cosmors

DATA = json.loads((Path(__file__).parent.parent/'benchmarks/data/cosmors_orca7.json').read_text())
BOHR = .529177210903


def stored(name, e_gas=None, rings=0):
    s = DATA['segments'][name]
    e = None if e_gas is None else s['e']-e_gas+s['e_correction']
    return cosmors.Segments(BOHR*np.reshape(s['coords'], (-1, 3)), BOHR**2*np.array(s['area']),
                            s['charge'], s['atom'], s['z'], BOHR**3*s['volume'], e, rings)


def plain(sigma, area, volume=30., z=(8,), **parameters):
    """Segments so far apart that averaging does not change them."""
    n = len(sigma)
    x = np.zeros((n, 3))
    x[:, 0] = 50.*np.arange(n)
    area = np.full(n, area/n)
    return cosmors.Segments(x, area, sigma*area, np.arange(n) % len(z), z, volume, 0.,
                            parameters=parameters)


def test_statistics_against_orca():
    """ORCA uses tau with more digits; 0.0005 kJ/mol/A^2 of rounding is at most 0.012 kcal/mol."""
    water = stored('solvent water')
    for name in ('methanol', 'acetone'):
        case = DATA['cases'][f'{name} in water']
        out = cosmors.gsolv(stored(name, case['e_gas']), water)
        assert out['dgsolv_kcal'] == pytest.approx(case['dgsolv'], abs=8e-3)
        assert out['molar_volume'] == pytest.approx(18.07, abs=.01)
    case = DATA['cases']['benzene in benzene']
    solute = stored('benzene', case['e_gas'])
    solvent = stored('solvent benzene')
    out = cosmors.gsolv(solute, solvent)
    # The difference is that of the rounded parameters alone.
    exact = {'H': .02934*4.184, 'C': .02288*4.184}
    shift = -(solute.atom_areas() @ [(exact['H' if z == 1 else 'C']
                                      - cosmors.PARAMETERS['tau']['H' if z == 1 else 'C'])
                                     for z in solute.z])
    assert out['dgsolv']+shift == pytest.approx(4.184*case['dgsolv'], abs=3e-3)
    for count, value in case['dgsolv_with_count'].items():
        ring = cosmors.gsolv(stored('benzene', case['e_gas'], int(count)), solvent)
        assert ring['dgsolv_kcal']-out['dgsolv_kcal'] == pytest.approx(
            value-case['dgsolv'], abs=1e-3)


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
    assert m.moments(0)[0] == pytest.approx(m.atom_areas().sum())


def test_rings():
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
        cosmors.gsolv(plain(np.zeros(3), 40., z=(35,)), water)
    with pytest.raises(ValueError, match='mole fractions'):
        cosmors.ln_gamma([water], [.5])
    with pytest.raises(ValueError, match='same parameters'):
        cosmors.ln_gamma([water, plain(np.zeros(3), 40., eta=0.)], [.5, .5])
    with pytest.raises(ValueError, match='conductor'):
        cosmors.gsolv(water, water)
