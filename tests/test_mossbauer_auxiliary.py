"""Fe contact fitting, independent Coulomb fits and occupied-space controls."""
import json

import numpy as np
import pytest
from pyscf import df, dft, gto

from benchmarks import mossbauer_auxiliary as a
from electrolites import mossbauer as mb


def test_contact_auxbasis():
    mol = gto.M(atom='Fe1 0 0 0; Fe2 0 0 3; O 0 0 1.5', basis=mb.romelt_basis(), verbose=0)
    std = 'def2-universal-jfit'
    aux = mb.contact_auxbasis(mol)
    assert set(aux) == {'Fe1', 'Fe2', 'default'}
    assert aux['Fe1'] == aux['Fe2'] == a.iron_shells('Fe-s')
    full = df.addons.make_auxmol(mol, std)
    new = df.addons.make_auxmol(mol, aux)
    assert new.nao == full.nao+22
    assert new._basis['O'] == full._basis['O']
    for atom in ('Fe1', 'Fe2'):
        original = full._basis[atom]
        edited = new._basis[atom]
        assert [x for x in original if x[0]] == [x for x in edited if x[0]]
        assert sum(x[0] == 0 for x in edited) == 19
        assert all(len(x) == 2 for x in edited if x[0] == 0)
        assert sorted(p[0] for angular, *rows in original if not angular for p in rows) == sorted(
            x[1][0] for x in edited if x[0] == 0)
    aux['Fe1'][0][1][0] *= 2
    assert aux['Fe1'] != aux['Fe2'] == mb.contact_auxbasis(mol)['Fe1']
    with pytest.raises(ValueError, match='no iron'):
        mb.contact_auxbasis(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0))


def test_contact_protocol():
    def model(label, ligand):
        mol = gto.M(atom=f'{label} 0 0 0; {ligand} 0 0 1.8', basis=mb.romelt_basis(),
                    spin=1, verbose=0)
        return dft.KS(mol, xc='TPSS')

    protocols = []
    for label, ligand in [('Fe', 'F'), ('Fe1', 'Cl')]:
        mf = model(label, ligand)
        aux = mb.contact_auxbasis(mf.mol)
        fitted = mb.romelt_water(mf.density_fit(auxbasis=aux))
        p = mb.protocol(fitted, 'TPSS')
        assert p.density_fitting == 'DF(DEF2-UNIVERSAL-JFIT, FE S UNCONTRACTED)'
        protocols.append(p)
        assert getattr(mf, 'with_df', None) is None
        assert mb.protocol(mb.romelt_water(mf), 'TPSS') == mb.romelt('TPSS').protocol
        with pytest.raises(ValueError, match='density_fitting'):
            mb.analyze(fitted, geometry='TPSS', calibration=mb.romelt('TPSS'))
        aux[label][0][1][0] *= 2.
        assert mb.protocol(mf.density_fit(auxbasis=aux), 'TPSS').density_fitting != p.density_fitting
    assert protocols[0] == protocols[1]


def test_fitted_contacts_on_both_backends():
    """Compare reoptimized contacts to each backend's own direct reference."""
    orca, cpu, gpu = (json.loads(path.read_text()) for path in (a.DATA, a.CPU, a.GPU))
    assert cpu.keys() == gpu.keys() == orca.keys()
    for key, ref in orca.items():
        c, g = cpu[key], gpu[key]
        assert c.keys() == g.keys() == {'direct', 'Fe-s', 'def2/J'}
        for mode in c:
            target = ref['direct'] if mode == 'direct' else ref[mode]['rho0']
            assert abs(c[mode]['rho0']-g[mode]['rho0']) < 1.e-5
            for trial in (c, g):
                result = trial[mode]
                assert np.isfinite(result['energy_Eh']) and 0 < result['cycles'] <= 180
                assert result['naux'] == (0 if mode == 'direct' else ref[mode]['naux'])
                assert min(result['sigma_min']) > .9999999
                assert abs(result['rho0']-target) < .0023
        for trial in (c, g):
            baseline = trial['direct']['rho0']
            assert abs(trial['Fe-s']['rho0']-baseline) < .0022
            assert abs(trial['def2/J']['rho0']-baseline) > .01


@pytest.mark.parametrize('archive', [a.CPU, a.GPU])
@pytest.mark.parametrize('method', a.METHODS)
def test_calibrate_each_fit_separately(archive, method):
    data = json.loads(archive.read_text())
    results = {}
    for mode in ('direct', 'def2/J', 'Fe-s'):
        r = a.local_validation(data, method, mode)
        assert r.names == a.base.SITES
        x = r.density-11810.
        preds = []
        for i in range(8):
            keep = np.arange(8) != i
            design = np.column_stack((x[keep], np.ones(7)))
            slope, intercept = np.linalg.lstsq(design, r.shift[keep], rcond=None)[0]
            preds.append(slope*x[i]+intercept)
        np.testing.assert_allclose(preds, r.loo_prediction, atol=1.e-10, rtol=0.)
        assert abs(np.sqrt(np.mean((preds-r.shift)**2))-r.loo_rmse) < 1.e-10
        results[mode] = r.loo_prediction
    assert max(abs(results['Fe-s']-results['direct'])) < .00071
    assert max(abs(results['def2/J']-results['direct'])) > .097


def test_ri_j_controls():
    data = json.loads(a.DATA.read_text())
    assert set(data) == {f'{k}.{m}' for k in a.base.SITES for m in a.METHODS}
    for method in a.METHODS:
        delta = a.deviations(data, method)
        assert all(np.isfinite(v).all() for v in delta.values())
        assert max(abs(delta['def2/J']-delta['direct'])) > .4
        assert max(abs(delta['ligands']-delta['direct'])) > .4
        assert max(abs(delta['Fe-f']-delta['direct'])) > .4
    for case in data.values():
        standard = case['def2/J']
        assert abs(standard['rho0']-case['Fe-control']['rho0']) < 1.e-8
        for key, increase in [('Fe', 18), ('Fe-s', 11), ('Fe-f', 7), ('Fe-control', 0)]:
            assert case[key]['naux'] == standard['naux']+increase
        assert case['ligands']['naux'] == case['SARC/J']['naux']-18
        for key in a.AUX:
            row = case[key]
            assert abs(row['rho0']-row['shared']) < 5.1e-10
            assert min(row['sigma_min']) > .9999998
            change = row['rho0']-case['direct']
            assert abs(row['contact_ov']+row['contact_diag']-change) < 1.e-9
            assert abs(row['contact_diag']) < 1.7e-6
            if key in ('SARC/J', 'Fe', 'Fe-s', 'AutoAux'):
                assert abs(change) < (.00024 if key == 'AutoAux' else .0022)
