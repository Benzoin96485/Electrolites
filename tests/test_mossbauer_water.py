"""Checks of Table 1, nonrelativistic SI refits and the water protocol."""
from contextlib import nullcontext

import numpy as np
import pytest
from pyscf import dft, gto

from electrolites import mossbauer as mb
from electrolites.efg_hfc import AU_BARN_TO_MHZ


METHODS = ('BP86', 'B3LYP5', 'TPSS', 'TPSSh', 'B2PLYP')


@pytest.mark.parametrize('method,cp,tz,zora', [
    ('BP86', (-.425, 7.916), (-.340, 1.034), (-.362, 4.957, 13800)),
    ('B3LYP5', (-.366, 2.852), (-.298, 1.118), (-.307, 4.045, 13770)),
    ('TPSS', (-.421, 5.154), (-.336, 1.327), (-.365, 1.385, 13800)),
    ('TPSSh', (-.376, 4.130), (-.321, 1.466), (-.322, 1.830, 13780)),
    ('B2PLYP', (-.336, 2.642), (-.261, 1.483), (-.311, 2.256, 13790)),
])
def test_printed_table(method, cp, tz, zora):
    for basis, correct in [('CP(PPP)', (*cp, 11810)), ('TZVP', (*tz, 11580)),
                           ('ZORA-TZVP', zora)]:
        f = mb.romelt(method, fe_basis=basis, source='table1')
        assert (f.alpha, f.beta, f.center) == correct
        assert f.protocol.hamiltonian == ('ZORA' if basis == 'ZORA-TZVP' else 'NR')
        assert f.protocol.ligand_basis == ('ZORA-TZVP' if basis == 'ZORA-TZVP' else 'TZVP')
        assert 'Table 1' in f.source and f.regression is None
        assert f.predict(f.center) == f.beta
        with pytest.raises(ValueError, match='covariance'):
            f.mean_se(f.center)
    refit = mb.romelt(method)
    assert refit.protocol == mb.romelt(method, source='table1').protocol
    assert abs(refit.alpha-cp[0]) < .0005
    assert abs(refit.beta-cp[1]) < .0017


@pytest.mark.parametrize('geometry,counts', [('TPSS', (20, 23, 23, 20, 19)),
                                             ('BP86', (19, 19, 19, 19, 13))])
def test_tzvp_data(geometry, counts):
    for method, n in zip(METHODS, counts):
        flagged = (geometry, method) == ('TPSS', 'BP86')
        warn = flagged or (geometry, method) == ('TPSS', 'TPSS')
        msg = 'S39 fe3cn6' if flagged else 'retaining S36'
        with pytest.warns(UserWarning, match=msg) if warn else nullcontext():
            cal = mb.romelt(method, geometry=geometry, fe_basis='tzvp')
        r = cal.regression
        assert cal.center == 11580 and len(r.names) == n
        assert 'fe3cl6' not in r.names
        assert ('fe3cn6' not in r.names) == flagged
        assert max(abs(r.density-cal.center)) < 10
        if geometry == 'TPSS':
            pub = mb.romelt(method, fe_basis='TZVP', source='table1')
            assert abs(cal.alpha-pub.alpha) < (.004 if flagged else .0005)
            assert abs(cal.beta-pub.beta) < .0012
        for i in range(n):
            keep = np.arange(n) != i
            a, b = np.polyfit(r.density[keep]-11580, r.shift[keep], 1)
            np.testing.assert_allclose([r.loo_alpha[i], r.loo_beta[i]], [a, b],
                                       atol=2.e-11, rtol=0)
    if geometry == 'TPSS':
        t = mb.romelt('B3LYP5', fe_basis='TZVP').regression
        assert t.density[t.names.index('fe2sr3')] == 11582.28
        assert t.shift[t.names.index('fe2sr3')] == .56
        assert t.density[t.names.index('fe6o4')] == 11587.14
        assert 'fe6o4' not in mb.romelt('B2PLYP', fe_basis='TZVP').regression.names


@pytest.mark.parametrize('kw', [
    dict(source='table1', geometry='BP86'), dict(source='table1', ligand_basis='def2-TZVPP'),
    dict(fe_basis='TZVP', ligand_basis='def2-TZVPP'), dict(fe_basis='ZORA-TZVP'),
    dict(fe_basis='ZORA-TZVP', ligand_basis='TZVP', source='table1'),
    dict(fe_basis='def2-TZVP'), dict(source='table2'),
])
def test_invalid_sources(kw):
    with pytest.raises(ValueError):
        mb.romelt(**kw)


def test_solvent_and_spin_guards():
    mol = gto.M(atom='Fe 0 0 0; F 0 0 1.8', spin=1, verbose=0,
                basis=mb.romelt_basis(fe_basis='TZVP'))
    assert mol.nao == 33+19
    c = mb.romelt(fe_basis='TZVP')
    mf = dft.UKS(mol, xc='b3lyp5')
    wet = mb.romelt_water(mf)
    assert getattr(mf, 'with_solvent', None) is None
    assert mb.protocol(wet, 'TPSS') == c.protocol
    assert mb.protocol(mb.romelt_water(dft.ROKS(mol, xc='b3lyp5')), 'TPSS') != c.protocol
    with pytest.raises(ValueError, match='before SCF'):
        mb.romelt_water(wet)
    mf.converged = True
    with pytest.raises(ValueError, match='before SCF'):
        mb.romelt_water(mf)
    sol = wet.with_solvent
    assert sol.eps == 80.151 and sol.method == 'COSMO'
    for key, val in [('method', 'C-PCM'), ('eps', 78.35), ('frozen', True),
                     ('vdw_scale', 1.1), ('r_probe', .15), ('radii_table', np.ones(100))]:
        keep = getattr(sol, key)
        setattr(sol, key, val)
        with pytest.raises(ValueError, match='environment'):
            mb.analyze(wet, geometry='TPSS', calibration=c)
        setattr(sol, key, keep)
    assert mb.protocol(wet, 'TPSS') == c.protocol
    wet.converged = True
    with pytest.raises(ValueError, match='calibrated solvent'):
        mb.analyze(wet, geometry='TPSS', calibration=c)
    with pytest.raises(ValueError, match='nonrelativistic'):
        mb.romelt_basis(fe_basis='ZORA-TZVP')


def test_inactive_solvent_shortcut():
    from pyscf import scf

    mol = gto.M(atom='H 0 0 0', spin=1, basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match='HF1e'):
        mb.romelt_water(scf.UHF(mol))
    assert mb.romelt_water(scf.uhf.UHF(mol)).with_solvent.method == 'COSMO'


def test_iron_radial_precision():
    basis = mb.romelt_basis(fe_basis='TZVP')
    mol = gto.M(atom='Fe 0 0 0', basis=basis, verbose=0)
    assert mol.nao == 33
    full = gto.basis.load('tzv', 'Fe')+[[1, [.134915, 1.]]]
    other = gto.M(atom='Fe 0 0 0', basis={'Fe': full}, verbose=0)
    a, b = [mb.protocol(dft.RKS(m), 'TPSS') for m in (mol, other)]
    assert a.fe_basis == 'TZVP' and b.fe_basis != a.fe_basis
    x, y = [m.eval_gto('GTOval_sph', np.zeros((1, 3))) for m in (mol, other)]
    assert 2.e-5 < abs(x-y).max() < 3.e-5


def test_contact_coulomb_fit():
    mol = gto.M(atom='Fe1 0 0 0', charge=3, spin=5, basis=mb.romelt_basis(), verbose=0)
    values = []
    for aux, naux in ((None, 0), ('def2-universal-jfit', 89), (mb.contact_auxbasis(mol), 100)):
        mf = dft.UKS(mol, xc='TPSS')
        if aux is not None:
            mf = mf.density_fit(auxbasis=aux)
        mb.configure_grid(mf, radial=180, angular=302)
        mf.run(conv_tol=1.e-11, conv_tol_grad=2.e-7)
        assert mf.converged
        if naux:
            assert mf.with_df.auxmol.nao == naux
        row, = mb.analyze(mf)
        values.append(row['rho0'])
    direct, standard, modified = values
    assert .08 < standard-direct < .083
    assert .001 < modified-direct < .0013


def test_aqueous_operator_replay_and_reoptimization():
    import json
    from benchmarks import mossbauer_water as water

    data = json.loads(water.DATA.read_text())
    assert set(data['cases']) == {s+'.'+b for s in water.base.SITES for b in water.IRON}
    for key, r in data['cases'].items():
        b = key.split('.')[-1]
        assert r['eps'] == 80.151 and r['points'] > 600 and r['version'] == '7.0.0'
        ref = mb.romelt(fe_basis=water.IRON[b])
        if b == 'tz':
            assert .00704 < r['fixed_dm_basis_change'] < .00706
        shared = r['shared']
        assert abs(shared['rho0']-r['rho0']) < 6.e-10
        np.testing.assert_allclose(shared['V'], r['V'], atol=6.e-8, rtol=0)
        mhz = mb.quadrupole(shared['V'])['dEQ_MHz']
        # ORCA's printed MHz values are consistent with a rounded EFG conversion.
        assert abs(mhz*234.965/AU_BARN_TO_MHZ-r['dEQ_MHz']) < 5.1e-7
        assert abs(r['dEQ_mm_s']-r['dEQ_MHz']/11.6) < 6.e-7
        for side in ('cpu', 'gpu'):
            p = r[side]
            assert mb.Protocol(**p['protocol']) == ref.protocol
            assert abs(p['rho0']-r['rho0']) < .0021
            np.testing.assert_allclose(p['V'], r['V'], atol=.016, rtol=0)
            assert abs(mb.quadrupole(p['V'])['dEQ_mm_s']-p['dEQ_mm_s']) < 1.e-11
        cpu, gpu = r['cpu'], r['gpu']
        assert abs(cpu['rho0']-gpu['rho0']) < 7.e-6
        np.testing.assert_allclose(cpu['V'], gpu['V'], atol=.00051, rtol=0)
        assert abs(abs(cpu['dEQ_mm_s'])-abs(gpu['dEQ_mm_s'])) < 2.3e-6
        if key.startswith('fe3f6'):
            assert cpu['dEQ_mm_s']*gpu['dEQ_mm_s'] < 0
            assert abs(gpu['dEQ_mm_s']) < 8.e-5


def test_water_stability_and_pairs():
    import json
    from benchmarks import mossbauer_water as water

    data = json.loads(water.DATA.read_text())
    assert len(data['controls']) == 96
    for b in water.IRON:
        chloride = data['cases']['fe2cl4.'+b]
        low = chloride['stable']
        neg, pos = low['stability_min']
        assert neg < 0. < pos and chloride['dEQ_mm_s'] < 0. < low['dEQ_mm_s']
        assert 49 < 1.e6*(chloride['energy_Eh']-low['energy_Eh']) < 62
        assert data['cases']['fe2f6.'+b]['stable']['stability_min'][0] > 0
        paths = data['paths'][b]
        t, energy, eq = np.array(paths['path']).T
        np.testing.assert_allclose(t, [-.05, 0., .05, .5, .95, 1., 1.05])
        assert (energy[[0, 2]] < energy[1]-1.e-7).all()
        assert (energy[[4, 6]] > energy[5]+3.e-7).all()
        assert energy[5] < energy[1]-4.9e-5
        for i, opt in zip((1, 5), paths['optimized']):
            assert abs(opt['energy_Eh']-energy[i]) < 5.e-10
            assert abs(opt['dEQ_mm_s']-eq[i]) < 1.e-8
    for method in ('B3LYP5', *water.CONTROL_METHODS):
        for b in water.IRON:
            warn = b == 'tz' and method in ('BP86', 'TPSS')
            with pytest.warns(UserWarning, match='S39') if warn else nullcontext():
                d = water.density_errors(data, method, b)
            assert set(d) == set(water.base.SITES)
            if method == 'B3LYP5':
                mae = np.mean(abs(np.array(list(d.values()))), axis=0)
                expected = [.031713, .010588] if b == 'cp' else [.014552, .044328]
                np.testing.assert_allclose(mae, expected, atol=6.e-7, rtol=0)
            if method == 'TPSS' and b == 'tz':
                assert {s for s in d if d[s][1] > 1} == {'fe6o4', 'fe2f6'}


def test_control_operators_and_independent_scfs():
    import json
    from benchmarks import mossbauer_water as water

    data = json.loads(water.DATA.read_text())
    reference = data['controls']
    for key, row in reference.items():
        _, method, basis, env = key.split('.')
        s = row['shared']
        assert abs(s['rho0']-row['rho0']) < 5.e-10
        np.testing.assert_allclose(s['V'], row['V'], atol=5.e-8, rtol=0)
        mhz = mb.quadrupole(s['V'])['dEQ_MHz']
        assert abs(mhz*234.965/AU_BARN_TO_MHZ-row['dEQ_MHz']) < 5.1e-7
        if env == 'gas':
            assert not {'cpu', 'gpu'}.intersection(row)
            continue
        p = mb.romelt(method, fe_basis=water.IRON[basis], source='table1').protocol
        for side in ('cpu', 'gpu'):
            assert mb.Protocol(**row[side]['protocol']) == p
            assert abs(mb.quadrupole(row[side]['V'])['dEQ_mm_s']-row[side]['dEQ_mm_s']) < 1.e-11
        np.testing.assert_allclose(row['cpu']['V'], row['gpu']['V'], atol=1.8e-5, rtol=0)
    for method in water.CONTROL_METHODS:
        for basis in water.IRON:
            errors = water.control_errors(data, method, basis)
            assert set(errors) == set(water.base.SITES)
            for site, (cpu, gpu, contact, gap) in errors.items():
                assert contact < 9.1e-6 and gap < 5.2e-6
                if (site, method, basis) == ('fe2cl4', 'BP86', 'tz'):
                    assert .0092 < min(cpu, gpu) < max(cpu, gpu) < .0093
                    r = reference['fe2cl4.BP86.tz.water']
                    assert r['cpu']['dEQ_mm_s'] < 0 < r['dEQ_MHz']
                else:
                    assert max(cpu, gpu) < .00228


def test_reject_incomplete_or_mislabeled_controls():
    import json
    from benchmarks import mossbauer_water as water

    data = json.loads(water.DATA.read_text())
    cases = data['cases']
    pairs = data['controls']
    cpu, gpu = [{k: r.pop(side) for k, r in cases.items()} for side in ('cpu', 'gpu')]
    wet_cpu, wet_gpu = [{k: r.pop(side) for k, r in pairs.items() if k.endswith('.water')}
                        for side in ('cpu', 'gpu')]
    args = data, cpu, gpu, data['paths']
    joined = water.combine(*args, wet_cpu, wet_gpu)
    assert joined == json.loads(water.DATA.read_text())
    with pytest.raises(ValueError, match='both CPU and GPU'):
        water.combine(*args, wet_cpu)
    with pytest.raises(ValueError, match='incomplete gpu'):
        water.combine(*args, wet_cpu, {})
    wrong = dict(wet_gpu)
    wrong['fe2cl4.BP86.tz.water'] = wet_cpu['fe2cl4.TPSS.tz.water']
    with pytest.raises(ValueError, match='control protocol'):
        water.combine(*args, wet_cpu, wrong)
    assert all('cpu' not in r for r in pairs.values())


def test_si_repeated_entries_and_independent_geometries():
    import json
    from benchmarks import mossbauer_si_checks as checks
    from benchmarks.mossbauer_literature import solve

    with pytest.warns(UserWarning, match='retaining S36'):
        t = mb.romelt('TPSS', fe_basis='TZVP')
    with pytest.warns(UserWarning, match='excluding S39'):
        b = mb.romelt('BP86', fe_basis='TZVP')
    series = [dict(zip(c.names, zip(c.density, c.shift))) for c in [t.regression, b.regression]]
    rows, bp = series
    same = {n for n in rows if rows[n] == bp.get(n)}
    assert same == {'fe2f6', 'fe6o4', 'feno6'}
    assert {n: rows[n][0] for n in same} == {
        'fe2f6': 11579.39, 'fe6o4': 11586.02, 'feno6': 11582.79}
    np.testing.assert_allclose([t.alpha, t.beta], [-.33584331, 1.32586283], atol=1.e-8)
    a, b, r2, sd = solve({k: p for k, p in rows.items() if k not in same}, t.center)
    np.testing.assert_allclose([a, b, r2, sd], [-.35913405, 1.43311894, .88260531, .10858619],
                               atol=1.e-8)
    x = t.regression.density
    assert max(abs(t.predict(x)-a*(x-t.center)-b)) == pytest.approx(.1214634523)
    records = json.loads(checks.DATA.read_text())
    assert len(records) == 16
    for name, (_, _, charge, mult, count) in checks.MODELS.items():
        coords = {}
        for geometry in ('TPSS', 'BP86'):
            for method in ('TPSS', 'BP86'):
                r = records[f'{name}.{geometry}.{method}']
                assert r['version'] == '7.0.0'
                inp = r['input']
                assert f'CPCMC(water) {method} RI AutoAux TZVP' in inp
                xyz = inp.split(f'* xyz {charge} {mult}\n')[1].split('\n*')[0]
                assert len(xyz.splitlines()) == count
                assert coords.setdefault(geometry, xyz) == xyz
            t, b = (records[f'{name}.{geometry}.{method}']['rho0'] for method in ('TPSS', 'BP86'))
            assert .90 < t-b < 1.04
            if name in same:
                assert abs(b-rows[name][0]) < .14
                assert abs(t-rows[name][0]) > .97
            else:
                assert name == 'fe3cn6' and abs(b-11583.) < .08
        assert coords['TPSS'] != coords['BP86']
