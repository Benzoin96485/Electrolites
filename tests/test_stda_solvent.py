"""sTDA controls with external orbitals, surface response switches and a matched cavity."""
import json

import numpy as np
import pytest

from benchmarks import stda_solvent as bench
from electrolites import stda


def test_table_iii():
    # Ghosh & Islam (2010), Table III. One value from each heavy element
    # in the molecular controls. The stored values are rounded to four places.
    table = dict(Si=4.1551309, P=4.725803974, S=5.295979241, Cl=5.866186484,
                 Se=5.479496097, Br=5.911099645)
    assert all(stda.HARDNESS[k] == round(v, 4) for k, v in table.items())


def test_same_orbitals():
    with np.load(bench.ARCHIVE) as data:
        meta = json.loads(str(data['metadata']))
        cases = meta['cases']
        assert meta['program'] == 'ORCA 7.0.0'
        assert {k: row['input'] for k, row in cases.items()} == dict(bench.inputs())
        results = list(bench.replay(data))
    assert len(cases) == 76 and len(results) == 52 and sum(r['roots'] for r in results) == 440
    for row in results:
        errors = row['errors']
        assert errors['energy_ev'] < 7.e-5, row
        assert errors['f_length'] < 1.e-5 and errors['f_velocity'] < 6.e-5, row
        assert max(errors['R_length_cgs'], errors['R_velocity_cgs']) < 1.3e-3, row
    for system in ('h2s', 'ph2'):
        for mode in ('sTDA', 'sTDDFT'):
            wet = cases[f'{system}-{mode}-water']
            cosmo = cases[f'{system}-{mode}-cpcmc']
            assert meta['references'][cosmo['reference']]['scaling'] == 'COSMO'
            assert cosmo['scf'] != wet['scf'] and cosmo['states'] != wet['states']
            assert abs(wet['states'][0][0]-cases[f'{system}-{mode}-vac']['states'][0][0]) > .01
            for name, row in cases.items():
                if (not name.startswith(f'{system}-{mode}-') or 'triplet' in name
                        or name.endswith(('vac', 'cpcmc'))):
                    continue
                assert row['reference'] == wet['reference'] and not row['lr']
                assert all(row[k] == wet[k] for k in ('states', 'scf', 'primary', 'selected'))


@pytest.mark.parametrize('mode', ['TDA', 'TDDFT'])
def test_conventional_controls(mode):
    with np.load(bench.ARCHIVE) as data:
        cases = json.loads(str(data['metadata']))['cases']
    records = {key.split('-')[-1]: row for key, row in cases.items() if key.startswith(f'h2s-{mode}-')}
    auto, opt, eq = (records[k] for k in ('water', 'opt', 'eq'))
    assert auto['energy_ev'] == opt['energy_ev'] and auto['lr'] == opt['lr'] == ['non-equilibrium']
    assert auto['energy_ev'] == records['lrminus']['energy_ev']
    assert eq['lr'] == ['equilibrium'] and abs(eq['de']-opt['de']) > 1.e-4
    # LRCPCM 0 disables LR. ORCA still adds a separate solvent term.
    unit, off, higher = (records[k] for k in ('unit', 'off', 'higher'))
    static = records['offeq']
    assert unit['davidson'] == off['davidson'] == higher['davidson'] == static['davidson']
    assert off['energy_ev'] == records['offopt']['energy_ev']
    assert unit['energy_ev'] == records['unitlr']['energy_ev']
    assert not any(unit['shift_eh']) and not off['lr'] and not higher['lr']
    assert static['term'] == 'slow' and off['term'] == higher['term'] == 'fast'
    assert not static['lr'] and static['de'] < higher['de'] < off['de'] < unit['de']-.008
    for row in (off, higher, static):
        assert abs(row['davidson']+row['shift_eh'][0]-row['de']) < 5.1e-8
        assert abs(row['final']-row['scf']-row['de']) < 1.e-9


@pytest.mark.parametrize('key', ['h2s_water', 'ph2_water', 'h2s_cpcmc', 'ph2_cpcmc'])
def test_independent_scf(key):
    with np.load(bench.ARCHIVE) as data:
        meta = json.loads(str(data['metadata']))
        mf = bench.reference(data, meta, key, independent=True)
        assert abs(mf.mo_energy-data[key+'_e']).max() < 5.e-5
    for name, row in meta['cases'].items():
        if row['reference'] == key and name.endswith(('water', 'cpcmc')) and 'states' in row:
            assert bench.compare(mf, name, row, meta['columns'])['energy_ev'] < 4.e-5


def test_gpu_polarized():
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    from gpu4pyscf import dft
    from pyscf import gto

    for system, method in [('h2s', 'C-PCM'), ('ph2', 'COSMO')]:
        xc, spin, atom = bench.MOLECULES[system]
        mol = gto.M(atom=atom, spin=spin, basis='def2-svp', verbose=0)
        mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc.lower()).PCM()
        mf.with_solvent.set(method=method, eps=78., lebedev_order=11)
        mf.grids.level = 1
        mf.run(conv_tol=1.e-11, conv_tol_grad=1.e-7)
        assert mf.converged
        # Copy just the orbital data. The CPU check has no reaction-field object.
        from pyscf import dft as cpu
        other = (cpu.UKS if spin else cpu.RKS)(mol, xc=xc.lower())
        other.mo_coeff, other.mo_occ, other.mo_energy = (
            cp.asnumpy(x) for x in (mf.mo_coeff, mf.mo_occ, mf.mo_energy))
        other.converged = True
        for singlet in ([True] if spin else [True, False]):
            options = dict(singlet=singlet, ethresh=13., ptlimit=24., block_size=7)
            a = stda.matrices(mf, solvent='orbitals', **options)
            b = stda.matrices(other, **options)
            assert isinstance(a['a'], cp.ndarray)
            assert np.array_equal(a['configurations'], b['configurations'])
            for k in ('a', 'b', 'pt_shift'):
                assert abs(cp.asnumpy(a[k])-b[k]).max() < 1.e-11
            for tda in (True, False):
                r = stda.analyze(mf, tda=tda, solvent='orbitals', **options)
                q = stda.analyze(other, tda=tda, **options)
                assert r['backend'] == 'gpu' and q['backend'] == 'cpu'
                assert r['solvent']['method'] == method and not r['solvent']['linear_response']
                for k in ('energy', 'f_length', 'f_velocity', 'R_length', 'R_velocity'):
                    assert abs(r[k]-q[k]).max() < 1.e-9


def test_solvent_correction_from_density():
    with np.load(bench.ARCHIVE) as data:
        rows = list(bench.conventional_shifts(data))
    assert len(rows) == 8
    assert max(row['printed_error'] for row in rows) < 5.e-8
    assert max(row['energy_error'] for row in rows) < 1.e-10
    assert sum(np.count_nonzero(row['shifts_eh']) for row in rows) == 30
