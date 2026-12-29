"""UKS double-hybrid response: ORCA 7, determinants and the closed-shell limit."""
import copy

import numpy as np
import pytest
from pyscf import dft, gto

from benchmarks.dh_td import JFIT, response
from benchmarks.udh_td import compare, dense, molecule, solve
from electrolites import dh_td
from benchmarks.td_window_fci import NH2, determinants as _determinants

AUX = 'def2-svp-ri'
TERMS = ('external', 'internal', 'v3', 'direct')


@pytest.mark.parametrize('name,model,tda,control', [
    ('nh2', 'B2PLYP', False, 'global'), ('ch2', 'PBE-QIDH-ORCA7', True, 'global'),
    ('ch2', 'B2GP-PLYP', False, 'global'), ('nh2', 'RSX-QIDH', False, 'nori'),
    ('nh2', 'WB2GP-PLYP', True, 'rijonx'),
])
def test_orca(name, model, tda, control):
    mf = solve(molecule(name), model, control)
    a = dh_td.analyze(dense(mf, tda), model, auxbasis=AUX, block_size=2,
                      doubles='orca7-nori' if control == 'nori' else 'coulomb')
    assert a['reference'] == 'UKS' and a['tda'] == tda and a['singlet'] is None
    assert (a['s2'] is None) != tda
    errors = compare(name, control, a)
    tol = 2.5e-6 if model.startswith('WB') else 1e-6
    assert errors.pop('parent') < tol
    assert errors.pop('terms', 0.) < 5.5e-6
    assert max(v['correction'] for v in errors.values()) < 5e-7
    assert max(v['excitation'] for v in errors.values()) < tol


def _small(tda, nroots=4):
    mol = gto.M(atom=NH2, spin=1, basis='sto-3g', verbose=0)
    return dense(solve(mol, 'B2PLYP', level=2), tda, nroots)


@pytest.mark.parametrize('tda', [True, False])
def test_determinants(tda):
    """The forward amplitudes keep their own norm in full response."""
    td = _small(tda)
    a = dh_td.analyze(td, 'B2PLYP', auxbasis=AUX, projection='x')
    for i in (0, 3):
        ref = _determinants(td, i, AUX, nonunit=not tda)
        np.testing.assert_allclose(a['components'][i], ref, atol=1e-10, rtol=0)
    b = dh_td.analyze(td, 'B2PLYP', auxbasis=AUX)
    change = abs(b['components']-a['components']).max()
    assert change == 0 if tda else change > 1e-5


@pytest.mark.parametrize('model,tda,opts', [
    ('B2PLYP', True, {}), ('B2PLYP', False, {}), ('B2PLYP', False, dict(projection='x')),
    ('WB2PLYP', False, dict(doubles='orca7-nori')),
])
def test_closed_shell_limit(model, tda, opts):
    """UKS roots of a closed shell are the RKS singlets and M_S = 0 triplets."""
    mol = gto.M(atom='O 0 0 0; H .1 .77 .58; H 0 -.74 .53', basis='sto-3g', verbose=0)
    mf = solve(mol, model, level=2)
    # The conversion keeps the orbitals but drops the convergence flag.
    uks = mf.to_uks().set(converged=True)
    u = dh_td.analyze(dense(uks, tda, 20), model, auxbasis=AUX, **opts)
    for singlet in (True, False):
        r = dh_td.analyze(response(mf, singlet, tda, False), model, auxbasis=AUX, **opts)
        for k, e in enumerate(r['uncorrected']):
            j = np.argmin(abs(u['uncorrected']-e))
            assert abs(u['uncorrected'][j]-e) < 1e-8
            for key in TERMS:
                np.testing.assert_allclose(u[key][j], r[key][k], atol=2e-8, rtol=0)


def test_reference_and_restrictions():
    mol = molecule('nh2')
    mf = dh_td.reference(mol, 'WB2PLYP', jfit=JFIT)
    assert isinstance(mf, dft.uks.UKS) and mf.only_dfj
    td = _small(False)
    a = dh_td.analyze(td, 'B2PLYP', auxbasis=AUX)
    b = dh_td.analyze(td, 'SCS/SOS-B2PLYP21', auxbasis=AUX, block_size=100)
    np.testing.assert_allclose(dh_td.reweight(a, 'SCS/SOS-B2PLYP21')['excitation'],
                               b['excitation'], atol=1e-13, rtol=0)
    with pytest.raises(ValueError, match='KS parent'):
        dh_td.analyze(td, 'PBE0-DH')
    other = copy.copy(td)
    other.xy = [(x, (-y[0], -y[1])) for x, y in td.xy]
    for projection in ('x', 'x+y'):
        with pytest.raises(ValueError, match='residual'):
            dh_td.analyze(other, 'B2PLYP', projection=projection)
    td.frozen = [0]
    with pytest.raises(NotImplementedError, match='integer'):
        dh_td.analyze(td, 'B2PLYP')


def test_frozen_determinants():
    from pyscf import tdscf
    mf = _small(True)._scf
    td = tdscf.uks.TDDFT(mf).set(nstates=3, frozen=1, conv_tol=1e-9)
    td.kernel()
    a = dh_td.analyze(td, 'B2PLYP', auxbasis=AUX, projection='x')
    assert a['ncore'] == 1
    for i in range(3):
        ref = _determinants(td, i, AUX, nonunit=True)
        np.testing.assert_allclose(a['components'][i], ref, atol=1e-10, rtol=0)
