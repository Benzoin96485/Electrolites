"""Frozen occupied cores for unrestricted CIS(D) and double hybrids."""
import numpy as np
import pytest
from pyscf import gto, tdscf

from benchmarks import udh_td
from benchmarks.ufrozen_td import calculate, check, reference, response
from electrolites import _utd, cis_d, dh_td


@pytest.mark.parametrize('name,control,tda', [
    ('nh2', 'hf', True), ('ch2', 'global', False), ('nh2', 'nori', True),
    ('nh2', 'rijonx', False), ('tif3', 'hf', True),
])
def test_orca(name, control, tda):
    mf = reference(name, control)
    dm = mf.make_rdm1()
    row = calculate(mf, name, control, tda)
    assert row['solver'] == ('iterative' if name == 'tif3' else 'dense')
    assert row['root_residual'] < 1e-8
    check(row)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)


@pytest.mark.parametrize('tda', [True, False])
def test_active_equations(tda):
    """Zero hole rows of both spins, active rows obey the all-orbital operator."""
    mf = reference('nh2', 'global', level=2)
    td = response(mf, tda, 4)
    roots = dh_td.solve_frozen(td, 1)
    assert td.xy is None and td.frozen is None
    full, mask = [], []
    for part in range(1 if tda else 2):
        for s in (0, 1):
            z = np.array([xy[part][s] for xy in roots.xy])
            pad = np.pad(z, ((0, 0), (1, 0), (0, 0)))
            full.append(pad.reshape(4, -1))
            keep = np.zeros(pad.shape[1:], dtype=bool)
            keep[1:] = True
            mask.append(keep.ravel())
    full, mask = np.hstack(full), np.hstack(mask)
    res = abs(td.gen_vind()[0](full)-roots.e[:, None]*full)
    assert res[:, mask].max() < 1e-9 < 1e-6 < res[:, ~mask].max()
    # The native PySCF frozen response has the same input format and roots.
    native = tdscf.uks.TDA(mf) if tda else tdscf.uks.TDDFT(mf)
    native.set(nstates=4, frozen=1, conv_tol=1e-9, lindep=1e-20, max_cycle=150)
    native.kernel(x0=np.array([np.hstack([b.ravel() for p in (xy[:1] if tda else xy) for b in p])
                               for xy in roots.xy]))
    a = dh_td.analyze(roots, 'B2PLYP', auxbasis='def2-svp-ri')
    b = dh_td.analyze(native, 'B2PLYP', auxbasis='def2-svp-ri')
    assert a['ncore'] == b['ncore'] == 1
    np.testing.assert_allclose(a['excitation'], b['excitation'], atol=1e-8, rtol=0)


def test_closed_shell_limit():
    mol = gto.M(atom='O 0 0 0; H .1 .77 .58; H 0 -.74 .53', basis='sto-3g', verbose=0)
    mf = udh_td.solve(mol, 'B2PLYP', level=2)
    uks = mf.to_uks().set(converged=True)
    u = dh_td.analyze(dh_td.solve_frozen(response(uks, False, 16), 1), 'B2PLYP',
                      auxbasis='def2-svp-ri')
    for singlet in (True, False):
        td = tdscf.rks.TDDFT(mf).set(nstates=3, singlet=singlet, conv_tol=1e-9)
        r = dh_td.analyze(dh_td.solve_frozen(td, 1), 'B2PLYP', auxbasis='def2-svp-ri')
        for e, c in zip(r['uncorrected'], r['components']):
            j = np.argmin(abs(u['uncorrected']-e))
            np.testing.assert_allclose(u['uncorrected'][j], e, atol=1e-8, rtol=0)
            np.testing.assert_allclose(u['components'][j], c, atol=2e-8, rtol=0)


def test_restrictions():
    mf = reference('nh2', 'hf')
    for ncore in (0, 4, -1):
        with pytest.raises(ValueError):
            cis_d.solve_frozen(response(mf, True, 3), ncore)
    for ncore in ([0], True, 1.):
        with pytest.raises(NotImplementedError, match='integer'):
            cis_d.solve_frozen(response(mf, True, 3), ncore)
    with pytest.raises(ValueError, match='root count'):
        cis_d.solve_frozen(response(mf, True, 10000), 1)
    with pytest.raises(ValueError, match='solver'):
        cis_d.solve_frozen(response(mf, True, 3), 1, solver='exact')
    roots = cis_d.solve_frozen(response(mf, True, 3), 1)
    with pytest.raises((ValueError, NotImplementedError)):
        cis_d.solve_frozen(roots, 1)
    # A different core count cannot reuse these amplitudes.
    roots.frozen = 2
    with pytest.raises(ValueError, match='occupied-by-virtual'):
        cis_d.analyze(roots)
    roots.frozen = 1
    with pytest.raises(NotImplementedError, match='frozen'):
        _utd.reference(roots)
