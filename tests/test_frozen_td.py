"""Occupied-core windows for RHF CIS(D) and RKS double hybrids."""
import numpy as np
import pytest
from pyscf import tdscf

from benchmarks.frozen_td import calculate, reference
from electrolites import dh_td, soc_td


@pytest.mark.parametrize('name,control,tda,singlet', [
    ('water', 'hf', True, True), ('h2co', 'hf', True, False),
    ('water', 'global', False, True), ('water', 'nori', False, False),
    ('h2co', 'rijonx', False, True),
])
def test_frozen_orca(name, control, tda, singlet):
    mf = reference(name, control)
    dm = mf.make_rdm1()
    row = calculate(mf, name, control, tda, singlet)
    assert row['ncore'] == (1 if name == 'water' else 2)
    assert row['solver'] == 'dense'
    assert row['root_residual'] < 1e-9
    errors = row['errors']
    assert errors.pop('parent') < {'hf': 1e-8, 'global': 3e-7}.get(control, 4.3e-6)
    assert errors.pop('terms') < 6e-6
    assert max(v['correction'] for v in errors.values()) < (1.8e-6 if control == 'rijonx' else 7e-7)
    assert max(v['excitation'] for v in errors.values()) < (7e-7 if control in ('hf', 'global') else 4.5e-6)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)


def test_frozen_response_projection():
    mf = reference('water', 'global')
    td = tdscf.rks.TDDFT(mf).set(nstates=3, singlet=True, conv_tol=1e-9, lindep=1e-20)
    frozen = dh_td.solve_frozen(td, 1)
    assert td.xy is None and td.frozen is None
    # Insert a zero hole row independently into both X and Y. Only the
    # active rows of the full-space action obey the response equation.
    xy = np.asarray(frozen.xy)
    full = np.pad(xy, ((0, 0), (0, 0), (1, 0), (0, 0)))
    action = td.gen_vind()[0](full.reshape(3, -1)).reshape(full.shape)
    res = action-full*frozen.e[:, None, None, None]
    assert abs(res[:, :, 0]).max() > 1e-6
    assert abs(res[:, :, 1:]).max() < 1e-9
    a = dh_td.analyze(frozen, 'B2PLYP', auxbasis='def2-svp-ri', projection='x')
    # Exercise the native PySCF input format at the verified roots.
    # Its unseeded small-space Davidson iteration can lose rank here.
    native = td.set(frozen=1, max_cycle=150)
    native.kernel(x0=np.sqrt(2.)*xy.reshape(3, -1))
    b = dh_td.analyze(native, 'B2PLYP', auxbasis='def2-svp-ri', projection='x')
    np.testing.assert_allclose(a['excitation'], b['excitation'], rtol=0, atol=1e-8)
    with pytest.raises(NotImplementedError, match='frozen'):
        soc_td._read(frozen, 4, 19, np)
    frozen.frozen = 2
    with pytest.raises(NotImplementedError, match='frozen'):
        dh_td.analyze(frozen, 'B2PLYP')
