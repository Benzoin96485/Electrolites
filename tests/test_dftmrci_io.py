"""ORCA 7 DFT/MRCI data interchange including raw byte and AO-order checks."""
from dataclasses import replace
import struct

import numpy as np
from pyscf import df, dft, gto
import pytest

from electrolites import dftmrci_io as io


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
                basis='def2-svp', verbose=0)
    mf = dft.RKS(mol, xc='bhandhlyp').run(conv_tol=1e-10)
    return io.from_rks(mf, 'def2-svp-ri')


def test_independent_ri_inverse_and_header(water, tmp_path):
    txt, path = io.write_interface(tmp_path / 'water.orca', water)
    assert txt.name == 'water.orca.DFTMRCI.inp' and path.name == 'water.orca.bkji'
    raw = path.read_bytes()
    n, k = struct.unpack_from('<ii', raw, 0)
    assert n == 24 and k == 76 and len(raw) == 8 + n*(n+1)//2*k*8
    # Explicitly contract the unwhitened three-centre integrals and metric.
    mol, aux, c = water.mol, water.auxmol, water.mo_coeff
    raw3c = df.incore.aux_e2(mol, aux)
    b = np.einsum('mnQ,mi,nj->ijQ', raw3c, c, c, optimize=True)
    b = np.array([b[i, j] for i in range(n) for j in range(i+1)])
    expected = b @ np.linalg.solve(aux.intor('int2c2e'), b.T)
    file3c = np.frombuffer(raw, dtype='<f8', offset=8).reshape(-1, k)
    np.testing.assert_allclose(file3c @ file3c.T, expected, atol=2e-11, rtol=0)
    assert io.read_interface(txt).max_eri_error(block=23) < 2e-11


@pytest.mark.parametrize('include_aux', [True, False])
def test_distinct_ao_orders(water, tmp_path, include_aux):
    info = water if include_aux else replace(water, auxmol=None)
    path, _ = io.write_interface(tmp_path / 'case', info)
    raw = path.read_text()
    assert ('$AUXBASIS' in raw) == include_aux
    # First oxygen p shell starts at 3. C has px,py,pz and S has pz,px,py.
    mo = raw.split('$MOLECULAR_ORBITAL_COEFFICIENTS')[1].strip().splitlines()
    ov = raw.split('$OVERLAP_MATRIX')[1].strip().splitlines()
    np.testing.assert_allclose(np.array([x.split() for x in mo[3:6]], float),
                               info.mo_coeff[3:6, :5], atol=1e-15)
    # First column block couples to first H (the diagonal p block is identity).
    np.testing.assert_allclose(np.array(ov[14].split()[3:6], float),
                               info.overlap[14, [5, 3, 4]], atol=1e-15)
    result = io.read_interface(path)
    for name in ('mo_energy', 'mo_coeff', 'hcore', 'overlap', 'bkji'):
        np.testing.assert_allclose(getattr(result, name), getattr(info, name), atol=1e-14)
    assert result.nocc == 5
    if not include_aux:
        with pytest.raises(ValueError, match='explicit RI-C'):
            result.max_eri_error()
    assert result.max_eri_error('def2-svp-ri') < 3e-11


def test_fg_phase_conventions_and_general_contractions(tmp_path):
    # Artificial through-g basis with two contractions in the first shell.
    basis = {'H': [[0, [1.3, 1., .1], [.23, -.05, .9]], [3, [.7, 1.]], [4, [.8, 1.]]]}
    mol = gto.M(atom='H 0 0 0; H .3 .4 .6', basis=basis, charge=0, verbose=0)
    mf = dft.RKS(mol, xc='0.5*HF+0.5*B88,LYP').run(conv_tol=1e-9)
    data = io.from_rks(mf, 'def2-svp-ri')
    path, _ = io.write_interface(tmp_path / 'fg', data)
    raw = path.read_text().split('$MOLECULAR_ORBITAL_COEFFICIENTS')[1].strip().splitlines()
    # m = 0,+1,-1,+2,-2,+3,-3,+4,-4, with the last two pairs phase reversed.
    rows = np.asarray([x.split() for x in raw[9:18]], dtype=float)
    expected = data.mo_coeff[[13, 14, 12, 15, 11, 16, 10, 17, 9], :5].copy()
    expected[5:] *= -1
    np.testing.assert_allclose(rows, expected, atol=1e-14)
    assert io.read_interface(path).max_eri_error() < 1e-10


def test_broken_or_mixed_pair_is_detectable(water, tmp_path):
    path, binary = io.write_interface(tmp_path/'test', water)
    original = binary.read_bytes()
    binary.write_bytes(original[:-8])
    with pytest.raises(ValueError, match='BKJI file size'):
        io.read_interface(path)
    binary.write_bytes(struct.pack('<ii', 24, 90) + original[8:])
    with pytest.raises(ValueError, match='BKJI dimensions'):
        io.read_interface(path)
    binary.write_bytes(original[:8] + struct.pack('<d', np.nan) + original[16:])
    with pytest.raises(ValueError, match='finite RI-C'):
        io.read_interface(path)
    binary.write_bytes(original[:8] + struct.pack('<d', 4.) + original[16:])
    assert io.read_interface(path).max_eri_error() > 1
    binary.write_bytes(original)
    raw = path.read_text()
    for bad in (raw.replace('_X_BECKE', '_X_SLATER'), raw.replace('$SCF', '$DUPLICATE'),
                raw.replace('NCLOSED', 'NOPENS'), raw.rstrip()[:-4]):
        path.write_text(bad)
        with pytest.raises(ValueError):
            io.read_interface(path)


def test_export_checks(water, tmp_path):
    with pytest.raises(ValueError, match='orbital metric'):
        io.write_interface(tmp_path / 'bad', replace(water, mo_coeff=water.mo_coeff*1.01))
    with pytest.raises(ValueError, match='MO hcore'):
        io.write_interface(tmp_path / 'bad', replace(water, hcore=-water.hcore))
    mf = dft.RKS(water.mol, xc='pbe0')
    with pytest.raises(ValueError, match='converge'):
        io.from_rks(mf, 'def2-svp-ri')
    mf.converged = True
    with pytest.raises(ValueError, match='BHLYP'):
        io.from_rks(mf, 'def2-svp-ri')
    assert not list(tmp_path.iterdir())
