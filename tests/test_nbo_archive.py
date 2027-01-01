"""NBO 7 section B.7 plus independent conventions and malformed archives."""
import re

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data.nist import BOHR, HARTREE2EV

from electrolites import nbo
from electrolites.nbo_archive import Archive


GEOM = 'O 0 0 .05; H .2 .78 -.46; H .2 -.68 -.53'


def state(geom=GEOM, basis='def2-svp', spin=0, *, gpu=False, **kwargs):
    m = gto.M(atom=geom, spin=spin, basis=basis, verbose=0, **kwargs)
    mf = (scf.UHF if spin else scf.RHF)(m)
    if gpu:
        mf = mf.to_gpu()
    mf.conv_tol, mf.conv_tol_grad = 1.e-11, 1.e-8
    mf.kernel()
    assert mf.converged
    return mf


def close(a, b, tol=1.e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0.)


@pytest.mark.parametrize('geom,basis,spin,cart', [
    (GEOM, 'def2-svp', 0, False),
    (GEOM, '6-31g*', 0, True),
    ('O 0 0 0; H .05 .03 .97', 'cc-pvdz', 1, False),
    ('H .12 -.06 0', 'sto-3g', 1, False),
    ('He 0 0 0; ghost-He .1 .02 1.4', 'cc-pvdz', 0, False),
])
def test_real_roundtrip(tmp_path, geom, basis, spin, cart):
    mf = state(geom, basis, spin, cart=cart)
    path = tmp_path/'state.47'
    nbo.write_47(path, mf, title='test', keywords='NPA NLMO')
    ref = nbo.nbo(mf)
    for mol in (None, mf.mol):
        a = nbo.read_47(path, mol)
        assert isinstance(a, Archive) and a.title == 'test' and a.keywords == 'NPA NLMO'
        assert a.mol.spin == spin and a.mol.nelectron == mf.mol.nelectron
        assert a.nuclear is None and max(a.errors.values()) < 1.e-9
        close(a.density, mf.make_rdm1())
        close(a.mo_coeff, mf.mo_coeff)
        close(a.fock, mf.get_fock(), 1.e-8)
        close(a.kinetic, mf.mol.intor_symmetric('int1e_kin'))
        close(a.dipole, mf.mol.intor_symmetric('int1e_r', comp=3))
        close(a.npa().charges, ref.npa.charges)
        close(a.npa().wiberg, ref.npa.wiberg)
        for block, expected in zip(a.nbo().orbitals, ref.orbitals, strict=True):
            close(block.occupancy[:block.nlewis], expected.occupancy[:expected.nlewis], 1.e-8)


def test_ecp_and_convention(tmp_path):
    mf = state('I .02 0 .05; H 0 .03 1.6', ecp={'I': 'def2-svp'})
    p = tmp_path/'ecp.47'
    nbo.write_47(p, mf)
    with pytest.raises(ValueError, match='ECP'):
        nbo.read_47(p)
    a = nbo.read_47(p, mf.mol)
    assert a.mol is mf.mol
    close(a.npa().charges, nbo.npa(mf).charges)
    with pytest.raises(ValueError, match='basis'):
        nbo.read_47(p, mf.mol, normalization='raw')


def put(tmp_path, s):
    p = tmp_path/'sample.47'
    p.write_text(s)
    return p


def numbers(a, mode):
    flat = np.ravel(a)
    if mode == 'FORMAT=PRECISE':
        return '\n'.join(''.join(f'{x:20.12E}' for x in flat[k:k+4])
                         for k in range(0, len(flat), 4))
    if mode == 'FORMAT':
        return '\n'.join('  '+''.join(f'{x:15.7E}' for x in flat[k:k+5])
                         for k in range(0, len(flat), 5))
    return ' , '.join(f'{x:.16E}'.replace('E', 'D') for x in flat)


@pytest.mark.parametrize('mode,tol', [('', 1.e-12), ('FORMAT', 2.e-7),
                                      ('FORMAT=PRECISE', 2.e-11)])
@pytest.mark.parametrize('upper', [True, False])
def test_contravariance_units_and_order(tmp_path, mode, tol, upper):
    # An independent full or triangular datalist. Basis functions are in
    # reverse atom order, there is no CONTRACT and DENSITY contains S D S.
    m = gto.M(atom='He 0 0 0; H 0 0 .83', basis='sto-3g', charge=1, verbose=0)
    s = m.intor_symmetric('int1e_ovlp')
    c = np.linalg.inv(np.linalg.cholesky(s)).T
    d = 2*c[:, :1] @ c[:, :1].T
    f = np.array([[-1., -.2], [-.2, -.4]])
    dip = m.intor_symmetric('int1e_r', comp=3)

    def op(a):
        a = a[..., ::-1, ::-1]
        return numbers(a[(Ellipsis,)+np.tril_indices(2)] if upper else a, mode)

    text = f""" $gennbo natoms=2 nbas=2 {'UPPER' if upper else ''} ev {mode} $end
 $nbo FILE=never_execute $end ! comment
 $coord
 gas
 2 2 0 0 0
 1 1 0 0 .83
 $end
 $basis center=2,1 label=51 1 $end
 $density
{op(s @ d @ s)}
 $end
 $overlap
{op(s)}
 $end
 $fock
{op(f*HARTREE2EV)}
 $end
 $nuclear
{op(f)}
 $end
 $dipole
{op(dip*BOHR)}
 $end
 $lcaomo
{numbers(c[::-1].T, mode)}
 $end
"""
    p = put(tmp_path, text)
    with pytest.raises(ValueError, match='CONTRACT'):
        nbo.read_47(p)
    a = nbo.read_47(p, m)
    assert a.keywords == 'FILE=never_execute' and a.normalization == 'supplied'
    close(a.file_index, [1, 0])
    for actual, expected in [(a.density, d), (a.fock, f), (a.dipole, dip),
                             (a.nuclear, f), (a.mo_coeff, c)]:
        close(actual, expected, tol)


# One combined SP contraction in the order pz, s, py, px.
SP = """ $GENNBO NATOMS=1 NBAS=4 ORTHO BODM $END
 $COORD

 2 2 0 0 0
 $END
 $BASIS CENTER=1 1 1 1 LABEL=153 1 102 151 $END
 $CONTRACT NSHELL=1 NEXP=2 NCOMP=4 NPRIM=2 NPTR=1 EXP=2 .4
 CS=.4 .67 CP=-.25 .99 $END
 $DENSITY
 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0
 $END
"""


def test_sp_ambiguous_and_radial_phase(tmp_path):
    p = put(tmp_path, SP)
    with pytest.raises(ValueError, match='ambiguous'):
        nbo.read_47(p)
    for mode in ('normalized', 'raw'):
        a = nbo.read_47(p, normalization=mode)
        close(a.file_index, [1, 3, 2, 0])
        close(a.density, np.diag([2., 0., 0., 0.]))
        b = nbo.read_47(p, a.mol)
        assert b.normalization == mode
        close(b.npa().charges, [0.])
    m = gto.M(atom='He 0 0 0', basis={'He': [[0, [2., -.4], [.4, -.67]],
                                           [1, [2., -.25], [.4, .99]]]}, verbose=0)
    a = nbo.read_47(p, m)
    close(a.phase, [-1, 1, 1, 1])


def test_spin_summed_open_shell(tmp_path):
    m = gto.M(atom='He 0 0 0', basis='sto-3g', spin=1, charge=1, verbose=0)
    p = tmp_path/'one.47'
    text = """$GENNBO NATOMS=1 NBAS=1 BODM ORTHO $END
 $COORD

 2 2 0 0 0
 $END
 $BASIS CENTER=1 LABEL=1 $END
 $DENSITY 1 $END
"""
    p.write_text(text)
    a = nbo.read_47(p, m)
    pop = a.npa()
    close(pop.charges, [1.])
    assert np.isnan(pop.spin).all() and np.isnan(pop.orbital_spin).all()
    with pytest.raises(ValueError, match='spin'):
        _ = pop.wiberg
    with pytest.raises(ValueError, match='spin'):
        a.nbo()


def test_spin_spectrum_warning_and_override(tmp_path):
    mf = state('H 0 0 0', 'sto-3g', 1)
    p = tmp_path/'h.47'
    nbo.write_47(p, mf, title='Generated by Molden2AIM')
    s = re.sub(r'\$FOCK.*?\$END', '$FOCK -0.5 -0.5 $END', p.read_text(), flags=re.S)
    p.write_text(s)
    with pytest.warns(RuntimeWarning, match='reused alpha'):
        a = nbo.read_47(p)
    close(a.fock, [[[-.5]], [[-.5]]])
    assert a.nbo(fock=None)[0].energy is None
    close(a.nbo(fock=mf.get_fock())[0].energy, nbo.nbo(mf)[0].energy)


@pytest.mark.parametrize('old,new,exc', [
    ('NATOMS=1', 'NATOMS=0', 'nonpositive'),
    ('NBAS=4', 'NBAS=5', 'CENTER'),
    ('NBAS=4', 'NBAS=4 NBAS 4', 'duplicate'),
    ('NPTR=1', 'NPTR=2', 'pointers'),
    ('NEXP=2', 'NEXP=1', 'pointers'),
    ('153 1', '150 1', 'unsupported'),
    ('153 1', '151 1', 'incomplete'),
    ('EXP=2 .4', 'EXP=2 NaN', 'nonfinite'),
    ('CP=-.25 .99', 'CP=0 0', 'zero'),
    (' 0 2 0 ', ' 0 1.48 0 ', 'integer'),
    (' 0 2 0 ', ' .1 2 0 ', 'symmetric'),
    (' 0 2 0 ', ' 0 2 ', 'DENSITY'),
    ('ORTHO', '', 'OVERLAP'),
    (' $DENSITY', ' $DENSITY 0 $END\n $DENSITY', 'duplicate'),
    (' $BASIS', ' $ORPHAN\n $BASIS', 'unterminated'),
])
def test_validation(tmp_path, old, new, exc):
    assert old in SP
    with pytest.raises(ValueError, match=exc):
        nbo.read_47(put(tmp_path, SP.replace(old, new)), normalization='normalized')


def test_unsupported(tmp_path):
    with pytest.raises(NotImplementedError, match='CUBICF'):
        nbo.read_47(put(tmp_path, SP.replace('ORTHO', 'ORTHO CUBICF')))
    with pytest.raises(ValueError, match='normalization'):
        nbo.read_47(put(tmp_path, SP), normalization='unknown')


def test_radial_reordering_and_mo_padding(tmp_path):
    p = tmp_path/'radial.47'
    mol = gto.M(atom='He 0 0 0', basis={'He': [[0, [2., 1.]], [0, [.3, -1.]]]},
                verbose=0)
    mf = scf.RHF(mol).run()
    nbo.write_47(p, mf)
    other = gto.M(atom='He 0 0 0', basis={'He': [[0, [.3, 1.]], [0, [2., 1.]]]},
                  verbose=0)
    a = nbo.read_47(p, other)
    close(a.file_index, [1, 0])
    close(a.phase, [-1, 1])
    t = np.array([[0., -1.], [1., 0.]])
    close(a.mo_coeff, t @ mf.mo_coeff)
    close(a.fock, t @ mf.get_fock() @ t.T, 1.e-8)
    close(a.density, t @ mf.make_rdm1() @ t.T)
    c = mf.mo_coeff[:, 0]
    block = re.compile(r'\$LCAOMO.*?\$END', re.S)
    text = p.read_text()
    p.write_text(block.sub(f'$LCAOMO {c[0]} {c[1]} 0 0 $END', text))
    close(nbo.read_47(p, mol).mo_coeff[:, 1], [0., 0.])
    for cols in ('0 0 0 0', f'0 0 {c[0]} {c[1]}', '1 0 1 0'):
        p.write_text(block.sub(f'$LCAOMO {cols} $END', text))
        with pytest.raises(ValueError, match='LCAOMO'):
            nbo.read_47(p, mol)


@pytest.mark.parametrize('cart,l', [(True, 5), (False, 6)])
def test_high_angular_momenta(tmp_path, cart, l):
    basis = {'He': [[0, [1., 1.]], *[[j, [.41, 1.]] for j in range(1, l+1)]]}
    mol = gto.M(atom='He 0 0 0', basis=basis, cart=cart, verbose=0)
    p = tmp_path/'angular.47'
    d = np.zeros((mol.nao, mol.nao))
    d[0, 0] = 2.
    nbo.write_47(p, mol, dm=d)
    a = nbo.read_47(p)
    assert a.mo_coeff is None and a.fock is None
    close(a.overlap, mol.intor_symmetric('int1e_ovlp'))
    close(a.density, d)
    close(a.dipole, mol.intor_symmetric('int1e_r', comp=3))


def test_molecule_and_operator_rejections(tmp_path):
    p = tmp_path/'state.47'
    mf = state('He 0 0 0', 'sto-3g')
    nbo.write_47(p, mf)
    text = p.read_text()
    for mol, msg in [
        (gto.M(atom='He 0 0 .2', basis='sto-3g'), 'coordinates'),
        (gto.M(atom='He 0 0 0', basis='cc-pvdz'), 'dimensions'),
        (gto.M(atom='H 0 0 0', basis='sto-3g', charge=-1), 'atomic numbers'),
        (gto.M(atom='He 0 0 0', basis='sto-3g', charge=1, spin=1), 'electron counts'),
    ]:
        with pytest.raises(ValueError, match=msg):
            nbo.read_47(p, mol)
    for key, value, msg in [('DENSITY', '4', 'trace'), ('OVERLAP', '1.2', 'normalized'),
                            ('KINETIC', '0', 'inconsistent'), ('FOCK', 'Inf', 'nonfinite')]:
        p.write_text(re.sub(r'\$'+key+r'.*?\$END', f'${key} {value} $END', text, flags=re.S))
        with pytest.raises(ValueError, match=msg):
            nbo.read_47(p)
    p.write_text(text.replace('$OVERLAP', '$NBO'))
    with pytest.raises(ValueError, match='duplicate'):
        nbo.read_47(p)
