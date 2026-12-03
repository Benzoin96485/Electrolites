"""Active spaces that stay the same from point to point and state to state.

AVAS (Sayfutyarova et al., JCTC 13, 4063 (2017)) picks the occupied and the
virtual orbitals whose projection on a set of minimal-basis AOs (the metal d
shell) exceeds a threshold.  How many pass depends on the geometry and on the
mean field: on Mn(CO)5Br/def2-TZVP the Mn 3d projection at threshold 0.2
gives CAS(8,6) on the triplet ROHF at the triplet minimum and at the MECP,
CAS(10,7) on the singlet RHF at the singlet minimum and CAS(8,7) on a
triplet ROHF there, so a refinement that ran AVAS at each point compared
energies of different active spaces.

:func:`avas` here is the same projection (PySCF's ``mcscf.avas``: the doubly
occupied and the virtual block diagonalised separately) with the choice
made either by the threshold or by a fixed count: the ``n_occ`` occupied and
``n_vir`` virtual eigenvectors of largest weight.  Singly occupied orbitals
are always active (PySCF's ``openshell_option=3``): with option 2 the
top eigenvectors of the whole occupied block of Mn(CO)5Br's triplet ROHF
leave 18 % of a singly occupied orbital in the "doubly occupied" core.  Fix the counts once, at a
reference point, and every point and both spin states get the same
(nelecas, ncas) built from the same AO character.  The weights of the last
orbital taken and the first left out are returned, so a cut through a
near-degeneracy (where which orbital is active is arbitrary) can be flagged.
"""
import numpy as np
import scipy.linalg

from pyscf import gto


def _projector(mol, mo, labels, minao='minao'):
    pmol = mol.copy()
    pmol.atom = mol._atom
    pmol.unit = 'B'
    pmol.symmetry = False
    pmol.basis = minao
    pmol.build(False, False)
    idx = pmol.search_ao_label(labels)
    if len(idx) == 0:
        raise ValueError(f'AVAS: no {minao} AO matches {labels}')
    s2 = pmol.intor_symmetric('int1e_ovlp')[idx][:, idx]
    s21 = gto.intor_cross('int1e_ovlp', pmol, mol)[idx] @ mo
    return s21.T @ scipy.linalg.solve(s2, s21, assume_a='pos')


def avas(mol, mo, occ, labels, threshold=None, n_occ=None, n_vir=None,
         minao='minao'):
    """AVAS on orbitals ``mo`` with occupations ``occ`` (2, 1, 0; RHF or
    ROHF, any order).  Either ``threshold`` or the counts ``n_occ`` (active
    occupied orbitals, the singly occupied ones -- always active --
    included) and ``n_vir``.  Returns a dict: ncas, nelecas, ncore, n_occ, n_vir, mo
    (core | active | virtual), w_occ, w_vir (descending weights of the
    occupied and virtual blocks) and margin = the smaller of the two gaps
    w[n-1] - w[n] at the cuts (0 if a block's cut is at its end)."""
    mo, occ = np.asarray(mo), np.asarray(occ)
    d = np.nonzero(occ == 2)[0]
    so = np.nonzero(occ == 1)[0]
    v = np.nonzero(occ == 0)[0]
    nsocc = len(so)
    sa = _projector(mol, mo[:, np.concatenate([d, v])], labels, minao)
    nd = len(d)
    wo, uo = np.linalg.eigh(sa[:nd, :nd])
    wv, uv = np.linalg.eigh(sa[nd:, nd:])
    wo, uo = wo[::-1], uo[:, ::-1]
    wv, uv = wv[::-1], uv[:, ::-1]
    if threshold is not None:
        if n_occ is not None or n_vir is not None:
            raise ValueError('AVAS: a threshold or counts, not both')
        n_occ = nsocc + int((wo >= threshold).sum())
        n_vir = int((wv >= threshold).sum())
    elif n_occ is None or n_vir is None:
        raise ValueError('AVAS: give threshold or n_occ and n_vir')
    n_occ, n_vir = int(n_occ), int(n_vir)
    nda = n_occ - nsocc
    if not 0 <= nda <= nd or not 0 <= n_vir <= len(v):
        raise ValueError(f'AVAS: {n_occ} occupied / {n_vir} virtual active orbitals '
                         f'do not fit {nd} doubly + {nsocc} singly occupied / '
                         f'{len(v)} virtual')
    co = mo[:, d] @ uo
    cv = mo[:, v] @ uv
    core = co[:, nda:]
    ncore = core.shape[1]
    nelecas = 2 * nda + nsocc
    out = np.hstack([core, co[:, :nda], mo[:, so], cv[:, :n_vir], cv[:, n_vir:]])

    def gap(w, n):
        return float(w[n - 1] - w[n]) if 0 < n < len(w) else float('inf')
    margin = min(gap(wo, nda), gap(wv, n_vir))
    return dict(ncas=n_occ + n_vir, nelecas=nelecas, ncore=ncore, n_occ=n_occ,
                n_vir=n_vir, mo=out, w_occ=wo, w_vir=wv,
                margin=0.0 if margin == float('inf') else margin)


def counts_for(nelecas, ncas, nsocc):
    """(n_occ, n_vir) that give (nelecas, ncas) on a mean field with
    ``nsocc`` singly occupied orbitals."""
    if (nelecas - nsocc) % 2 or nelecas < nsocc:
        raise ValueError(f'CAS({nelecas},{ncas}) does not hold {nsocc} unpaired electrons')
    n_occ = (nelecas - nsocc) // 2 + nsocc
    n_vir = ncas - n_occ
    if n_vir < 0:
        raise ValueError(f'CAS({nelecas},{ncas}): too few orbitals')
    return n_occ, n_vir


def active_report(mol, mo_act, labels, dm1_act=None, minao='minao'):
    """Per active (natural) orbital: the weight on ``labels`` and, given the
    active 1-RDM, the natural occupation.  Returns (occupations or None,
    weights), natural orbitals first if ``dm1_act`` is given."""
    if dm1_act is not None:
        n, u = np.linalg.eigh(np.asarray(dm1_act))
        n, u = n[::-1], u[:, ::-1]
        mo_act = mo_act @ u
    else:
        n = None
    w = np.diag(_projector(mol, mo_act, labels, minao)).copy()
    return n, w
