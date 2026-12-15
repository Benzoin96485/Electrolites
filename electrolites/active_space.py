"""Reference orbitals and active spaces on the GPU: UNO, UCO, QRO, AVAS and
orbital tracking (roadmap M1, first queue item 3).

Public versions of what the ISC (``isc.active``, ``isc.soc``) and open-shell
DLPNO (``dlpno.ref_uhf.qro``) code paths already used internally, working on
GPU4PySCF (or PySCF) mean fields with the matrix work on the device:

* :func:`uno` -- UHF natural orbitals (Pulay and Hamilton, JCP 88, 4926):
  eigenvectors of ``S^1/2 (P_a + P_b) S^1/2``, occupations in descending
  order, and the UNO active space ``thresh < n < 2 - thresh``;
* :func:`uco` -- UHF corresponding orbitals (Amos and Hall, Proc. R. Soc. A
  263, 483): the SVD ``C_a,occ^T S C_b,occ = U diag(sigma) V^T`` pairs every
  beta orbital with an alpha one; ``sigma`` near 1 is a closed pair, the
  smaller ones are spin-polarised (in a broken-symmetry state, the magnetic
  pairs) and the ``N_a - N_b`` unpaired alpha orbitals are the SOMOs.  Also
  returns ``<S^2> = S_z(S_z+1) + N_b - sum sigma^2``;
* :func:`qro` -- quasi-restricted orbitals (Neese, JACS 128, 10213):
  natural orbitals of the total density sorted into doubly, singly and
  unoccupied blocks by the electron count, each block canonicalised with the
  spin-averaged Fock matrix; returns orbital energies and occupations 2/1/0,
  so the result is an ROHF-like reference;
* :func:`avas` -- AVAS (Sayfutyarova et al., JCTC 13, 4063) with the
  singly occupied orbitals always active (PySCF's ``openshell_option=3``)
  and either a threshold or fixed counts (``isc.active.avas``).  RHF/ROHF
  orbitals are used as they are; a UHF is first turned into QROs (PySCF's
  AVAS takes the alpha orbitals of a UHF only).  Reports the projection
  weights on both sides of the cut in each block (``boundary``) and the
  ``margin`` (the smaller gap at the cuts), so a cut through a near
  degeneracy shows;
* :func:`subspace_overlap`, :func:`match_orbitals`, :func:`track` --
  orbital tracking across geometries and references: the singular values of
  ``C_1^T S_12 C_2`` (cosines of the principal angles between two orbital
  subspaces, with ``S_12`` the cross overlap of two molecules), the
  maximum-overlap assignment of individual orbitals, and the core / active
  / virtual blocks of two active-space results compared together.

* :func:`dmet_cas`, :func:`apc` -- impurity/bath and ranked-orbital
  selection with the same core | active | virtual layout. Both preserve
  the input array backend. See ``electrolites.active_select``.
"""
import numpy as np
import cupy as cp
import scipy.optimize

from pyscf import gto
from pyscf.lib import logger

from .active_select import apc, dmet_cas

__all__ = ['uno', 'uco', 'qro', 'avas', 'cross_overlap', 'subspace_overlap',
           'match_orbitals', 'track', 'dmet_cas', 'apc']


def _dev(x):
    return cp.asarray(x)


def _uhf_parts(mf):
    mo = _dev(mf.mo_coeff)
    occ = _dev(mf.mo_occ)
    if mo.ndim != 3:
        raise ValueError('a UHF/UKS mean field is required')
    return mo, occ


def _sqrt_and_inv_sqrt(s):
    e, v = cp.linalg.eigh(s)
    return (v * cp.sqrt(e)) @ v.T, (v / cp.sqrt(e)) @ v.T


# --------------------------------------------------------------------- UNO
def uno(mf, thresh=0.02, dm=None):
    """UHF natural orbitals of ``mf`` (or of the AO density ``dm``).

    Returns a dict: ``occ`` (host, descending), ``mo`` (device, ``C^T S C =
    1``) and the UNO active space ``ncore``, ``ncas``, ``nelecas`` from the
    occupations between ``thresh`` and ``2 - thresh``.
    """
    s = _dev(mf.get_ovlp())
    p = _dev(mf.make_rdm1() if dm is None else dm)
    if p.ndim == 3:
        p = p[0] + p[1]
    sh, shi = _sqrt_and_inv_sqrt(s)
    n, v = cp.linalg.eigh(sh @ p @ sh)
    n, v = n[::-1], v[:, ::-1]
    occ = cp.asnumpy(n)
    core = occ >= 2. - thresh
    act = (occ > thresh) & ~core
    ncore, ncas = int(core.sum()), int(act.sum())
    return dict(occ=occ, mo=shi @ v, ncore=ncore, ncas=ncas,
                nelecas=int(round(mf.mol.nelectron)) - 2 * ncore)


# --------------------------------------------------------------------- UCO
def uco(mf, pair_thresh=0.99):
    """UHF corresponding orbitals.

    Returns a dict: ``sigma`` (host, the ``N_b`` alpha-beta overlaps in
    descending order), ``mo_a`` / ``mo_b`` (device: the paired occupied alpha
    and beta orbitals first, column ``i`` of each overlapping by
    ``sigma[i]``, then -- for alpha -- the ``N_a - N_b`` unpaired orbitals),
    ``n_polarised`` (pairs with ``sigma < pair_thresh``), and ``s2`` /
    ``s2_exact`` (the UHF ``<S^2>`` from the overlaps, and ``S(S+1)``).
    """
    mo, occ = _uhf_parts(mf)
    s = _dev(mf.get_ovlp())
    ca = mo[0][:, occ[0] > 0]
    cb = mo[1][:, occ[1] > 0]
    na, nb = ca.shape[1], cb.shape[1]
    if na < nb:
        raise ValueError('UCO: expects N_alpha >= N_beta')
    t = ca.T @ s @ cb                                  # (na, nb)
    u, sig, vh = cp.linalg.svd(t, full_matrices=True)
    mo_a = ca @ u                                      # paired first
    mo_b = cb @ vh.T
    sig = cp.asnumpy(sig)
    sz = .5 * (na - nb)
    s2 = sz * (sz + 1) + nb - float((sig**2).sum())
    return dict(sigma=sig, mo_a=mo_a, mo_b=mo_b, n_paired=nb,
                n_unpaired=na - nb,
                n_polarised=int((sig < pair_thresh).sum()), s2=s2,
                s2_exact=sz * (sz + 1))


# --------------------------------------------------------------------- QRO
def qro(mf):
    """Quasi-restricted orbitals of a UHF/UKS ``mf``.

    Returns a dict: ``mo`` (device; doubly, singly, then unoccupied, each
    block canonical for the spin-averaged Fock matrix), ``mo_energy`` (host,
    the eigenvalues of that matrix in each block), ``mo_occ`` (host, 2/1/0),
    ``nd``, ``ns`` and ``noon`` (the natural occupations).
    """
    mol = mf.mol
    s = _dev(mf.get_ovlp())
    dm = _dev(mf.make_rdm1())
    sh, shi = _sqrt_and_inv_sqrt(s)
    n, v = cp.linalg.eigh(sh @ (dm[0] + dm[1]) @ sh)
    n, v = n[::-1], v[:, ::-1]
    c = shi @ v
    na, nb = mol.nelec
    nd, ns = nb, na - nb
    f = _dev(mf.get_fock(dm=dm))
    fav = .5 * (f[0] + f[1])
    blocks, energies = [], []
    for sl in (slice(0, nd), slice(nd, nd + ns), slice(nd + ns, c.shape[1])):
        cb = c[:, sl]
        e, r = cp.linalg.eigh(cb.T @ fav @ cb)
        blocks.append(cb @ r)
        energies.append(e)
    occ = np.zeros(c.shape[1])
    occ[:nd] = 2
    occ[nd:nd + ns] = 1
    return dict(mo=cp.hstack(blocks), mo_energy=cp.asnumpy(cp.hstack(energies)),
                mo_occ=occ, nd=nd, ns=ns, noon=cp.asnumpy(n))


# -------------------------------------------------------------------- AVAS
def _restricted_orbitals(mf, reference):
    """(mo, occ 2/1/0, label) for AVAS: RHF/ROHF as is, UHF -> QRO/UNO."""
    mo = _dev(mf.mo_coeff)
    if mo.ndim == 2:
        return cp.asnumpy(mo), np.asarray(cp.asnumpy(_dev(mf.mo_occ))), 'mf'
    if reference == 'qro':
        q = qro(mf)
        return cp.asnumpy(q['mo']), q['mo_occ'], 'qro'
    if reference == 'uno':
        u = uno(mf)
        na, nb = mf.mol.nelec
        occ = np.zeros(len(u['occ']))
        occ[:nb] = 2
        occ[nb:na] = 1
        return cp.asnumpy(u['mo']), occ, 'uno'
    raise ValueError(f"reference must be 'qro' or 'uno', not {reference!r}")


def avas(mf, aolabels, threshold=None, n_occ=None, n_vir=None,
         minao='minao', reference='qro', verbose=None):
    """AVAS active space of ``mf`` on the AO labels ``aolabels`` (e.g.
    ``['Fe 3d']``), by ``threshold`` or by the counts ``n_occ`` (active
    occupied orbitals, the SOMOs included) and ``n_vir``.

    Returns the ``isc.active.avas`` dict (``ncas``, ``nelecas``, ``ncore``,
    ``mo`` as core | active | virtual, ``w_occ``, ``w_vir``, ``margin``) with
    ``mo`` on the device, plus ``boundary`` -- for each block the weight of
    the last orbital taken and of the first one left out -- ``w_somo`` (the
    SOMOs' projection weights, which do not decide anything since SOMOs are
    always active) and ``reference`` ('mf', 'qro' or 'uno').
    """
    from electrolites.isc.active import avas as _avas, _projector
    if isinstance(aolabels, str):
        aolabels = [aolabels]
    mol = mf.mol
    mo, occ, ref = _restricted_orbitals(mf, reference)
    if threshold is None and (n_occ is None or n_vir is None):
        threshold = 0.2
    out = _avas(mol, mo, occ, aolabels, threshold=threshold, n_occ=n_occ,
                n_vir=n_vir, minao=minao)
    nsocc = int((occ == 1).sum())
    nda = out['n_occ'] - nsocc

    def cut(w, n):
        return (float(w[n - 1]) if n > 0 else None,
                float(w[n]) if n < len(w) else None)
    out['boundary'] = dict(occ=cut(out['w_occ'], nda),
                           vir=cut(out['w_vir'], out['n_vir']))
    so = np.nonzero(occ == 1)[0]
    out['w_somo'] = (np.diag(_projector(mol, mo[:, so], aolabels, minao))
                     if so.size else np.zeros(0))
    out['reference'] = ref
    out['mo'] = _dev(out['mo'])
    log = logger.new_logger(mf, verbose)
    log.info('AVAS (%s orbitals, %s): CAS(%d,%d), core %d; occupied cut '
             '%s, virtual cut %s, margin %.3g', ref, aolabels, out['nelecas'],
             out['ncas'], out['ncore'], out['boundary']['occ'],
             out['boundary']['vir'], out['margin'])
    return out


# ---------------------------------------------------------------- tracking
def cross_overlap(mol1, mol2=None):
    """AO overlap ``<mol1|mol2>`` (device); ``mol2=None`` is ``mol1``'s own
    overlap.  Two geometries of one molecule give the overlap of the AOs
    displaced with their atoms."""
    if mol2 is None:
        return _dev(mol1.intor_symmetric('int1e_ovlp'))
    return _dev(gto.intor_cross('int1e_ovlp', mol1, mol2))


def subspace_overlap(c1, c2, s12):
    """Singular values (descending, host) of ``c1^T s12 c2``: the cosines of
    the principal angles between the spans of ``c1`` and ``c2``.  All ones
    when the subspaces coincide; ``1 - min`` measures the largest leak."""
    m = _dev(c1).T @ _dev(s12) @ _dev(c2)
    return cp.asnumpy(cp.linalg.svd(m, compute_uv=False))


def match_orbitals(c_ref, c_new, s12):
    """Maximum-overlap assignment of the columns of ``c_new`` to those of
    ``c_ref`` (Hungarian algorithm on ``|c_ref^T s12 c_new|^2``).

    Returns ``(perm, overlaps)``: ``c_new[:, perm[i]]`` is the orbital that
    continues ``c_ref[:, i]``, with signed overlap ``overlaps[i]``."""
    o = cp.asnumpy(_dev(c_ref).T @ _dev(s12) @ _dev(c_new))
    rows, cols = scipy.optimize.linear_sum_assignment(-(o**2))
    perm = np.empty(o.shape[0], dtype=int)
    perm[rows] = cols
    return perm, o[rows, cols][np.argsort(rows)]


def _blocks(res):
    mo = _dev(res['mo'])
    nc, na = res['ncore'], res['ncas']
    return dict(core=mo[:, :nc], active=mo[:, nc:nc + na],
                virtual=mo[:, nc + na:])


def track(res_ref, res_new, mol_ref, mol_new=None):
    """Compare two active-space results (``avas`` dicts, or any dict with
    ``mo``, ``ncore``, ``ncas``) at two geometries or for two references.

    Returns per block the singular values of the cross overlap
    (``core``, ``active``, ``virtual``), ``min_active`` (the smallest active
    cosine: 1 when the active space is the same span), ``same_size`` and the
    maximum-overlap matching of the active orbitals (``active_perm``,
    ``active_overlap``)."""
    s12 = cross_overlap(mol_ref, mol_new)
    a, b = _blocks(res_ref), _blocks(res_new)
    out = {}
    for k in ('core', 'active', 'virtual'):
        if a[k].shape[1] and b[k].shape[1]:
            out[k] = subspace_overlap(a[k], b[k], s12)
        else:
            out[k] = np.zeros(0)
    out['same_size'] = (res_ref['ncas'] == res_new['ncas']
                        and res_ref['ncore'] == res_new['ncore'])
    out['min_active'] = float(out['active'].min()) if out['active'].size \
        else 0.
    if a['active'].shape[1] == b['active'].shape[1]:
        out['active_perm'], out['active_overlap'] = match_orbitals(
            a['active'], b['active'], s12)
    return out
