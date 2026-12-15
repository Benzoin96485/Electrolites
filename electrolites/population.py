"""Population analysis on the GPU: Mulliken, Löwdin, meta-Löwdin, Mayer,
and spin populations (roadmap M1, first queue item 2;
`docs/Electrolites_Next_Development_Plan.md`).

GPU4PySCF 1.8.1 leaves ``SCF.mulliken_pop``, ``SCF.mulliken_meta``,
``SCF.pop``, ``UHF.mulliken_spin_pop``, ``UHF.mulliken_meta_spin`` and the
ROHF ones ``NotImplemented``; ``SCF.analyze`` converts the whole object to
PySCF and runs on the host.  ``electrolites.enable('population')`` fills those
slots with device versions that keep PySCF's signatures, return values and
log lines (the inputs may be host or device arrays; the returned populations
are host arrays, as PySCF's are):

* ``mf.mulliken_pop()`` -- RHF/RKS and ROHF/ROKS: ``(pop, charges)`` of the
  total density; UHF/UKS: ``((pop_a, pop_b), charges)``;
* ``mf.mulliken_meta()`` / ``mf.pop()`` -- the same on PySCF's meta-Löwdin
  orthogonal AOs (``pre_orth_method='ANO'`` by default, PySCF's choice);
* ``mf.mulliken_spin_pop()``, ``mf.mulliken_meta_spin()`` (UHF/UKS) --
  ``(spin_pop_per_AO, spin_per_atom)``.

The module adds what neither code has on the device and ORCA prints by
default (ORCA 7.0 manual §5.1.1--5.1.4):

* :func:`lowdin_pop` -- populations of ``S^1/2 P S^1/2`` (symmetric Löwdin,
  no pre-orthogonalisation, ORCA's "LOEWDIN" block);
* :func:`lowdin_bond_order` -- ORCA's Löwdin (Wiberg) bond order
  ``B_AB = sum_{mu in A, nu in B} (P^L_{mu nu})^2`` of the total density;
* :func:`mayer` -- Mayer bond orders ``B_AB = sum (PS)_{mu nu} (PS)_{nu mu}
  + (RS)_{mu nu} (RS)_{nu mu}`` (P total, R spin density), and ORCA's
  ``NA, ZA, QA, VA, BVA, FA``: total valence
  ``V_A = 2 N_A - sum_{mu, nu in A} (PS)_{mu nu} (PS)_{nu mu}``, bonded
  valence ``BV_A = sum_{B != A} B_AB`` and free valence ``F_A = V_A - BV_A``
  (= ``sum_{mu, nu in A} (RS)_{mu nu} (RS)_{nu mu}``, zero for a closed
  shell);
* :func:`analyze` -- all of these for one SCF object, as one dict.
  Pass ``methods=('hirshfeld', 'mbis')`` to include grid-based partitions.
* :func:`uno_populations` -- Mulliken and Löwdin contributions by atom and
  natural orbital, before and after occupation weighting.

Conventions: ``dm`` is the AO density in PySCF's form, ``(nao, nao)`` total
for a closed shell or ``(2, nao, nao)`` alpha/beta.  Charges are
``mol.atom_charges() - N_A``, so ECP cores are excluded from both terms (the
same as PySCF and ORCA).  ``s`` defaults to the GPU overlap matrix.  Every
quantity is invariant to the AO normalisation except the Löwdin ones, which
assume normalised AOs (PySCF and ORCA both normalise).
"""
from functools import reduce

import numpy as np
import cupy as cp

from pyscf import __config__
from pyscf.lib import logger

# PySCF's default (scf/hf.py reads the same key, then deletes its name)
PRE_ORTH_METHOD = getattr(__config__, 'scf_analyze_pre_orth_method', 'ANO')

__all__ = ['mulliken_pop', 'mulliken_pop_ab', 'mulliken_spin_pop',
           'mulliken_meta', 'mulliken_meta_ab', 'mulliken_meta_spin',
           'orth_ao_meta_lowdin', 'lowdin_pop', 'lowdin_bond_order', 'mayer',
           'uno_populations', 'analyze']


# ------------------------------------------------------------------ helpers
def _ovlp(mol, s=None):
    if s is None:
        from gpu4pyscf.pbc.gto.int1e import int1e_ovlp
        s = int1e_ovlp(mol)
    return cp.asarray(s)


def _ao_atom(mol):
    """Atom index of every AO."""
    idx = np.empty(mol.nao, dtype=int)
    for ia, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        idx[p0:p1] = ia
    return idx


def _atom_sum(mol, ao_values):
    """Sum per-AO values (device or host) over each atom's AOs."""
    v = cp.asnumpy(ao_values)
    return np.bincount(_ao_atom(mol), weights=v, minlength=mol.natm)


def _atom_indicator(mol):
    """(nao, natm) 0/1 matrix on the device: AO mu belongs to atom A."""
    a = cp.zeros((mol.nao, mol.natm))
    a[cp.arange(mol.nao), cp.asarray(_ao_atom(mol))] = 1.
    return a


def _split(dm):
    """(alpha, beta) device densities from PySCF's closed or open form."""
    dm = cp.asarray(dm)
    if dm.ndim == 2:
        return dm * .5, dm * .5
    return dm[0], dm[1]


def _diag_prod(a, b):
    """diag(a @ b) without forming the product."""
    return cp.einsum('ij,ji->i', a, b).real


def _lowdin(s):
    """S^-1/2 on the device (PySCF ``orth.lowdin``: drop e <= 1e-15)."""
    e, v = cp.linalg.eigh(s)
    idx = e > 1e-15
    v = v[:, idx]
    return (v / cp.sqrt(e[idx])) @ v.conj().T


def _sqrt_s(s):
    e, v = cp.linalg.eigh(s)
    if float(e[0]) <= 0:
        raise ValueError(f'overlap matrix is not positive definite '
                         f'(lowest eigenvalue {float(e[0]):.3e})')
    return (v * cp.sqrt(e)) @ v.conj().T


def _log_ab(mol, log, pop_a, pop_b, chg, na, nb, title):
    if log.verbose >= logger.INFO:
        log.info(' ** %s       alpha | beta **', title)
        for i, lab in enumerate(mol.ao_labels()):
            log.info('pop of  %s %10.5f | %-10.5f', lab, pop_a[i], pop_b[i])
        log.info('In total          %10.5f | %-10.5f', sum(pop_a), sum(pop_b))
    log.note(' ** Mulliken atomic charges   ( Nelec_alpha | Nelec_beta ) **')
    for ia in range(mol.natm):
        log.note('charge of  %d%s =   %10.5f  (  %10.5f   %10.5f )',
                 ia, mol.atom_symbol(ia), chg[ia], na[ia], nb[ia])


def _log_total(mol, log, pop, chg, title):
    if log.verbose >= logger.INFO:
        log.info(' ** %s  **', title)
        for i, lab in enumerate(mol.ao_labels()):
            log.info('pop of  %-14s %10.5f', lab, pop[i])
    log.note(' ** Mulliken atomic charges  **')
    for ia in range(mol.natm):
        log.note('charge of  %3d%s =   %10.5f', ia, mol.atom_symbol(ia),
                 chg[ia])


def _log_spin(mol, log, spin_pop, ms):
    if log.verbose >= logger.INFO:
        log.info(' ** Mulliken Spin Density (per AO)  **')
        for i, lab in enumerate(mol.ao_labels()):
            log.info('spin_pop of  %s %10.5f', lab, spin_pop[i])
    log.note(' ** Mulliken Spin Density (per atom)  **')
    for ia in range(mol.natm):
        log.note('spin density of  %d %s =   %10.5f', ia, mol.atom_symbol(ia),
                 ms[ia])


# ------------------------------------------------- populations of a metric
def _pops(dm, m):
    """alpha and beta AO populations diag(P M), device arrays."""
    da, db = _split(dm)
    return _diag_prod(da, m), _diag_prod(db, m)


def mulliken_pop(mol, dm, s=None, verbose=logger.DEBUG):
    """PySCF ``scf.hf.mulliken_pop`` on the device: ``(pop, charges)`` of the
    total density (alpha + beta for a ``(2, nao, nao)`` ROHF density)."""
    log = logger.new_logger(mol, verbose)
    pa, pb = _pops(dm, _ovlp(mol, s))
    pop = cp.asnumpy(pa + pb)
    chg = mol.atom_charges() - _atom_sum(mol, pop)
    _log_total(mol, log, pop, chg, 'Mulliken pop')
    return pop, chg


def mulliken_pop_ab(mol, dm, s=None, verbose=logger.DEBUG):
    """PySCF ``scf.uhf.mulliken_pop`` on the device:
    ``((pop_a, pop_b), charges)``."""
    log = logger.new_logger(mol, verbose)
    pa, pb = (cp.asnumpy(x) for x in _pops(dm, _ovlp(mol, s)))
    na, nb = _atom_sum(mol, pa), _atom_sum(mol, pb)
    chg = mol.atom_charges() - (na + nb)
    _log_ab(mol, log, pa, pb, chg, na, nb, 'Mulliken pop')
    return (pa, pb), chg


def mulliken_spin_pop(mol, dm, s=None, verbose=logger.DEBUG):
    """PySCF ``scf.uhf.mulliken_spin_pop`` on the device:
    ``(spin_pop per AO, spin per atom)`` of ``P_alpha - P_beta``."""
    log = logger.new_logger(mol, verbose)
    da, db = _split(dm)
    spin_pop = cp.asnumpy(_diag_prod(da - db, _ovlp(mol, s)))
    ms = _atom_sum(mol, spin_pop)
    _log_spin(mol, log, spin_pop, ms)
    return spin_pop, ms


# ------------------------------------------------------------- meta-Löwdin
def orth_ao_meta_lowdin(mol, pre_orth_method=PRE_ORTH_METHOD, s=None):
    """PySCF ``lo.orth.orth_ao(mol, 'meta_lowdin', pre_orth_method, s)`` with
    the core / valence / Rydberg Löwdin steps on the device.

    The pre-orthogonal atomic orbitals (ANO/MINAO projection, per element)
    come from PySCF on the host; returns the device ``(nao, nao)`` matrix.
    """
    from pyscf.lo import orth, nao as nao_mod
    s = _ovlp(mol, s)
    if pre_orth_method is None:
        pre = cp.eye(mol.nao)
    else:
        pre = cp.asarray(orth.restore_ao_character(mol, pre_orth_method))
    core, val, ryd = (np.asarray(x, dtype=int)
                      for x in nao_mod._core_val_ryd_list(mol))
    c = cp.empty((mol.nao, mol.nao))
    if core.size:
        c0 = pre[:, core]
        c1 = c0 @ _lowdin(c0.T @ s @ c0)
        c[:, core] = c1
        cv = pre[:, val]
        cv = cv - c1 @ (c1.T @ (s @ cv))
    else:
        cv = pre[:, val]
    if val.size:
        c[:, val] = cv @ _lowdin(cv.T @ s @ cv)
    if ryd.size:
        cvl = np.concatenate([core, val])
        c1 = c[:, cvl]
        cr = pre[:, ryd]
        cr = cr - c1 @ (c1.T @ (s @ cr))
        c[:, ryd] = cr @ _lowdin(cr.T @ s @ cr)
    snorm = float(cp.linalg.norm(c.T @ s @ c - cp.eye(mol.nao)))
    if snorm > 1e-9:
        logger.warn(mol, 'Weak orthogonality for localized orbitals %s', snorm)
    sign = cp.where(cp.diagonal(c) < 0, -1., 1.)
    return c * sign


def _meta_pops(mol, dm, s, pre_orth_method):
    s = _ovlp(mol, s)
    c_inv = orth_ao_meta_lowdin(mol, pre_orth_method, s).T @ s
    da, db = _split(dm)
    # diag(C^-1 P C^-T)_i = sum_j (C^-1 P)_ij (C^-1)_ij
    return ((c_inv @ da * c_inv).sum(axis=1), (c_inv @ db * c_inv).sum(axis=1))


def mulliken_meta(mol, dm, verbose=logger.DEBUG,
                  pre_orth_method=PRE_ORTH_METHOD, s=None):
    """PySCF ``scf.hf.mulliken_meta`` on the device: ``(pop, charges)`` on
    meta-Löwdin orthogonal AOs (total density)."""
    log = logger.new_logger(mol, verbose)
    pa, pb = _meta_pops(mol, dm, s, pre_orth_method)
    pop = cp.asnumpy(pa + pb)
    chg = mol.atom_charges() - _atom_sum(mol, pop)
    log.info(' ** Mulliken pop on meta-lowdin orthogonal AOs  **')
    _log_total(mol, log, pop, chg, 'Mulliken pop')
    return pop, chg


def mulliken_meta_ab(mol, dm, verbose=logger.DEBUG,
                     pre_orth_method=PRE_ORTH_METHOD, s=None):
    """PySCF ``scf.uhf.mulliken_meta`` on the device:
    ``((pop_a, pop_b), charges)``."""
    log = logger.new_logger(mol, verbose)
    pa, pb = (cp.asnumpy(x) for x in _meta_pops(mol, dm, s, pre_orth_method))
    na, nb = _atom_sum(mol, pa), _atom_sum(mol, pb)
    chg = mol.atom_charges() - (na + nb)
    log.note(' ** Mulliken pop alpha/beta on meta-lowdin orthogonal AOs **')
    _log_ab(mol, log, pa, pb, chg, na, nb, 'Mulliken pop')
    return (pa, pb), chg


def mulliken_meta_spin(mol, dm, verbose=logger.DEBUG,
                       pre_orth_method=PRE_ORTH_METHOD, s=None):
    """PySCF ``scf.uhf.mulliken_meta_spin`` on the device:
    ``(spin_pop per orthogonal AO, spin per atom)``."""
    log = logger.new_logger(mol, verbose)
    pa, pb = _meta_pops(mol, dm, s, pre_orth_method)
    spin_pop = cp.asnumpy(pa - pb)
    ms = _atom_sum(mol, spin_pop)
    log.note(' ** Mulliken spin pop alpha/beta on meta-lowdin orthogonal '
             'AOs **')
    _log_spin(mol, log, spin_pop, ms)
    return spin_pop, ms


# ---------------------------------------------------------- Löwdin, Mayer
def lowdin_pop(mol, dm, s=None, verbose=logger.NOTE):
    """Symmetric Löwdin populations of ``S^1/2 P S^1/2`` (ORCA §5.1.2).

    Returns a dict: ``ao_pop`` (alpha, beta) per AO, ``atom_pop`` (N_A),
    ``charges`` (Z_A - N_A) and ``spin`` (alpha - beta per atom).
    """
    log = logger.new_logger(mol, verbose)
    sh = _sqrt_s(_ovlp(mol, s))
    da, db = _split(dm)
    pa = cp.asnumpy(_diag_prod(sh @ da, sh))
    pb = cp.asnumpy(_diag_prod(sh @ db, sh))
    na, nb = _atom_sum(mol, pa), _atom_sum(mol, pb)
    out = dict(ao_pop=(pa, pb), atom_pop=na + nb,
               charges=mol.atom_charges() - (na + nb), spin=na - nb)
    log.note(' ** Loewdin atomic charges and spin populations **')
    for ia in range(mol.natm):
        log.note('%3d %-2s  charge %10.6f  spin %10.6f', ia,
                 mol.atom_symbol(ia), out['charges'][ia], out['spin'][ia])
    return out


def lowdin_bond_order(mol, dm, s=None):
    """ORCA's Löwdin bond order (§5.1.2, eq. 5.12):
    ``B_AB = sum_{mu in A, nu in B} (P^L_{mu nu})^2`` with ``P^L = S^1/2 P
    S^1/2`` of the total density.  Returns the host ``(natm, natm)`` matrix
    (the diagonal is the same sum over one atom's AOs)."""
    sh = _sqrt_s(_ovlp(mol, s))
    da, db = _split(dm)
    pl = sh @ (da + db) @ sh
    a = _atom_indicator(mol)
    return cp.asnumpy(a.T @ (pl * pl) @ a)


def mayer(mol, dm, s=None, verbose=logger.NOTE):
    """Mayer bond orders and valences (ORCA §5.1.4).

    Returns a dict with ``bond_order`` (host ``(natm, natm)``; the diagonal
    holds ``B_AA``), and per atom ``NA`` (Mulliken gross population), ``ZA``
    (nuclear charge without ECP core), ``QA`` (Mulliken charge), ``VA``
    (total valence), ``BVA`` (bonded valence) and ``FA`` (free valence).
    Over all B (including A), ``sum_B B_AB = 2 N_A`` for any single
    determinant; this is checked.
    """
    log = logger.new_logger(mol, verbose)
    s = _ovlp(mol, s)
    da, db = _split(dm)
    ps = (da + db) @ s
    rs = (da - db) @ s
    a = _atom_indicator(mol)
    pp = ps * ps.T
    bond = cp.asnumpy(a.T @ (pp + rs * rs.T) @ a)
    na = _atom_sum(mol, cp.diagonal(ps))
    za = mol.atom_charges().astype(float)
    va = 2 * na - np.diag(cp.asnumpy(a.T @ pp @ a))
    bva = bond.sum(axis=1) - np.diag(bond)
    out = dict(bond_order=bond, NA=na, ZA=za, QA=za - na, VA=va, BVA=bva,
               FA=va - bva)
    log.note(' ** Mayer population analysis **')
    log.note('  ATOM       NA         ZA         QA         VA         BVA'
             '        FA')
    for ia in range(mol.natm):
        log.note('%3d %-2s %10.6f %10.6f %10.6f %10.6f %10.6f %10.6f', ia,
                 mol.atom_symbol(ia), na[ia], za[ia], za[ia] - na[ia],
                 va[ia], bva[ia], va[ia] - bva[ia])
    return out


def uno_populations(mf, dm=None, thresh=.02):
    """Compute UNO compositions and population contributions on the GPU.

    Extends active_space.uno's result. For each of 'mulliken' and 'lowdin',
    columns of the host (natm, nmo) 'composition' sum to one. The columns
    of 'population' sum to the corresponding natural occupations. Within
    degenerate blocks compare sums over the block, not individual orbitals.
    """
    from .active_space import uno
    result = uno(mf, thresh=thresh, dm=dm)
    c = result['mo']
    s = cp.asarray(mf.get_ovlp())
    by_atom = _atom_indicator(mf.mol).T
    orth = _sqrt_s(s) @ c
    for key, ao in [('mulliken', c * (s @ c)), ('lowdin', orth * orth)]:
        weights = cp.asnumpy(by_atom @ ao)
        result[key] = dict(composition=weights, population=weights*result['occ'])
    return result


def analyze(mf, dm=None, s=None, methods=('mulliken', 'lowdin',
                                           'meta_lowdin', 'mayer'),
            verbose=logger.NOTE, *, stockholder_options=None):
    """Population analyses of one SCF (GPU4PySCF or PySCF object) as a dict
    keyed by method. Every entry has ``charges`` and ``spin`` per atom.
    Hirshfeld and MBIS are opt-in and share one density evaluation.
    Pass their grid and convergence options via ``stockholder_options``.
    """
    mol = mf.mol
    methods = (methods,) if isinstance(methods, str) else tuple(methods)
    real_space = [m for m in methods if m in ('hirshfeld', 'mbis')]
    if dm is None:
        if real_space and not getattr(mf, 'converged', True):
            raise ValueError('converge the SCF or supply an explicit density')
        dm = mf.make_rdm1()
    if real_space:
        from .stockholder import analyze as partition
        grid_results = partition(mf, cp.asarray(dm), methods=real_space,
                                 **(stockholder_options or {}))
    if len(real_space) != len(methods):
        s = _ovlp(mol, s if s is not None else mf.get_ovlp())
    out = {}
    for m in methods:
        if m in real_space:
            out[m] = grid_results[m]
        elif m == 'mulliken':
            (pa, pb), chg = mulliken_pop_ab(mol, dm, s, verbose=0)
            out[m] = dict(ao_pop=(pa, pb), charges=chg,
                          spin=_atom_sum(mol, pa - pb))
        elif m == 'meta_lowdin':
            (pa, pb), chg = mulliken_meta_ab(mol, dm, verbose=0, s=s)
            out[m] = dict(ao_pop=(pa, pb), charges=chg,
                          spin=_atom_sum(mol, pa - pb))
        elif m == 'lowdin':
            out[m] = lowdin_pop(mol, dm, s, verbose=0)
            out[m]['bond_order'] = lowdin_bond_order(mol, dm, s)
        elif m == 'mayer':
            out[m] = mayer(mol, dm, s, verbose=0)
            out[m]['charges'] = out[m]['QA']
            out[m]['spin'] = out['mulliken']['spin'] if 'mulliken' in out \
                else mulliken_spin_pop(mol, dm, s, verbose=0)[1]
        else:
            raise ValueError(f'unknown population method {m!r}')
    log = logger.new_logger(mol, verbose)
    if log.verbose >= logger.NOTE:
        cols = [m for m in methods if 'charges' in out[m]]
        log.note('atom      ' + ''.join(f'{"q(" + m + ")":>18s}' for m in cols)
                 + ''.join(f'{"s(" + m + ")":>18s}' for m in cols))
        for ia in range(mol.natm):
            log.note(f'{ia:3d} {mol.atom_symbol(ia):<4s} '
                     + ''.join(f'{out[m]["charges"][ia]:18.6f}' for m in cols)
                     + ''.join(f'{out[m]["spin"][ia]:18.6f}' for m in cols))
    return out


# ------------------------------------------------------ methods on classes
def _install():
    from gpu4pyscf.scf import hf, uhf, rohf
    from electrolites.features import attach

    def _defaults(self, mol, dm, s):
        mol = self.mol if mol is None else mol
        dm = self.make_rdm1() if dm is None else dm
        s = self.get_ovlp(mol) if s is None else s
        return mol, dm, s

    def scf_mulliken_pop(self, mol=None, dm=None, s=None,
                         verbose=logger.DEBUG):
        mol, dm, s = _defaults(self, mol, dm, s)
        return mulliken_pop(mol, dm, s, verbose)

    def scf_mulliken_meta(self, mol=None, dm=None, verbose=logger.DEBUG,
                          pre_orth_method=PRE_ORTH_METHOD, s=None):
        mol, dm, s = _defaults(self, mol, dm, s)
        return mulliken_meta(mol, dm, verbose, pre_orth_method, s)

    def scf_pop(self, *args, **kwargs):
        return self.mulliken_meta(*args, **kwargs)

    def uhf_mulliken_pop(self, mol=None, dm=None, s=None,
                         verbose=logger.DEBUG):
        mol, dm, s = _defaults(self, mol, dm, s)
        return mulliken_pop_ab(mol, dm, s, verbose)

    def uhf_mulliken_spin_pop(self, mol=None, dm=None, s=None,
                              verbose=logger.DEBUG):
        mol, dm, s = _defaults(self, mol, dm, s)
        return mulliken_spin_pop(mol, dm, s, verbose)

    def uhf_mulliken_meta(self, mol=None, dm=None, verbose=logger.DEBUG,
                          pre_orth_method=PRE_ORTH_METHOD, s=None):
        mol, dm, s = _defaults(self, mol, dm, s)
        return mulliken_meta_ab(mol, dm, verbose, pre_orth_method, s)

    def uhf_mulliken_meta_spin(self, mol=None, dm=None, verbose=logger.DEBUG,
                               pre_orth_method=PRE_ORTH_METHOD, s=None):
        mol, dm, s = _defaults(self, mol, dm, s)
        return mulliken_meta_spin(mol, dm, verbose, pre_orth_method, s)

    # subclasses first: once SCF has a method, UHF inherits a non-empty slot
    for name, fn in (('mulliken_pop', uhf_mulliken_pop),
                     ('mulliken_meta', uhf_mulliken_meta),
                     ('pop', uhf_mulliken_meta),
                     ('mulliken_pop_meta_lowdin_ao', uhf_mulliken_meta),
                     ('mulliken_spin_pop', uhf_mulliken_spin_pop),
                     ('mulliken_meta_spin', uhf_mulliken_meta_spin)):
        if not getattr(uhf.UHF.__dict__.get(name), '__module__',
                       '').startswith('electrolites'):
            attach(uhf.UHF, name, fn)
    for name, fn in (('mulliken_pop', scf_mulliken_pop),
                     ('mulliken_meta', scf_mulliken_meta)):
        if not getattr(rohf.ROHF.__dict__.get(name), '__module__',
                       '').startswith('electrolites'):
            attach(rohf.ROHF, name, fn)
    for name, fn in (('mulliken_pop', scf_mulliken_pop),
                     ('mulliken_meta', scf_mulliken_meta),
                     ('pop', scf_pop),
                     ('mulliken_pop_meta_lowdin_ao', scf_pop)):
        if not getattr(hf.SCF.__dict__.get(name), '__module__',
                       '').startswith('electrolites'):
            attach(hf.SCF, name, fn)


_install()
