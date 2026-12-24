"""ΔSCF excited states with MOM / IMOM on the GPU, and state tracking
(roadmap M1, first queue item 6).

A ΔSCF state is an SCF solution with a non-aufbau occupation.  Starting from
converged ground-state orbitals, the occupation is changed (an electron moved
from orbital ``i`` to orbital ``a``) and the SCF is iterated.  Each cycle
picks its occupied orbitals by overlap rather than by orbital energy, which
keeps the iterations from falling back to the ground state (variational
collapse):

* ``'imom'`` -- initial maximum overlap method (Barca, Gilbert and Gill,
  JCTC 14, 1501 (2018)): the reference is always the initial (guess)
  occupied orbitals.  This is the default here, in ORCA
  (``KeepInitialRef true``) and in PySCF's ``scf.addons.mom_occ``;
* ``'mom'`` -- maximum overlap method (Gilbert, Besley and Gill, JPCA 112,
  13164 (2008)): the reference is the previous cycle's occupied orbitals.

For each spin channel, the new orbital ``j`` gets the score
``p_j = sum_i (C_ref,i^T S C_j)^2``, its projection onto the reference
occupied space (``metric='projection'``, ORCA's ``PMOM``).  The
``metric='sum'`` choice uses Gilbert's original ``p_j = sum_i C_ref,i^T S
C_j``.  The ``n_sigma`` highest-scoring orbitals are occupied.  The SCF is
GPU4PySCF's own (DIIS, damping, level shift), so energies, densities and
analytic nuclear gradients (Hellmann-Feynman, the SCF gradient code with
``mo_occ``) of the converged state come from the usual code paths.

References: UHF/UKS for any single or multiple excitation and ionisation
(``excitations=[(spin, i, a)]``, ``spin`` 0/'a' or 1/'b').  RHF/RKS for
closed-shell excitations only (both electrons of ``i`` to ``a``, as in ORCA's
``AlphaConf 0,2``).  ROHF/ROKS are not supported.  Orbital indices are
absolute MO indices, or the strings ``'HOMO'``, ``'HOMO-1'``, ``'LUMO+2'``
(per spin channel, by orbital energy of the reference).

A singly excited open-shell singlet is not a single determinant.  The
``M_s = 0`` determinant (``i_a -> a_a``) mixes singlet and triplet.
:func:`singlet` applies the Ziegler-Rauk-Baerends spin purification
``E_S = 2 E(M_s=0) - E(T, M_s=1)``, with the triplet ``i_b -> a_a`` taken from
the same ground-state orbitals.

State tracking:

* within one geometry, each result reports the overlap of the converged
  determinant with the initial guess (``overlap_initial``) and with the
  ground state (``overlap_ground``), and ``collapsed`` when the state came
  back to the ground state;
* across geometries, :func:`track` projects the converged orbitals of the
  previous point onto the new basis and uses them as both the initial guess
  and the IMOM reference.  It returns the determinant overlap between the
  two points (``overlap_previous``, through the cross-geometry AO overlap).

Transition densities, strengths, NOCI and a simple search are in
``electrolites.nonorthogonal``.  Not covered: GMF / freeze-and-release saddle
point solvers, ROKS ΔSCF, and solvent.
"""
import re

import numpy as np
import cupy as cp

from pyscf.data import nist
from pyscf.lib import logger

__all__ = ['mom', 'excite', 'singlet', 'track', 'unrestricted',
           'excited_occupation', 'orbital_index', 'determinant_overlap']

HARTREE2EV = nist.HARTREE2EV


# ---------------------------------------------------------------- helpers
def _restricted(mf, occ=None):
    """True for RHF/RKS, False for UHF/UKS; ROHF/ROKS refused.  ``occ``
    (default ``mf.mo_occ``) decides when ``mf`` has not run yet."""
    if mf.istype('ROHF'):
        raise NotImplementedError('ΔSCF: ROHF/ROKS references are not '
                                  'supported; use UHF/UKS')
    occ = cp.asarray(mf.mo_occ if occ is None else occ)
    if occ.ndim == 2:
        return False
    if bool(cp.any((occ > .5) & (occ < 1.5))):
        raise NotImplementedError('ΔSCF: singly occupied restricted '
                                  'orbitals; use UHF/UKS')
    return True


def unrestricted(mf, mol=None):
    """A UHF/UKS object with the same Hamiltonian settings as ``mf`` (HF or
    KS functional, grids, density fitting).  GPU4PySCF 1.8.1 leaves
    ``to_uhf``/``to_uks`` unimplemented.  ``mol`` (default ``mf.mol``) may
    carry a different charge or spin.  Solvent models are refused."""
    from gpu4pyscf import scf as gscf, dft as gdft
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError('ΔSCF: solvent models are not supported '
                                  'yet')
    mol = mf.mol if mol is None else mol
    if hasattr(mf, 'xc'):
        u = gdft.UKS(mol, xc=mf.xc)
        u.nlc = getattr(mf, 'nlc', u.nlc)
        for attr in ('level', 'atom_grid', 'prune', 'radi_method',
                     'becke_scheme', 'radii_adjust'):
            if hasattr(mf.grids, attr):
                setattr(u.grids, attr, getattr(mf.grids, attr))
        if getattr(mf, 'nlcgrids', None) is not None:
            for attr in ('level', 'atom_grid', 'prune'):
                if hasattr(mf.nlcgrids, attr):
                    setattr(u.nlcgrids, attr, getattr(mf.nlcgrids, attr))
    else:
        u = gscf.UHF(mol)
    df = getattr(mf, 'with_df', None)
    if df is not None:
        u = u.density_fit(auxbasis=df.auxbasis)
    for attr in ('conv_tol', 'conv_tol_grad', 'max_cycle', 'verbose',
                 'direct_scf_tol'):
        if hasattr(mf, attr):
            setattr(u, attr, getattr(mf, attr))
    return u


def _ground_orbitals(mf):
    """(mo_coeff, mo_occ, mo_energy) as (2, nao, nmo) / (2, nmo) device
    arrays; a restricted reference is duplicated into alpha and beta."""
    c, o, e = (cp.asarray(mf.mo_coeff), cp.asarray(mf.mo_occ),
               cp.asarray(mf.mo_energy))
    if o.ndim == 1:
        c, e = cp.stack([c, c]), cp.stack([e, e])
        o = cp.stack([(o > 0).astype(float), (o > 1).astype(float)])
    return c, o, e


_FRONTIER = re.compile(r'^(HOMO|LUMO)\s*([+-]\s*\d+)?$', re.I)


def orbital_index(mo_energy, mo_occ, spec):
    """Absolute MO index of ``spec`` (int, or 'HOMO', 'HOMO-2', 'LUMO+1')
    in one spin channel, ordered by orbital energy."""
    if isinstance(spec, (int, np.integer)):
        return int(spec)
    m = _FRONTIER.match(str(spec).strip())
    if not m:
        raise ValueError(f'orbital {spec!r}: an index or HOMO[-k] / LUMO[+k]')
    e, o = cp.asnumpy(mo_energy), cp.asnumpy(mo_occ)
    shift = int(m.group(2).replace(' ', '')) if m.group(2) else 0
    if m.group(1).upper() == 'HOMO':
        if shift > 0:
            raise ValueError('use HOMO-k')
        idx = np.where(o > 0)[0]
        return int(idx[np.argsort(e[idx])][::-1][-shift])
    if shift < 0:
        raise ValueError('use LUMO+k')
    idx = np.where(o == 0)[0]
    return int(idx[np.argsort(e[idx])][shift])


def _spin(s):
    return {0: 0, 1: 1, 'a': 0, 'b': 1, 'alpha': 0, 'beta': 1}[s]


def excited_occupation(mf, excitations=(), ionize=()):
    """Occupations after the moves.  UHF: ``excitations = [(spin, i, a)]``,
    ``ionize = [(spin, i)]``; returns (2, nmo).  RHF: ``excitations =
    [(i, a)]`` moves both electrons of ``i``; returns (nmo,) with 2/0."""
    if _restricted(mf):
        occ = cp.asarray(mf.mo_occ).copy()
        e = cp.asarray(mf.mo_energy)
        for exc in excitations:
            if len(exc) != 2:
                raise ValueError('RHF/RKS ΔSCF: closed-shell (i, a) moves of '
                                 'both electrons; use a UHF/UKS for single '
                                 'excitations')
            i, a = (orbital_index(e, occ, x) for x in exc)
            if occ[i] != 2 or occ[a] != 0:
                raise ValueError(f'({i} -> {a}): {i} must be doubly '
                                 f'occupied and {a} empty')
            occ[i], occ[a] = 0., 2.
        if ionize:
            raise ValueError('RHF/RKS ΔSCF: ionisation needs a UHF/UKS')
        return occ
    occ = cp.asarray(mf.mo_occ).copy()
    e = cp.asarray(mf.mo_energy)
    for s, i, a in excitations:
        s = _spin(s)
        i = orbital_index(e[s], occ[s], i)
        a = orbital_index(e[s], occ[s], a)
        if occ[s, i] != 1 or occ[s, a] != 0:
            raise ValueError(f'spin {s}: ({i} -> {a}) needs {i} occupied and '
                             f'{a} empty')
        occ[s, i], occ[s, a] = 0., 1.
    for s, i in ionize:
        s = _spin(s)
        i = orbital_index(e[s], occ[s], i)
        if occ[s, i] != 1:
            raise ValueError(f'spin {s}: orbital {i} is empty')
        occ[s, i] = 0.
    return occ


def determinant_overlap(c1, occ1, c2, occ2, s12):
    """``<Phi_1|Phi_2>`` of two (U or R)HF determinants, the product over spin
    channels of ``det(C_1,occ^T S_12 C_2,occ)`` (zero if the electron counts
    differ).  ``s12`` is the AO overlap (cross-geometry allowed).  Returns
    the absolute value (orbital phases are arbitrary)."""
    c1, c2 = cp.asarray(c1), cp.asarray(c2)
    o1, o2 = cp.asarray(occ1), cp.asarray(occ2)
    if o1.ndim == 1:
        c1, o1 = cp.stack([c1, c1]), cp.stack([o1 > 0, o1 > 1])
    if o2.ndim == 1:
        c2, o2 = cp.stack([c2, c2]), cp.stack([o2 > 0, o2 > 1])
    val = 1.
    for s in range(2):
        a, b = c1[s][:, o1[s] > 0], c2[s][:, o2[s] > 0]
        if a.shape[1] != b.shape[1]:
            return 0.
        if a.shape[1] == 0:
            continue
        val *= float(cp.linalg.det(a.T @ cp.asarray(s12) @ b))
    return abs(val)


# --------------------------------------------------------------- MOM core
class _MaxOverlapOcc:
    """``get_occ`` replacement: occupy, per spin channel, the orbitals with
    the largest overlap with the reference occupied space."""

    def __init__(self, mf, mo_ref, occ_ref, method='imom',
                 metric='projection'):
        if method not in ('imom', 'mom'):
            raise ValueError("method: 'imom' or 'mom'")
        if metric not in ('projection', 'sum'):
            raise ValueError("metric: 'projection' or 'sum'")
        self.method, self.metric = method, metric
        self.s = cp.asarray(mf.get_ovlp())
        mo_ref, occ_ref = cp.asarray(mo_ref), cp.asarray(occ_ref)
        self.restricted = occ_ref.ndim == 1
        if self.restricted:
            self.ref = [mo_ref[:, occ_ref > 0]]
            self.val = [2.]
        else:
            self.ref = [mo_ref[s][:, occ_ref[s] > 0] for s in range(2)]
            self.val = [1., 1.]
        self.n = [r.shape[1] for r in self.ref]
        self.history = []

    def _pick(self, s, c):
        o = self.ref[s].T @ self.s @ c
        p = (o * o).sum(axis=0) if self.metric == 'projection' else \
            cp.abs(o.sum(axis=0))
        order = cp.argsort(-p)
        sel, rest = order[:self.n[s]], order[self.n[s]:]
        lo = float(p[sel].min()) if self.n[s] else 1.
        hi = float(p[rest].max()) if rest.size else 0.
        return sel, lo, hi

    def __call__(self, mo_energy=None, mo_coeff=None):
        c = cp.asarray(mo_coeff)
        rec = []
        if self.restricted:
            occ = cp.zeros(c.shape[1])
            sel, lo, hi = self._pick(0, c)
            occ[sel] = self.val[0]
            rec.append((lo, hi))
            if self.method == 'mom':
                self.ref[0] = c[:, sel]
        else:
            occ = cp.zeros((2, c.shape[2]))
            for s in range(2):
                sel, lo, hi = self._pick(s, c[s])
                occ[s, sel] = self.val[s]
                rec.append((lo, hi))
                if self.method == 'mom':
                    self.ref[s] = c[s][:, sel]
        self.history.append(rec)
        return occ


def mom(mf, mo_ref, occ_ref, method='imom', metric='projection'):
    """Install MOM/IMOM occupations on ``mf`` (in place; returns ``mf``).
    ``mo_ref``/``occ_ref`` define the reference occupied orbitals (for IMOM
    the fixed reference, for MOM the first one)."""
    _restricted(mf, occ_ref)
    mf.get_occ = _MaxOverlapOcc(mf, mo_ref, occ_ref, method, metric)
    return mf


def _run(mf, mo0, occ0, method, metric, conv_tol, conv_tol_grad, max_cycle,
         level_shift=0):
    from gpu4pyscf.lib.cupy_helper import tag_array
    mom(mf, mo0, occ0, method, metric)
    # GPU4PySCF adds a diagonalization without DIIS for any value but None. It
    # can step away from a saddle point and is only needed to remove a shift.
    mf.level_shift = level_shift or None
    mf.conv_tol = conv_tol
    if conv_tol_grad is not None:
        mf.conv_tol_grad = conv_tol_grad
    mf.max_cycle = max_cycle
    dm0 = mf.make_rdm1(cp.asarray(mo0), cp.asarray(occ0))
    dm0 = tag_array(cp.asarray(dm0), mo_coeff=cp.asarray(mo0),
                    mo_occ=cp.asarray(occ0))
    mf.kernel(dm0=dm0)
    return mf


def _aufbau(mf):
    """True when the occupation equals the aufbau filling of its own
    orbital energies (per spin channel)."""
    e, o = cp.asnumpy(mf.mo_energy), cp.asnumpy(mf.mo_occ)
    if o.ndim == 1:
        e, o = e[None], o[None]
    for es, os in zip(e, o):
        n = int(np.count_nonzero(os > 0))
        if n and set(np.argsort(es, kind='stable')[:n]) != \
                set(np.where(os > 0)[0]):
            return False
    return True


def _result(mf, mf_ground, mo0, occ0, t0, log):
    s = cp.asarray(mf.get_ovlp())
    e_g = float(mf_ground.e_tot)
    res = dict(mf=mf, e_tot=float(mf.e_tot), converged=bool(mf.converged),
               mo_occ=mf.mo_occ, e_ground=e_g)
    res['omega'] = res['e_tot'] - e_g
    res['omega_ev'] = res['omega'] * HARTREE2EV
    res['overlap_initial'] = determinant_overlap(mo0, occ0, mf.mo_coeff,
                                                 mf.mo_occ, s)
    res['overlap_ground'] = determinant_overlap(
        mf_ground.mo_coeff, mf_ground.mo_occ, mf.mo_coeff, mf.mo_occ, s)
    res['aufbau'] = _aufbau(mf)
    res['collapsed'] = bool(abs(res['omega']) < 1e-5
                            or res['overlap_ground'] > .9)
    if not cp.asarray(mf.mo_occ).ndim == 1:
        res['s2'] = float(mf.spin_square()[0])
    hist = mf.get_occ.history
    res['margin'] = min(lo - hi for rec in hist[-1:] for lo, hi in rec)
    res['cycles'] = getattr(mf, 'cycles', None)
    log.timer('ΔSCF', *t0)
    log.note('ΔSCF E = %.10f  omega = %.6f eV  <init|exc> = %.4f  '
             '<ground|exc> = %.4f%s', res['e_tot'], res['omega_ev'],
             res['overlap_initial'], res['overlap_ground'],
             '  COLLAPSED' if res['collapsed'] else '')
    if not res['converged']:
        log.warn('ΔSCF did not converge')
    return res


# ------------------------------------------------------------- public API
def excite(mf_ground, excitations=(), ionize=(), method='imom',
           metric='projection', conv_tol=1e-10, conv_tol_grad=None,
           max_cycle=100, level_shift=0, verbose=None):
    """ΔSCF state from a converged ground state.

    ``excitations`` / ``ionize`` as in :func:`excited_occupation`.  The SCF
    starts from the ground-state orbitals with the new occupation and keeps
    it by ``method`` ('imom' or 'mom').  Returns a dict: ``mf`` (the
    converged excited-state object; gradients etc. as for any SCF),
    ``e_tot``, ``omega`` / ``omega_ev`` (relative to the ground state;
    for an ionisation the ionisation energy), ``converged``,
    ``overlap_initial``, ``overlap_ground``, ``collapsed``, ``aufbau``,
    ``s2`` (UHF), ``margin`` (smallest selected minus largest rejected
    overlap score in the last cycle: positive and away from 0 means an
    unambiguous selection) and ``cycles``.

    ``level_shift`` (Eh) raises the unoccupied orbitals of the current
    occupation during the iterations (GPU4PySCF removes it with a final
    unshifted diagonalisation).  It damps the occupation flipping of
    excitations into near-degenerate acceptors, where plain MOM/IMOM with
    DIIS can oscillate (ORCA 6.1.1 ``DeltaSCF`` oscillates and collapses on
    the FeCl4- beta Cl -> Fe 3d LMCT)."""
    log = logger.new_logger(mf_ground, verbose)
    t0 = log.init_timer()
    if not mf_ground.converged:
        raise RuntimeError('ΔSCF needs a converged ground state')
    occ0 = excited_occupation(mf_ground, excitations, ionize)
    mo0 = cp.asarray(mf_ground.mo_coeff)
    if ionize:
        mol = mf_ground.mol.copy()
        na, nb = (int(x) for x in cp.asnumpy(occ0.sum(axis=1)))
        mol.charge = mf_ground.mol.charge + mf_ground.mol.nelectron - na - nb
        mol.spin = na - nb
        mol.build(False, False)
        mf = unrestricted(mf_ground, mol)
    else:
        mf = mf_ground.copy()
        mf.reset()
    if verbose is not None:
        mf.verbose = verbose
    _run(mf, mo0, occ0, method, metric, conv_tol, conv_tol_grad, max_cycle,
         level_shift)
    return _result(mf, mf_ground, mo0, occ0, t0, log)


def singlet(mf_ground, i='HOMO', a='LUMO', method='imom', conv_tol=1e-10,
            conv_tol_grad=None, max_cycle=100, verbose=None):
    """Spin-purified open-shell singlet ``i -> a`` from a closed-shell ground
    state (RHF/RKS, or a UHF/UKS with ``N_a = N_b``).  Runs the ``M_s = 0``
    determinant ``i_a -> a_a`` and the triplet ``M_s = 1`` determinant
    ``i_b -> a_a`` (charge unchanged, ``spin = 2``) from the same
    ground-state orbitals and returns ``E_S = 2 E_mixed - E_T`` (Ziegler,
    Rauk and Baerends, TCA 43, 261 (1977)).  The dict holds ``e_singlet``,
    ``omega_singlet(_ev)``, ``omega_triplet(_ev)``, and the two ΔSCF results
    ``mixed`` and ``triplet``."""
    log = logger.new_logger(mf_ground, verbose)
    t0 = log.init_timer()
    if not mf_ground.converged:
        raise RuntimeError('ΔSCF needs a converged ground state')
    mol = mf_ground.mol
    if mol.spin != 0:
        raise ValueError('singlet(): closed-shell ground state required')
    if _restricted(mf_ground):
        ug = unrestricted(mf_ground)
        c, o, e = _ground_orbitals(mf_ground)
        ug.mo_coeff, ug.mo_occ, ug.mo_energy = c, o, e
        ug.e_tot, ug.converged = mf_ground.e_tot, True
    else:
        ug = mf_ground
    mixed = excite(ug, [(0, i, a)], method=method, conv_tol=conv_tol,
                   conv_tol_grad=conv_tol_grad, max_cycle=max_cycle,
                   verbose=verbose)
    # triplet M_s = 1: beta i -> alpha a, i.e. spin 2 at the same charge
    c, o, e = _ground_orbitals(ug)
    ib = orbital_index(e[1], o[1], i)
    ia = orbital_index(e[0], o[0], a)
    occ_t = o.copy()
    occ_t[1, ib], occ_t[0, ia] = 0., 1.
    mol_t = mol.copy()
    mol_t.spin = 2
    mol_t.build(False, False)
    mf_t = unrestricted(ug, mol_t)
    if verbose is not None:
        mf_t.verbose = verbose
    _run(mf_t, c, occ_t, method, 'projection', conv_tol, conv_tol_grad,
         max_cycle)
    trip = _result(mf_t, ug, c, occ_t, t0, log)
    trip['collapsed'] = False      # a different M_s: no ground-state collapse
    e_s = 2 * mixed['e_tot'] - trip['e_tot']
    e_g = float(mf_ground.e_tot)
    res = dict(e_singlet=e_s, omega_singlet=e_s - e_g,
               omega_singlet_ev=(e_s - e_g) * HARTREE2EV,
               omega_triplet=trip['e_tot'] - e_g,
               omega_triplet_ev=(trip['e_tot'] - e_g) * HARTREE2EV,
               omega_mixed_ev=mixed['omega_ev'], mixed=mixed, triplet=trip,
               converged=mixed['converged'] and trip['converged'])
    log.note('ΔSCF singlet (spin-purified) omega = %.6f eV, triplet %.6f '
             'eV, mixed %.6f eV', res['omega_singlet_ev'],
             res['omega_triplet_ev'], res['omega_mixed_ev'])
    return res


def project_orbitals(mol_old, mo_old, mol_new):
    """Carry orbitals to a new geometry/basis: ``C' = S_new^-1 S_new,old C``
    followed by Löwdin orthonormalisation in the new metric (per spin)."""
    from electrolites.active_space import cross_overlap
    s_new = cross_overlap(mol_new)
    s_no = cross_overlap(mol_new, mol_old)
    c = cp.asarray(mo_old)
    out = []
    for cs in (c if c.ndim == 3 else [c]):
        cp_ = cp.linalg.solve(s_new, s_no @ cs)
        m = cp_.T @ s_new @ cp_
        w, v = cp.linalg.eigh(m)
        out.append(cp_ @ (v * w**-.5) @ v.T)
    return cp.stack(out) if c.ndim == 3 else out[0]


def track(res_prev, mf_new, method='imom', conv_tol=1e-10,
          conv_tol_grad=None, max_cycle=100, level_shift=0, verbose=None):
    """Follow a ΔSCF state to a new geometry.  ``res_prev`` is a result of
    :func:`excite` / :func:`track`; ``mf_new`` is a converged ground state at
    the new geometry (same method, basis, charge and spin as the ground state
    of ``res_prev``), used for ``omega`` and the ground-state overlap.  The
    previous excited orbitals, projected onto the new geometry, are the
    initial guess and the IMOM reference.  Adds ``overlap_previous``, the
    determinant overlap between the two points through the cross-geometry AO
    overlap (near 1 for a smooth path)."""
    from electrolites.active_space import cross_overlap
    log = logger.new_logger(mf_new, verbose)
    t0 = log.init_timer()
    mf_prev = res_prev['mf']
    mol_old, mol_new = mf_prev.mol, mf_new.mol
    if mol_old.nelec != mf_prev.mol.nelec:
        raise ValueError('inconsistent previous state')
    mo0 = project_orbitals(mol_old, mf_prev.mo_coeff, mol_new)
    occ0 = cp.asarray(mf_prev.mo_occ)
    if mf_prev.mol.nelec != mf_new.mol.nelec:
        mol = mol_new.copy()
        mol.charge, mol.spin = mol_old.charge, mol_old.spin
        mol.build(False, False)
        mf = unrestricted(mf_new, mol)
    else:
        mf = mf_new.copy()
        mf.reset()
    if verbose is not None:
        mf.verbose = verbose
    _run(mf, mo0, occ0, method, 'projection', conv_tol, conv_tol_grad,
         max_cycle, level_shift)
    res = _result(mf, mf_new, mo0, occ0, t0, log)
    s12 = cross_overlap(mol_old, mol_new)
    res['overlap_previous'] = determinant_overlap(
        mf_prev.mo_coeff, mf_prev.mo_occ, mf.mo_coeff, mf.mo_occ, s12)
    return res
