"""The electronic-structure side of the spin-crossing workflow: one place
that turns (atoms, spin state, method) into a converged SCF, its gradient,
its analytic Hessian, an optimised minimum, and the checks a transition-
metal open-shell calculation needs (SPINKS steps 1, 3 and 5; ORCA's
``Opt Freq``, ``Engrad`` and ``SurfCrossNumFreq`` jobs).

On the GPU everything is GPU4PySCF (with Electrolites' patches when the
caller has applied them); ``Method(device='cpu')`` builds the same objects
from PySCF.  Conventions:

* coordinates are (N, 3) bohr, Hessians (3N, 3N) Eh/bohr^2, masses the
  standard atomic weights (PySCF ``MASSES``, what ORCA and SPINKS use);
* a state's ``kind`` defaults to restricted for a closed-shell singlet
  and unrestricted otherwise -- ORCA's default for ``Mult > 1`` and the
  form GPU4PySCF has analytic Hessians for (its ROHF/ROKS Hessian is wrong,
  and Electrolites' ``guards`` refuses it);
* :func:`run_scf` is the robust SCF: SPINKS' ORCA settings (level shift
  0.5, second-order convergence) as fall-backs when plain DIIS fails, then
  an internal stability analysis that restarts from the rotated orbitals
  until the solution is a minimum, and <S^2> recorded for every
  unrestricted solution.
"""
import io
import sys
from dataclasses import dataclass, field, asdict

import numpy as np

BOHR = 0.52917721092          # angstrom, PySCF's lib.param.BOHR

# geomeTRIC criteria (energy Eh; gradient Eh/bohr; displacement angstrom)
# equal to ORCA's: Opt (NormalOpt) and TightOpt.
OPT_CRITERIA = {
    'normal': {'convergence_energy': 5e-6, 'convergence_grms': 1e-4,
               'convergence_gmax': 3e-4, 'convergence_drms': 2e-3 * BOHR,
               'convergence_dmax': 4e-3 * BOHR},
    'tight': {'convergence_energy': 1e-6, 'convergence_grms': 3e-5,
              'convergence_gmax': 1e-4, 'convergence_drms': 6e-4 * BOHR,
              'convergence_dmax': 1e-3 * BOHR},
}

_HF_NAMES = ('hf', 'rhf', 'uhf', 'rohf')


@dataclass
class Method:
    """The level of theory of both states.

    ``xc``: a PySCF functional name or ``'hf'``; note that ORCA's
    ``B3LYP`` is PySCF's ``'b3lyp5'`` (VWN5) and ORCA's ``D3`` is D3(BJ).
    ``ecp``: by default the basis name when it is a def2 basis (PySCF does
    not attach the def2 ECPs by itself).  ``device``: ``'gpu'``
    (GPU4PySCF) or ``'cpu'`` (PySCF)."""
    xc: str = 'b3lyp5'
    basis: object = 'def2-svp'
    ecp: object = None
    disp: str = 'd3bj'
    density_fit: bool = True
    auxbasis: object = None
    grids_level: int = 3
    conv_tol: float = 1e-10
    max_cycle: int = 200
    level_shift: float = 0.0
    device: str = 'gpu'
    verbose: int = 0

    @property
    def is_hf(self):
        return self.xc.lower() in _HF_NAMES

    def to_dict(self):
        return asdict(self)


@dataclass
class State:
    """One spin state: ``spin`` = 2S (PySCF's ``mol.spin``)."""
    spin: int
    charge: int = 0
    label: str = None
    kind: str = None          # 'r', 'u' or 'ro'; None: r for spin 0, else u

    def __post_init__(self):
        if self.label is None:
            names = {0: 'singlet', 1: 'doublet', 2: 'triplet', 3: 'quartet',
                     4: 'quintet', 5: 'sextet', 6: 'septet'}
            self.label = names.get(self.spin, f'2S={self.spin}')
        if self.kind is None:
            self.kind = 'r' if self.spin == 0 else 'u'
        if self.kind not in ('r', 'u', 'ro'):
            raise ValueError(f'kind {self.kind!r}: use r, u or ro')
        if self.kind == 'r' and self.spin != 0:
            raise ValueError('a restricted closed-shell state needs spin 0')

    @property
    def s(self):
        return self.spin / 2.0

    @property
    def multiplicity(self):
        return self.spin + 1

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------------------
# molecules and SCF objects
# ---------------------------------------------------------------------------

def build_mol(symbols, coords_bohr, state, method, basis=None):
    from pyscf import gto
    from pyscf.data.elements import charge as nuc_charge
    basis = method.basis if basis is None else basis
    ecp = method.ecp
    if ecp is None and isinstance(basis, str) and basis.lower().startswith('def2'):
        # the def2 ECPs start at Rb
        heavy = sorted({s for s in symbols if nuc_charge(s) > 36})
        ecp = {s: basis for s in heavy} or None
    atom = [(s, tuple(map(float, c))) for s, c in
            zip(symbols, np.asarray(coords_bohr, dtype=float).reshape(-1, 3))]
    kw = dict(atom=atom, unit='Bohr', basis=basis, charge=state.charge,
              spin=state.spin, verbose=0)
    if ecp:
        kw['ecp'] = ecp
    return gto.M(**kw)


def _modules(method):
    if method.device == 'gpu':
        from gpu4pyscf import scf, dft
    else:
        from pyscf import scf, dft
    return scf, dft


def make_scf(mol, state, method, xc=None):
    """An unconverged SCF object for ``state`` on ``mol``."""
    scf, dft = _modules(method)
    xc = method.xc if xc is None else xc
    kind = state.kind
    if xc.lower() in _HF_NAMES:
        mf = {'r': scf.RHF, 'u': scf.UHF, 'ro': scf.ROHF}[kind](mol)
    else:
        mf = {'r': dft.RKS, 'u': dft.UKS, 'ro': dft.ROKS}[kind](mol, xc=xc)
        mf.grids.level = method.grids_level
    if method.disp and xc.lower() not in _HF_NAMES:
        mf.disp = method.disp
    if method.density_fit:
        mf = mf.density_fit(auxbasis=method.auxbasis)
    mf.conv_tol = method.conv_tol
    mf.max_cycle = method.max_cycle
    if method.level_shift:
        mf.level_shift = method.level_shift
    # else the library default: GPU4PySCF's None, under which a converged
    # SCF is not followed by the extra plain Roothaan step (run with any
    # other value, 0 included).  From a converged DIIS solution of an
    # open-shell transition-metal state that one step can oscillate
    # (|g| 7e-6 -> 5e-5 on the rubredoxin sextet ROHF) and flag the
    # converged SCF as failed; PySCF's CPU conv_check, likewise.
    if not method.level_shift and hasattr(mf, 'conv_check'):
        mf.conv_check = False
    mf.verbose = method.verbose
    return mf


def _np(a):
    return a.get() if hasattr(a, 'get') else np.asarray(a)


def is_gpu(mf):
    return type(mf).__module__.startswith('gpu4pyscf')


def spin_square(mf):
    """<S^2> of the SCF determinant (S(S+1) for a restricted one)."""
    if hasattr(mf, 'spin_square') and getattr(mf, 'mo_coeff', None) is not None:
        try:
            ss = mf.spin_square()[0]
            return float(_np(ss))
        except Exception:
            pass
    s = mf.mol.spin / 2.0
    return s * (s + 1)


def scf_kind(mf):
    """'u', 'ro' or 'r' from the converged object's orbitals."""
    if np.ndim(mf.mo_coeff) == 3:
        return 'u'
    return 'ro' if (_np(mf.mo_occ) == 1).any() else 'r'


def _stability(mf):
    """(internal-stable, rotated mo, external-stable or None).  The
    external (RHF -> UHF) analysis is run for a restricted closed shell."""
    if is_gpu(mf):
        import electrolites
        if 'stability' not in electrolites.enabled():
            electrolites.enable('stability')
    ext = scf_kind(mf) == 'r'
    mo_i, _, st_i, st_e = mf.stability(external=ext, return_status=True)
    return bool(st_i), mo_i, (bool(st_e) if ext else None)


def run_scf(mf, dm0=None, stability=True, max_restarts=3, log=None):
    """Converge ``mf`` in place, robustly; returns an info dict
    (energy, converged, <S^2>, stability verdicts, what was needed).

    Fall-backs when DIIS does not converge: a 0.5 Eh level shift with
    twice the cycles (ORCA ``LevelShift 0.5``, SPINKS' setting), then
    second-order (``mf.newton()``) convergence followed by one plain pass
    so that ``mf`` itself holds the solution.  With ``stability``, an
    internal instability restarts from the rotated orbitals (at most
    ``max_restarts`` times); for a restricted closed-shell state the
    RHF -> UHF (external) verdict is recorded, not acted on -- the state's
    kind is the caller's choice."""
    say = log or (lambda *a: None)
    info = {'restarts': 0, 'fallbacks': []}
    if dm0 is not None and is_gpu(mf):
        import cupy
        dm0 = cupy.asarray(dm0)
    mf.kernel(dm0)
    if not mf.converged:
        ls, mc = mf.level_shift, mf.max_cycle
        mf.level_shift, mf.max_cycle = max(ls or 0.0, 0.5), 2 * mc
        info['fallbacks'].append('level_shift')
        say('  SCF not converged: level shift 0.5')
        mf.kernel(mf.make_rdm1())
        mf.level_shift, mf.max_cycle = ls, mc
        # polish without the shift (whether or not the shifted run's
        # check passed: its last step is an unshifted Roothaan step)
        mf.kernel(mf.make_rdm1())
    if not mf.converged:
        info['fallbacks'].append('newton')
        say('  SCF not converged: second-order')
        mf2 = mf.newton()
        mf2.kernel(mf.mo_coeff, mf.mo_occ)
        if mf2.converged:
            # keep the second-order solution: a DIIS pass from it can
            # wander off again where DIIS failed in the first place
            for k in ('mo_coeff', 'mo_occ', 'mo_energy', 'e_tot', 'converged'):
                setattr(mf, k, getattr(mf2, k))
        else:
            mf.kernel(mf2.make_rdm1())
    st_e = None
    if stability:
        for k in range(max_restarts + 1):
            st_i, mo_i, st_e = _stability(mf)
            if st_i:
                break
            if k == max_restarts:
                say('  still internally unstable after '
                    f'{max_restarts} restarts')
                break
            info['restarts'] += 1
            e_old = float(mf.e_tot)
            mf.kernel(mf.make_rdm1(mo_i, mf.mo_occ))
            say(f'  internal instability: restart {k + 1}, '
                f'E {e_old:.8f} -> {float(mf.e_tot):.8f}')
        info['stable_internal'] = bool(st_i)
        info['stable_external'] = st_e
    info.update(energy=float(mf.e_tot), converged=bool(mf.converged),
                s2=spin_square(mf))
    return info


def gradient(mf):
    """Nuclear gradient (N, 3), Eh/bohr."""
    g = mf.nuc_grad_method().kernel()
    return np.asarray(_np(g), dtype=float)


def translational_violation(h):
    """max_A |sum_B H_AB|: zero for an exact Hessian (the energy does not
    change when every atom moves by the same vector)."""
    n = h.shape[0] // 3
    return float(np.abs(h.reshape(n, 3, n, 3).sum(axis=2)).max())


def impose_translational_invariance(h):
    """Each diagonal block replaced by minus the sum of its row's
    off-diagonal blocks (symmetrised): H_AA = -sum_{B != A} H_AB."""
    n = h.shape[0] // 3
    b = h.reshape(n, 3, n, 3).copy()
    for a in range(n):
        off = b[a].sum(axis=1) - b[a, :, a, :]
        b[a, :, a, :] = -0.5 * (off + off.T)
    return b.reshape(3 * n, 3 * n)


def hessian(mf, grid_response=True, sum_rule=False, info=None):
    """Analytic Cartesian Hessian (3N, 3N), Eh/bohr^2.

    ``grid_response`` (default) includes the derivatives of the DFT
    integration grid (points and Becke weights move with their atoms;
    GPU4PySCF's and PySCF's ``hessobj.grid_response``, off by default
    there, here accelerated by Electrolites' ``fastgridresp``).  Without it
    the Hessian is not the second derivative of the energy: the missing
    terms sit in the diagonal atom blocks and grow with the steepness of an
    atom's core density -- for Mn(CO)5Br (B3LYP5/def2-TZVP, level-3 grids)
    the Br block is off by 1.88 Eh/bohr^2 and Mn-C-O bends move by up to
    270 cm-1 (the error falls to 0.15 at level 5 and below 0.003 at level
    7).  With it the translational sum rule holds to 1e-8 and the Hessian
    matches finite differences of grid-response gradients to 1e-5
    (frequencies 0.04 cm-1, HOBr RKS/UKS; 0.15-0.4 cm-1 on the UKS
    Ni(CH3)(OH)(CO)+ minima); on Mn(CO)5Br it costs 30-40 % more time and
    lands within 1.0 cm-1 of ORCA.  Ignored for HF.

    ``sum_rule`` rebuilds the diagonal atom blocks from the off-diagonal
    ones with the translational sum rule (the older fix for a Hessian
    without grid response: frequencies off by up to 3 cm-1 and ZPEs by up
    to 6 cm-1 on the Ni minima).  The violation before it goes into
    ``info``."""
    hobj = mf.Hessian()
    if hasattr(hobj, 'grid_response'):
        hobj.grid_response = bool(grid_response)
    h = np.asarray(_np(hobj.kernel()), dtype=float)
    n = h.shape[0]
    h = h.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    h = 0.5 * (h + h.T)
    viol = translational_violation(h)
    if info is not None:
        info['translational_violation'] = viol
    if sum_rule:
        h = impose_translational_invariance(h)
    return h


def masses(mol):
    return np.asarray(mol.atom_mass_list(isotope_avg=True), dtype=float)


# ---------------------------------------------------------------------------
# geometry optimisation
# ---------------------------------------------------------------------------

def optimize(mf, criteria='tight', maxsteps=200, callback=None, logfile=None):
    """Minimise the energy of converged ``mf`` with geomeTRIC.

    Returns (converged, coords (N, 3) bohr, number of gradients, the SCF
    at the last geometry).  ``mf`` itself is left at its geometry (PySCF's
    scanner works on a copy).  ``criteria``: ``'normal'`` or ``'tight'``
    (ORCA's Opt / TightOpt) or a dict of geomeTRIC ``convergence_*`` keys.
    ``callback(coords, energy)`` is called after every gradient."""
    from pyscf.geomopt import geometric_solver
    params = OPT_CRITERIA[criteria] if isinstance(criteria, str) else criteria
    scanner = mf.nuc_grad_method().as_scanner()
    steps = []

    def cb(env):
        steps.append(float(env['energy']))
        if callback is not None:
            callback(np.asarray(env['coords']).reshape(-1, 3), float(env['energy']))

    sink = open(logfile, 'a') if logfile else io.StringIO()
    old = sys.stderr
    try:
        sys.stderr = sink
        conv, mol = geometric_solver.kernel(
            scanner, maxsteps=maxsteps, callback=cb, assert_convergence=False,
            **params)
    finally:
        sys.stderr = old
        sink.close()
    return bool(conv), mol.atom_coords(unit='Bohr'), len(steps), scanner.base


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def point_group(symbols, coords_bohr, tol=1e-3):
    """Schoenflies label of the nuclear framework, detected with a
    tolerance loose enough for an optimised (not symmetrised) geometry."""
    from pyscf.symm import geom
    atoms = [(s, c) for s, c in zip(symbols, np.asarray(coords_bohr).reshape(-1, 3))]
    old = geom.TOLERANCE
    geom.TOLERANCE = tol
    try:
        return geom.detect_symm(atoms)[0]
    finally:
        geom.TOLERANCE = old


def symmetry_number(group):
    """Rotational symmetry number of a point group (PySCF ``thermo``'s
    table) and whether the group is chiral (has no improper axis)."""
    import re
    if group in ('SO3', 'C1', 'Ci', 'Cs', 'Coov'):
        sigma = 1
    elif group == 'Dooh':
        sigma = 2
    elif group in ('T', 'Td', 'Th'):
        sigma = 12
    elif group in ('O', 'Oh'):
        sigma = 24
    elif group in ('I', 'Ih'):
        sigma = 60
    else:
        n = int(re.sub(r'\D', '', group) or 1)
        sigma = {'C': n, 'D': 2 * n, 'S': n // 2}[group[0]]
    chiral = bool(re.fullmatch(r'C\d+|D\d+|T|O|I', group))
    return int(sigma), chiral


def kabsch(x_ref, x, weights, return_rotation=False):
    """``x`` translated and rotated onto ``x_ref`` (weighted RMSD minimum,
    proper rotation): rows (x - c) R + c_ref, R returned on request."""
    w = np.asarray(weights, dtype=float)[:, None]
    ca = (w * x_ref).sum(0) / w.sum()
    cb = (w * x).sum(0) / w.sum()
    a, b = x_ref - ca, x - cb
    u, _, vt = np.linalg.svd((w * b).T @ a)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    if return_rotation:
        return b @ r + ca, r
    return b @ r + ca


def rotate_hessian(h, r):
    """The Cartesian Hessian of a structure whose rows were mapped x -> x R
    (:func:`kabsch`): B^T H B with B = blockdiag(R)."""
    n = h.shape[0] // 3
    b = np.kron(np.eye(n), r)
    return b.T @ h @ b


def rmsd(a, b):
    return float(np.sqrt(np.mean(np.sum((np.asarray(a) - np.asarray(b)) ** 2, axis=1))))
