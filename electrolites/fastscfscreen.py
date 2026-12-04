"""Direct SCF: a looser integral screen while the density is still far off
(catalogue A20, the cycle-dependent-threshold half).

GPU4PySCF's direct SCF already builds J and K incrementally from
``dm - dm_last``, but at the converged precision, ``direct_scf_tol`` (1e-13),
from the first cycle on -- when the density is still wrong in the third
digit.  Here, while the density step is above ``SWITCH`` (1e-3), the J and K
builds screen at ``LOOSE`` (1e-10); at the first cycle below it the Fock
matrix is **rebuilt from scratch** at ``direct_scf_tol`` (``dm_last``/
``vhf_last`` dropped for that call) and the SCF continues incrementally and
tight.  Everything the converged answer is made of -- the last full build and
every increment after it -- is at the original threshold; the loose cycles
only shape the path there.

The step is the largest element of ``S^1/2 (dm - dm_last) S^1/2``, the density
change in the Loewdin basis, not of ``dm - dm_last`` itself.  With diffuse
functions (def2-TZVPD, aug-cc-pVXZ) the overlap is close to singular and AO
density elements carry the near-linear-dependent combinations with large
coefficients of opposite sign: on a 64-atom anion in wB97M-V/def2-TZVPD,
``max|dm - dm_last|`` was still 1e-3 when ``|g|`` was 3e-6, 70 to 400 times
the Loewdin step.  A switch on the AO step then never came, and it cannot be
waited for: a loose build drops quartets below ``LOOSE`` in absolute terms,
not as a fraction of the increment, and the dropped part accumulates in
``vhf`` until the rebuild.  Once the increments are that small, the
incremental Fock matrix is mostly that error; its energy sank 1.6e-5 Eh below
the converged one, ``|g|`` sat at 1-7e-4, and the density kept moving enough
to keep the screen loose -- 84 vacuum and 72 embedded cycles where the tight
SCF takes 37 and 14.  The Loewdin step falls through 1e-3 where the SCF
leaves its erratic first cycles (``|g|`` 1.4e-3 there), and the SCF is back to
37 and 14.  ``MAX_LOOSE`` (30) loose builds end the loose phase whatever the
step, so its error stays bounded on a system the step does not catch.  Where
the overlap is not near singular the two steps switch within a cycle or two
of each other (``docs/README_fastscfscreen.md``).

Measured (B3LYP/def2-SVP, ``conv_tol`` 1e-9; ``docs/KERNEL_TARGETS_1.8.1.md``
§13.24): taxol 18.6 -> 15.5 s, PfPMT 65.1 -> 50.5 s, the Ni dithiolene anion
(UKS, 35 cycles) unchanged; converged energies within 1e-10 Eh of the tight
run, and within PfPMT's own SCF noise there.  1e-9 as the loose threshold
moved taxol's energy by 1e-8 and was rejected.  The 64-atom anion above,
wB97M-V/def2-TZVPD: 1.18x over the vacuum SCF's cycles 2-37.

The wrapper sits on the SCF classes' ``get_veff`` (``RKS``, ``UKS``,
``RHF``, ``UHF``), around whatever is there (``fastrsh``'s, for RKS); it
temporarily raises ``direct_scf_tol`` on the SCF object and on the J/K
option objects it holds (``_opt_gpu``, ``_opt_jengine``; the builds read it
at call time), and puts it back on all of them, new ones included, after the
call.  The state is per SCF object and reset by the
first, ``dm_last``-less, call of a run.  ``FASTSCFSCREEN_OFF=1`` keeps the
tight threshold throughout.
"""
import functools
import os

import cupy as cp

_OFF = bool(os.environ.get('FASTSCFSCREEN_OFF'))
LOOSE = float(os.environ.get('FASTSCFSCREEN_LOOSE', 1e-10))
SWITCH = float(os.environ.get('FASTSCFSCREEN_SWITCH', 1e-3))
BLOCK_ROWS = max(0, int(os.environ.get('FASTSCFSCREEN_BLOCK_ROWS', 0)))
MAX_LOOSE = int(os.environ.get('FASTSCFSCREEN_MAX_LOOSE', 30))
STATS = {'loose_builds': 0, 'rebuilds': 0, 'tight_builds': 0,
         'capped': 0}


def stats():
    return dict(STATS)


def _opts(mf):
    """The J/K option objects the SCF object holds (one per ``omega``)."""
    out = []
    for name in ('_opt_gpu', '_opt_jengine'):
        d = getattr(mf, name, None)
        if isinstance(d, dict):
            out += [o for o in d.values() if hasattr(o, 'direct_scf_tol')]
    # fastk's full-range sibling of a long-range option object
    out += [o._fastk_opt_full for o in list(out)
            if getattr(o, '_fastk_opt_full', None) is not None]
    return out


def _dense_step(mf, dm, dm_last):
    """``max|S^1/2 (dm - dm_last) S^1/2|``, or the AO step where the overlap
    does not match the density's shape."""
    ddm = cp.asarray(dm) - cp.asarray(dm_last)
    x = mf.__dict__.get('_fastscfscreen_x')
    if x is None:
        try:
            w, u = cp.linalg.eigh(cp.asarray(mf.get_ovlp()))
            x = (u * cp.sqrt(cp.maximum(w, 0.))) @ u.T
        except Exception:                   # an SCF class without a plain S
            x = False
        mf.__dict__['_fastscfscreen_x'] = x
    if x is False or x.shape[-1] != ddm.shape[-1]:
        return float(abs(ddm).max())
    return float(abs(x @ ddm @ x).max())



def _root_from_eigenpairs(w, u):
    scale = cp.sqrt(cp.maximum(w, 0.))
    x = cp.empty(u.shape, dtype=u.dtype)
    for start in range(0, len(u), BLOCK_ROWS):
        rows = slice(start, start + BLOCK_ROWS)
        cp.matmul(u[rows] * scale, u.T, out=x[rows])
    return x


def _wrap_overlap_check(check):
    # The canonicalization below follows the molecular GPU4PySCF 1.8.1 path.
    from gpu4pyscf.scf import hf

    @functools.wraps(check)
    def run(mf, s, verbose=None):
        if (not BLOCK_ROWS or getattr(mf, '_fastscfscreen_phase', None) != 'loose'
                or getattr(mf, '_fastscfscreen_tight_only', False)
                or s.ndim != 2 or s.shape[0] != s.shape[1] or s.dtype != cp.float64):
            return check(mf, s, verbose)
        log = hf.logger.new_logger(mf, verbose)
        e, v = hf.eigh(s)
        abs_e = abs(e).get()
        condition = abs_e.max() / abs_e.min()
        log.debug('cond(S) = %s', condition)
        if condition > 1e10:
            log.warn('Singularity detected in the overlap matrix. SCF may be inaccurate and difficult to converge.')
        # Include the eigenspace rejected by the canonical orthogonalizer.
        mf.__dict__['_fastscfscreen_x'] = _root_from_eigenpairs(e, v)
        if hf.remove_overlap_zero_eigenvalue:
            keep = e > hf.overlap_zero_eigenvalue_threshold
            x = v[:, keep] / cp.sqrt(e[keep])
        else:
            x = v / cp.sqrt(e)
        if x.shape[1] < x.shape[0]:
            log.warn('%d small overlap eigenvectors removed because of linear dependency between AOs.',
                     x.shape[0] - x.shape[1])
        return x
    return run


def _blocked_step(mf, dm, dm_last):
    dm, old = cp.asarray(dm), cp.asarray(dm_last)
    x = mf.__dict__.get('_fastscfscreen_x')
    if x is None:
        try:
            s = cp.asarray(mf.get_ovlp())
            if s.ndim != 2 or s.shape[0] != s.shape[1] or s.dtype != cp.float64:
                return _dense_step(mf, dm, old)
            w, u = cp.linalg.eigh(s)
            x = mf.__dict__['_fastscfscreen_x'] = _root_from_eigenpairs(w, u)
            del s, w, u
        except (AttributeError, TypeError, ValueError, NotImplementedError, cp.linalg.LinAlgError):
            # Nonstandard SCF objects can have no molecular overlap matrix.
            x = mf.__dict__['_fastscfscreen_x'] = False
    if (x is False or dm.shape != old.shape or dm.ndim not in (2, 3)
            or x.shape != dm.shape[-2:] or dm.dtype != cp.float64):
        return _dense_step(mf, dm, old)
    maximum = cp.asarray(0.)
    for current, previous in zip(dm.reshape(-1, *x.shape), old.reshape(-1, *x.shape)):
        delta = current - previous
        for start in range(0, len(x), BLOCK_ROWS):
            values = (x[start:start+BLOCK_ROWS] @ delta) @ x
            cp.abs(values, out=values)
            maximum = cp.maximum(maximum, values.max())
            del values
        del delta
    return float(maximum)


def _step(mf, dm, dm_last):
    if BLOCK_ROWS:
        return _blocked_step(mf, dm, dm_last)
    return _dense_step(mf, dm, dm_last)


def _wrap_get_veff(get_veff):
    @functools.wraps(get_veff)
    def run(mf, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        if (getattr(mf, '_fastscfscreen_tight_only', False)
                or not getattr(mf, 'direct_scf', True)
                or getattr(mf, 'with_df', None) is not None):
            return get_veff(mf, mol, dm, dm_last, vhf_last, hermi)
        incremental = (dm_last is not None and vhf_last is not None
                       and not isinstance(dm_last, (int, float)))
        if not incremental:
            # the first build of a run (or a caller's own full build); the
            # overlap is taken again, since the molecule may have moved
            mf.__dict__['_fastscfscreen_phase'] = 'loose'
            mf.__dict__['_fastscfscreen_nloose'] = 0
            mf.__dict__.pop('_fastscfscreen_x', None)
            STATS['tight_builds'] += 1
            return get_veff(mf, mol, dm, dm_last, vhf_last, hermi)
        phase = mf.__dict__.get('_fastscfscreen_phase', 'tight')
        if phase == 'loose':
            nloose = mf.__dict__.get('_fastscfscreen_nloose', 0)
            capped = nloose >= MAX_LOOSE
            if capped or _step(mf, dm, dm_last) < SWITCH:
                mf.__dict__['_fastscfscreen_phase'] = 'tight'
                mf.__dict__.pop('_fastscfscreen_x', None)
                STATS['rebuilds'] += 1
                STATS['capped'] += int(capped)
                return get_veff(mf, mol, dm, None, None, hermi)
            mf.__dict__['_fastscfscreen_nloose'] = nloose + 1
            STATS['loose_builds'] += 1
            tight = mf.direct_scf_tol
            mf.direct_scf_tol = max(tight, LOOSE)
            for opt in _opts(mf):
                opt.direct_scf_tol = max(tight, LOOSE)
            try:
                return get_veff(mf, mol, dm, dm_last, vhf_last, hermi)
            finally:
                # including any option object built during the call
                mf.direct_scf_tol = tight
                for opt in _opts(mf):
                    opt.direct_scf_tol = tight
        STATS['tight_builds'] += 1
        return get_veff(mf, mol, dm, dm_last, vhf_last, hermi)
    return run


_PATCHED = False


def apply_patch():
    global _PATCHED
    if _PATCHED or _OFF:
        return
    from gpu4pyscf.dft import rks, uks
    from gpu4pyscf.scf import hf, uhf
    import gpu4pyscf
    if BLOCK_ROWS and gpu4pyscf.__version__ == '1.8.1':
        hf.SCF.check_linear_dependency = _wrap_overlap_check(hf.SCF.check_linear_dependency)
    for cls in (rks.RKS, uks.UKS, hf.SCF, hf.RHF, uhf.UHF):
        if 'get_veff' in cls.__dict__:
            cls._get_veff_fastscfscreen_orig = cls.__dict__['get_veff']
            cls.get_veff = _wrap_get_veff(cls.__dict__['get_veff'])
    _PATCHED = True


apply_patch()
