"""Opt-in rank check for molecular GPU4PySCF density-fitting metrics.

Activate with electrolites.patch('df_metric_guard') before building a DF
object, or ELECTROLITES_DF_METRIC_GUARD=1 and electrolites.patch_all().
The original, unshifted metric is used for every solve.  See
docs/DF_METRIC_GUARD.md for coverage and cost.
"""
from collections import Counter
import math

import cupy as cp
from gpu4pyscf.df import df, int3c2e_bdiv
from gpu4pyscf.df.grad import rhf as df_grad
from gpu4pyscf.lib.cusolver import LinAlgError

_potrf = df.cholesky
_get_jk = df.DF.get_jk
_counts = Counter()


def stats():
    """Process totals by decision, counting factorisations rather than SCF steps."""
    return dict(_counts)


def guarded_cholesky(metric):
    """Return the original factor or signal the existing filtered-eigen path.

    In exact arithmetic G - tau I is positive definite iff min eig(G) > tau.
    A small diagonal of L already suffices to reject G = L L* since
    sigma_min(L) <= min abs(diag(L)).  The converse does not hold.
    """
    tau = float(df.LINEAR_DEP_THR)
    if not math.isfinite(tau) or tau < 0:
        raise ValueError('DF metric cutoff must be finite and nonnegative')
    try:
        low = _potrf(metric)
    except LinAlgError:
        _counts['cd_failed'] += 1
        raise
    pivots = low.diagonal()
    if not bool(cp.isfinite(pivots).all()):
        raise ValueError('Nonfinite diagonal in DF metric factor')
    if float(cp.min(cp.abs(pivots))) <= math.sqrt(tau):
        _counts['small_pivot'] += 1
        raise LinAlgError('DF metric pivot at or below cutoff')
    if tau:
        probe = metric.copy(order='C')
        probe.ravel()[::len(probe) + 1] -= tau
        try:
            _potrf(probe)
        except LinAlgError:
            _counts['shift_failed'] += 1
            raise
    _counts['kept_cd'] += 1
    return low


def _get_jk_guarded(self, dm, hermi=1, with_j=True, with_k=True,
                    direct_scf_tol=None, omega=None):
    """Cover direct J, which bypasses the CDERI build entirely.

    GPU4PySCF's direct-J fallback solves the raw matrix.  On rejection use
    the filtered pseudoinverse instead, without materialising a CDERI.
    DF.reset() clears _cd_j2c including the rectangular eigen factor.
    """
    if not with_k and self._cderi is None:
        if self.intopt is None:
            self.build(build_cderi=False)
        if self._cd_j2c is None:
            metric = int3c2e_bdiv.int2c2e(self.auxmol)
            try:
                self._cd_j2c = guarded_cholesky(metric), 'cd'
            except LinAlgError:
                w, u = cp.linalg.eigh(metric)
                keep = w > df.LINEAR_DEP_THR
                factor = u[:, keep] / cp.sqrt(w[keep])
                self._cd_j2c = factor, 'ed'
        factor, tag = self._cd_j2c
        if tag == 'ed':
            opt = self.intopt
            rho = opt.contract_dm(opt.mol.apply_C_mat_CT(dm), hermi)
            rho = opt.auxmol.apply_CT_dot(rho, axis=-1)
            rho = (rho @ factor) @ factor.T.conj()
            vj = opt.contract_auxvec(opt.auxmol.apply_C_dot(rho, axis=-1))
            return opt.mol.apply_CT_mat_C(vj).reshape(dm.shape), None
    return _get_jk(self, dm, hermi, with_j, with_k, direct_scf_tol, omega)


# Restrict the patch to molecular DF.  Both the fast and stock CDERI builds
# look up df.cholesky at call time.  The gradient solver has its own alias.
df.cholesky = guarded_cholesky
df_grad.cholesky = guarded_cholesky
df.DF.get_jk = _get_jk_guarded
