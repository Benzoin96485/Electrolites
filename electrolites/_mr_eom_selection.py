"""Core and virtual selection for MR-EOM using active-containing doubles."""

from dataclasses import dataclass
from numbers import Real

import numpy as np
from pyscf import ao2mo, scf

from ._mr_eom_steps import _ekt


@dataclass(frozen=True)
class SelectionBlock:
    """Ascending selection density spectrum and the discarded prefix."""

    eigenvalues: np.ndarray
    cumulative_percent: np.ndarray
    discarded: int

    @property
    def kept(self):
        return len(self.eigenvalues) - self.discarded

    @property
    def discarded_percent(self):
        if not self.discarded:
            return 0.0
        return float(self.cumulative_percent[self.discarded - 1])


@dataclass(frozen=True)
class Selection:
    """Selected MOs including both the original and newly frozen core."""

    mo_coeff: np.ndarray
    frozen: int
    core: SelectionBlock
    virtual: SelectionBlock

    @property
    def ncorrelated(self):
        return self.mo_coeff.shape[1] - self.frozen


def check_space(nao, nc, na, nv, thresholds, memory):
    """Check storage before any multi-index integral transformations."""
    if not 1 <= na <= 7 or min(nc, nv) < 0:
        raise ValueError("Invalid orbital window for small-space MR-EOM")
    for cutoff in thresholds:
        if (
            not isinstance(cutoff, Real)
            or isinstance(cutoff, bool)
            or not 0 <= cutoff < 100
        ):
            raise ValueError("Selection thresholds must be percentages in [0, 100)")
    no = nc + na
    # Allow the integral, denominator, amplitude and exchange work arrays,
    # plus AO matrices. PySCF also receives max_memory for the AO transform.
    doubles = na * (nv * nv * no + nv * no * no + na * nc * nc)
    estimate = 8 * (4 * doubles + 12 * nao**2 + 5 * na**4)
    if not 0 < memory or estimate > memory * 1e6:
        raise MemoryError(
            f"MR-EOM selection needs about {estimate/1e6:.1f} MB "
            f"of array storage, max_memory is {memory} MB"
        )


def _density(primary, secondary):
    """Normalize contributions to equal trace as in Eqs. (3.182) and (3.183)."""
    a, b = np.trace(primary), np.trace(secondary)
    if a > 0 and b > 0:
        return primary + (a / b) * secondary
    # A missing channel carries no information. Use the one that exists.
    return primary if a > 0 else secondary


def _window(matrix, threshold):
    """Keep a degenerate eigenspace together if it straddles the threshold."""
    if not np.isfinite(matrix).all():
        raise ValueError("Nonfinite MR-EOM selection density")
    eig, u = np.linalg.eigh((matrix + matrix.T) * 0.5)
    scale = abs(eig).max(initial=0.0)
    if np.any(eig < -1e-9 * scale):
        raise ValueError("Indefinite MR-EOM selection density")
    eig = np.maximum(eig, 0.0)
    if not np.any(eig):
        return SelectionBlock(eig, np.zeros_like(eig), 0), u
    percent = np.cumsum(eig / scale)
    percent *= 100.0 / percent[-1]
    percent[-1] = 100.0
    # Preserve the strict cutoff when changing units or summing values
    # moves an exact boundary by a few floating-point ulps.
    margin = 8 * np.finfo(float).eps * len(eig) * threshold
    cut = int(np.searchsorted(percent, threshold - margin, side="left"))
    while cut and eig[cut] - eig[cut - 1] <= 1e-9 * scale:
        cut -= 1
    return SelectionBlock(eig, percent, cut), u


def _amplitudes(mol, mo, eps, memory, core_limit=None):
    """First-order tensor with axes (creation, creation, hole, hole)."""
    shape = tuple(x.shape[1] for x in mo)
    if 0 in shape:
        return np.empty(shape)
    a, b, i, j = eps
    gap = a[:, None, None, None] + b[None, :, None, None] - i[None, None, :, None] - j
    if core_limit is not None:
        gap[:, :, core_limit:, core_limit:] = 1.0
    if np.any(abs(gap) < 1e-9):
        raise ValueError("Degenerate EKT denominator in MR-EOM orbital selection")
    p, q, r, s = mo
    eri = ao2mo.general(mol, (p, r, q, s), compact=False, max_memory=memory)
    x = eri.reshape(len(a), len(i), len(b), len(j)).transpose(0, 2, 1, 3)
    amp = -x / gap
    if core_limit is not None:
        amp[:, :, core_limit:, core_limit:] = 0.0
    return amp


def _densities(t, s, u, nc):
    """Equations (3.182)–(3.185). t stores its first hole in the active set."""
    et = 2 * t - t.swapaxes(0, 1)
    es = 2 * s - s.swapaxes(2, 3)
    eu = 2 * u - u.swapaxes(2, 3)
    c = slice(None, nc)
    a = slice(nc, None)
    dt = np.einsum("abwi,abwj->ij", t[:, :, :, c], et[:, :, :, c])
    ds = np.einsum("awik,awjk->ij", s[:, :, c, :], es[:, :, c, :])
    ds += np.einsum("awki,awkj->ij", s[:, :, :, c], es[:, :, :, c])
    du = np.einsum("wxik,wxjk->ij", u, eu)
    vt = np.einsum("acwk,bcwk->ab", t, et)
    vt += np.einsum("cawi,cbwi->ab", t[:, :, :, c], et[:, :, :, c])
    vs = np.einsum("awik,bwik->ab", s[:, :, c, :], es[:, :, c, :])
    vs += np.einsum("awxi,bwxi->ab", s[:, :, a, c], es[:, :, a, c])
    return _density(dt, ds + du), _density(vt, vs)


def choose(mc, mo, frozen, core_h, dm, pair, w, thresholds):
    """Compute only the three required integral blocks in the EKT bases."""
    ncore, na = mc.ncore, mc.ncas
    nc = ncore - frozen
    inactive = mo[:, frozen:ncore]
    active = mo[:, ncore : ncore + na]
    virtual = mo[:, ncore + na :]
    j, k = scf.hf.get_jk(mc.mol, active @ dm @ active.T)
    fock = core_h + j - 0.5 * k
    ec, c = np.linalg.eigh(inactive.T @ fock @ inactive)
    ev, v = np.linalg.eigh(virtual.T @ fock @ virtual)
    inactive, virtual = inactive @ c, virtual @ v
    f = active.T @ fock @ active
    d = 0.5 * dm
    lam = (
        pair - np.einsum("pr,qs->pqrs", dm, dm) + 0.5 * np.einsum("ps,qr->pqrs", dm, dm)
    )
    removal = f @ d + 0.5 * np.einsum("itkl,jtkl->ij", w, lam)
    ei, i = _ekt(f, removal, d)
    eb, b = _ekt(f, f - removal, np.eye(na) - d)
    ip, ea = active @ i, active @ b
    occ = np.column_stack((inactive, ip))
    eo = np.r_[ec, ei]
    t = _amplitudes(
        mc.mol, (virtual, virtual, ip, occ), (ev, ev, ei, eo), mc.max_memory
    )
    s = _amplitudes(
        mc.mol, (virtual, ea, occ, occ), (ev, eb, eo, eo), mc.max_memory, nc
    )
    u = _amplitudes(
        mc.mol, (ea, ea, inactive, inactive), (eb, eb, ec, ec), mc.max_memory
    )
    dc, dv = _densities(t, s, u, nc)
    core, uc = _window(dc, thresholds[0])
    virt, uv = _window(dv, thresholds[1])
    # Preserve the original gauge exactly in any untouched subspace.
    kept = virtual @ uv[:, virt.discarded :] if virt.discarded else mo[:, ncore + na :]
    core_mo = inactive @ uc if core.discarded else mo[:, frozen:ncore]
    selected = np.column_stack((mo[:, :frozen], core_mo, active, kept))
    return Selection(selected, frozen + core.discarded, core, virt)
