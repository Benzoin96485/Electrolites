"""Fifth-order Møller–Plesset energies and analytic gradients (D08).

    from electrolites import mp5
    result = mp5.kernel(mf, frozen=1, gradient=True)
    print(result.e_tot, result.increments, result.de)

The 2n+1 energy needs first-order doubles and second-order singles,
doubles and triples. Disconnected quadruples enter only through products
of two doubles. See docs/M5_MP5.md for equations, cost and checks.
"""

from dataclasses import dataclass
from math import fsum, prod
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np
from pyscf import df
from pyscf.data import nist

from . import cc_family as cf
from . import cc_family_grad as cg
from ._mp5_moments import Space
from ._population import host

__all__ = ["Result", "kernel"]


@dataclass
class Result:
    """The energy includes all increments through fifth order in Eh.

    `parts` splits fourth and fifth order by excitation rank.
    `dm1` holds relaxed alpha and beta AO densities. `dipole` is the
    permanent dipole in Debye, `de` the total gradient in Eh/bohr,
    `e_density` the reconstructed correlation energy. `residual` is
    the norm of the preconditioned orbital-response residual.
    """

    e_hf: float
    parts: dict[str, float]
    backend: str
    gap: float
    estimated_bytes: int
    de: np.ndarray | None = None
    dm1: np.ndarray | None = None
    dipole: np.ndarray | None = None
    e_density: float | None = None
    residual: float | None = None
    converged: bool = True

    @property
    def e_corr(self):
        return fsum(self.parts.values())

    @property
    def e_tot(self):
        return self.e_hf + self.e_corr

    @property
    def increments(self):
        """Correlation contributions e2, e3, e4 and e5 in Eh."""
        return {
            key: fsum(x for k, x in self.parts.items() if k.startswith(key))
            for key in ("e2", "e3", "e4", "e5")
        }


def _estimate(space, nao, naux, density):
    """Additional array storage estimates for contraction and AO stages."""
    h = sum(map(prod, space.eri_shapes.values()))
    t = sum(map(prod, space.shapes.values()))
    peak = max(
        max(map(prod, space.shapes.values()), default=0),
        max(map(prod, space.eri_shapes.values()), default=0),
    )
    tensor = (2 if density else 1) * (h + t) + 10 * peak
    if naux is None:
        pair = nao * (nao + 1) // 2
        packed = (1 if space.restricted else 3) * pair**2
        ao = (12 if space.restricted else 16) * pair**2 if density else 2 * packed + nao**4
    else:
        packed = (1 if space.restricted else 2) * naux * nao**2
        ao = (10 if density else 4) * packed + 5 * naux**2
    return int(8 * max(tensor + packed, ao + h)), int(8 * tensor)


def _reference(mf, frozen):
    if getattr(mf, "with_x2c", None) is not None:
        raise NotImplementedError("MP5 requires a nonrelativistic HF reference")
    if isinstance(frozen, bool) or not isinstance(frozen, Integral) or frozen < 0:
        raise ValueError("frozen must count doubly occupied core orbitals")
    _, c, eps, occ, restricted = cf._reference(mf, 0)
    if frozen > min(occ) or 2 * frozen >= sum(occ):
        raise ValueError("frozen must leave at least one active electron")
    if not np.isfinite(float(mf.e_tot)):
        raise ValueError("nonfinite reference energy")
    overlap = mf.get_ovlp()
    gap = np.inf
    for a, e, n in zip(c, eps, occ):
        if not np.isfinite(e).all():
            raise ValueError("nonfinite Fock diagonal")
        s = a.T @ overlap @ a
        if abs(s - np.eye(len(s))).max() > 1e-7:
            raise ValueError("MP5 requires orthonormal orbitals")
        if 0 < n < len(e):
            gap = min(gap, float(e[n:].min() - e[:n].max()))
    if gap <= 1e-9:
        raise ValueError("MP5 requires positive occupied-virtual HF gaps")
    return SimpleNamespace(
        mol=mf.mol,
        c=c,
        eps=eps,
        nocc=occ,
        frozen=int(frozen),
        restricted=restricted,
        gap=gap,
    )


def _integrals(mf, ref, space, auxbasis, density):
    """Return the active ERIs and retain full fitted factors for response."""
    nf = ref.frozen
    if auxbasis is None:
        c = [x[:, nf:] for x in ref.c]
        return cf._integrals(mf, np, c, space.nocc, ref.restricted, None)
    ints = cf._Fitted(ref.mol, auxbasis, ref.c, ref.nocc, ref.restricted)
    if density and ints.b[0].shape[-1] != ref.auxmol.nao:
        raise ValueError("MP5 gradients need a linearly independent auxiliary basis")
    ref.b = ints.b
    ints.b = [x[nf:, nf:] for x in ints.b]
    ints.nocc, ints.nmo = space.nocc, tuple(n - nf for n in ints.nmo)
    return ints


def _orbital_response(mf, ref, oo, vv, x, tol):
    """Frozen-active stationarity followed by the HF Z-vector.

    Separate the frozen rows explicitly so a high-spin reference with
    all occupied beta orbitals frozen is a valid limiting case.
    """
    nf = ref.frozen
    expand = []
    for s in range(len(x)):
        e, n = ref.eps[s], ref.nocc[s]
        a = np.zeros((n, n))
        a[nf:, nf:] = oo[s]
        if n > nf > 0:
            gap = e[:nf, None] - e[nf:n]
            if abs(gap).min() < 5e-4:
                raise ValueError("frozen and active occupied orbitals are nearly degenerate")
            diff = (x[s] - x[s].T)[:nf, nf:n]
            a[:nf, nf:n] = -0.5 * diff / gap
            a[nf:n, :nf] = a[:nf, nf:n].T
        expand.append(a)
    full = SimpleNamespace(**{**vars(ref), "frozen": 0})
    return cg._relax(mf, full, expand, vv, x, True, tol)


def _properties(mf, ref, ints, moments, result, gradient, z_tol):
    """AO derivatives at fixed MOs and contraction with the HF response."""
    mol, nf, restricted = ref.mol, ref.frozen, ref.restricted
    weight = 2 if restricted else 1
    c = ref.c[: 1 if restricted else 2]
    if ref.auxmol is None:
        bar = cg._ExactBar(ints, restricted)
    else:
        bar = cg._FittedBar(ints.b, restricted)
    add = cg._adder(SimpleNamespace(ints=ints, nocc=ints.nocc), bar)
    for key, g in moments.blocks.items():
        s, u = int(key[0].isupper()), int(key[2].isupper())
        add(s, key[:2].lower(), u, key[2:].lower(), host(g))
    moments.blocks.clear()
    oo = [host(a) for a in moments.oo]
    vv = [host(a) for a in moments.vv]
    if ref.auxmol is None:
        two = cg._ExactDerivative(mol, bar, c, nf)
    else:
        two = cg._FittedDerivative(mol, ref.auxmol, bar, ref.b, c, nf)
    x, de, e = two.contract(gradient)
    for o, v, eps, n in zip(oo, vv, ref.eps, ref.nocc):
        e += eps[nf:n] @ o.diagonal() + eps[n:] @ v.diagonal()
    result.e_density = float(e)
    d, total, residual = _orbital_response(mf, ref, oo, vv, x, z_tol)
    result.residual = residual
    result.converged = residual <= z_tol
    dm = np.array([a @ z @ a.T for a, z in zip(c, d)] * weight)
    p = np.array([a[:, :n] @ a[:, :n].T for a, n in zip(ref.c, ref.nocc)])
    result.dm1 = p + dm
    mu = mol.atom_charges() @ mol.atom_coords() - np.einsum(
        "xij,ji->x", mol.intor_symmetric("int1e_r"), result.dm1.sum(0)
    )
    result.dipole = mu * nist.AU2DEBYE
    if gradient:
        w = 0.0
        for a, n, eps, g in zip(c, ref.nocc, ref.eps, total):
            w += weight * ((a[:, :n] * eps[:n]) @ a[:, :n].T + 0.25 * a @ (g + g.T) @ a.T)
        result.de = de + cg._separable_gradient(mf, ref, p, dm, w)


def kernel(
    mf,
    *,
    frozen=0,
    auxbasis=None,
    gradient=False,
    density=False,
    backend="auto",
    max_memory=None,
    z_tol=1e-9,
):
    """Compute MP5 for a converged, canonical molecular RHF or UHF.

    `frozen` counts the lowest occupied spatial orbitals of each spin.
    `auxbasis` optionally fits the correlation integrals independently
    of the SCF. `density=True` relaxes the AO density and dipole.
    `gradient=True` also computes the analytic total energy gradient.

    `backend` selects NumPy ("cpu") or CuPy ("gpu") for the amplitude
    and integral derivative contractions. "auto" uses the reference
    array type. The AO and CPHF steps run on the CPU. `max_memory` is
    the array budget in decimal MB, defaulting to mf.max_memory.
    """
    if backend not in ("auto", "cpu", "gpu"):
        raise ValueError("backend must be auto, cpu or gpu")
    if not isinstance(gradient, bool) or not isinstance(density, bool):
        raise TypeError("gradient and density must be bool")
    if max_memory is None:
        max_memory = mf.max_memory
    for key, value in (("z_tol", z_tol), ("max_memory", max_memory)):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < np.inf:
            raise ValueError(f"{key} must be finite and positive")
    density = gradient or density
    on_device = hasattr(mf.mo_coeff, "__cuda_array_interface__")
    if isinstance(mf.mo_coeff, (tuple, list)):
        on_device = hasattr(mf.mo_coeff[0], "__cuda_array_interface__")
    if backend == "auto":
        backend = "gpu" if on_device else "cpu"
    if on_device:
        mf = mf.to_cpu()
    ref = _reference(mf, frozen)
    nocc = tuple(n - ref.frozen for n in ref.nocc)
    nvir = tuple(len(e) - n for e, n in zip(ref.eps, ref.nocc))
    space = Space(nocc, nvir, ref.restricted)
    ref.auxmol = df.make_auxmol(ref.mol, auxbasis) if auxbasis is not None else None
    estimate, device = _estimate(space, ref.mol.nao, ref.auxmol and ref.auxmol.nao, density)
    if estimate > 1e6 * max_memory:
        raise MemoryError(f"MP5 estimate {estimate / 1e6:.1f} MB exceeds {max_memory} MB")
    if backend == "gpu":
        import cupy as xp

        if device > xp.cuda.runtime.memGetInfo()[0] + xp.get_default_memory_pool().free_bytes():
            raise MemoryError(f"MP5 device estimate {device / 1e6:.1f} MB exceeds available memory")
    else:
        xp = np
    ints = _integrals(mf, ref, space, auxbasis, density)
    eps = [xp.asarray(e[ref.frozen :]) for e in ref.eps]
    eri = {key: xp.asarray(ints.block(key)) for key in space.eri_shapes}
    moments = space.compute(xp, eps, eri, density)
    del eri
    result = Result(float(mf.e_tot), moments.parts, backend, ref.gap, estimate)
    if not np.isfinite(result.e_corr):
        raise ArithmeticError("nonfinite MP5 correction")
    if density:
        _properties(mf, ref, ints, moments, result, gradient, z_tol)
    return result
