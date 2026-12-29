"""Fifth-order Møller–Plesset energies and analytic gradients (D08).

    from electrolites import mp5
    result = mp5.kernel(mf, frozen=1, gradient=True)
    print(result.e_tot, result.increments, result.de)

The 2n+1 energy needs first-order doubles and second-order singles,
doubles and triples. Disconnected quadruples enter only through products
of two doubles. See docs/M5_MP5.md for equations, cost and checks.
"""

from dataclasses import dataclass
from math import fsum
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np
from pyscf import df
from pyscf.data import nist

from . import cc_family as cf
from . import cc_family_grad as cg
from ._mp5_moments import Space
from ._mp5_storage import Tiles, choose
from ._population import host

__all__ = ["Result", "kernel", "memory"]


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
    vvvv_block: int | None = None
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


def _options(frozen, gradient, density, vvvv_block):
    if isinstance(frozen, bool) or not isinstance(frozen, Integral) or frozen < 0:
        raise ValueError("frozen must count doubly occupied core orbitals")
    if not isinstance(gradient, bool) or not isinstance(density, bool):
        raise TypeError("gradient and density must be bool")
    if vvvv_block is not None and (
        isinstance(vvvv_block, bool) or not isinstance(vvvv_block, Integral) or vvvv_block < 1
    ):
        raise ValueError("vvvv_block must be a positive integer")


def _space(occ, nmo, restricted, frozen):
    if frozen > min(occ) or 2 * frozen >= sum(occ):
        raise ValueError("frozen must leave at least one active electron")
    nocc = tuple(int(n - frozen) for n in occ)
    nvir = tuple(int(m - n) for m, n in zip(nmo, occ))
    return Space(nocc, nvir, restricted)


def memory(mf, *, frozen=0, auxbasis=None, gradient=False, density=False, vvvv_block=None):
    """Estimate MP5 array storage in bytes without transforming integrals.

    The default estimates the full blocks. Use `vvvv_block=1` for
    the minimum streamed width. With no SCF orbitals yet, assume the
    full AO rank and electron counts of the reference.
    """
    _options(frozen, gradient, density, vvvv_block)
    mol = mf.mol
    restricted = not mf.istype("UHF")
    occ = getattr(mf, "nelec", None) or mol.nelec
    if mf.mo_coeff is None:
        nmo = (mol.nao,) * 2
    else:
        c = (mf.mo_coeff,) * 2 if restricted else mf.mo_coeff
        nmo = tuple(x.shape[1] for x in c)
        occupations = (mf.mo_occ,) * 2 if restricted else mf.mo_occ
        occ = tuple(np.count_nonzero(host(o)) for o in occupations)
    space = _space(occ, nmo, restricted, frozen)
    naux = df.make_auxmol(mol, auxbasis).nao if auxbasis is not None else None
    return choose(space, mol.nao, naux, density or gradient, vvvv_block, np.inf, np.inf).estimate


def _reference(mf, frozen):
    if getattr(mf, "with_x2c", None) is not None:
        raise NotImplementedError("MP5 requires a nonrelativistic HF reference")
    source = mf
    flip = False
    if mf.converged and mf.istype("UHF") and min(mf.mol.nelec) == 0:
        source = mf.copy()
        # PySCF's one-electron solver leaves virtuals canonical for h
        # only. Their mutual rotations have no effect on the HF state.
        if mf.mol.nelectron == 1:
            source.mo_energy, source.mo_coeff = mf.canonicalize(mf.mo_coeff, mf.mo_occ)
        # The common canonicalizer expects nonempty alpha occupations.
        flip = mf.mol.nelec[0] == 0
        if flip:
            source.mo_coeff = source.mo_coeff[::-1]
            source.mo_occ = source.mo_occ[::-1]
    _, c, eps, occ, restricted = cf._reference(source, 0)
    if flip:
        c, eps, occ = c[::-1], eps[::-1], occ[::-1]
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


def _bar(ref, ints):
    if ref.auxmol is None:
        return cg._ExactBar(ints, ref.restricted)
    return cg._FittedBar(ints.b, ref.restricted)


def _properties(mf, ref, ints, moments, result, gradient, z_tol, bar):
    """AO derivatives at fixed MOs and contraction with the HF response."""
    mol, nf, restricted = ref.mol, ref.frozen, ref.restricted
    weight = 2 if restricted else 1
    c = ref.c[: 1 if restricted else 2]
    if bar is None:
        bar = _bar(ref, ints)
    add = cg._adder(SimpleNamespace(ints=ints, nocc=ints.nocc), bar)
    for key, g in moments.blocks.items():
        s, u = int(key[0].isupper()), int(key[2].isupper())
        add(s, key[:2].lower(), u, key[2:].lower(), host(g) if ref.auxmol is None else g)
    moments.blocks.clear()
    oo = [host(a) for a in moments.oo]
    vv = [host(a) for a in moments.vv]
    if ref.auxmol is None:
        two = cg._ExactDerivative(mol, bar, c, nf)
    else:
        bar.y = [host(y) for y in bar.y]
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
    vvvv_block=None,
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
    `vvvv_block` sets an upper bound on the streamed virtual width.
    The default keeps full blocks when possible and tiles as needed.
    """
    if backend not in ("auto", "cpu", "gpu"):
        raise ValueError("backend must be auto, cpu or gpu")
    _options(frozen, gradient, density, vvvv_block)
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
    space = _space(ref.nocc, tuple(map(len, ref.eps)), ref.restricted, ref.frozen)
    ref.auxmol = df.make_auxmol(ref.mol, auxbasis) if auxbasis is not None else None
    device = np.inf
    if backend == "gpu":
        import cupy as xp

        device = xp.cuda.runtime.memGetInfo()[0] + xp.get_default_memory_pool().free_bytes()
    else:
        xp = np
    naux = ref.auxmol.nao if ref.auxmol is not None else None
    storage = choose(space, ref.mol.nao, naux, density, vvvv_block, 1e6 * max_memory, device)
    ints = _integrals(mf, ref, space, auxbasis, density)
    if naux is not None and backend == "gpu":
        # Retain the lower-rank factors on device. Construct the
        # four-index tiles and backpropagate to B without host traffic.
        bs = [xp.asarray(x) for x in ints.b[: 1 if ref.restricted else 2]]
        ints = cf._Factored(xp, bs * 2 if ref.restricted else bs, space.nocc)
    eps = [xp.asarray(e[ref.frozen :]) for e in ref.eps]
    bar = tiles = None
    if storage.width is not None:
        bar = _bar(ref, ints) if density else None
        tiles = Tiles(xp, ints, bar, storage)
    eri = {
        key: xp.asarray(ints.block(key))
        for key in space.eri_shapes
        if tiles is None or key.lower() != "vvvv"
    }
    moments = space.compute(xp, eps, eri, density, tiles)
    del eri
    result = Result(
        float(mf.e_tot), moments.parts, backend, ref.gap, storage.estimate, storage.width
    )
    if not np.isfinite(result.e_corr):
        raise ArithmeticError("nonfinite MP5 correction")
    if density:
        _properties(mf, ref, ints, moments, result, gradient, z_tol, bar)
    return result
