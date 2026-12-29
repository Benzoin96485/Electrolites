"""Audit projected H with ordered hole pairs and unsymmetrized amplitudes.

Use the local solver only for the chosen orbitals, surviving pairs and
their PNO spans. Independently rebuild the projected equations from a
dense AO fit, rotate every span and solve all ordered pairs.

python benchmarks/dlpno_nevpt2_ordered.py
python benchmarks/dlpno_nevpt2_ordered.py --suite water81 --memory 8500
"""

import argparse

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from electrolites._nevpt2_domains import Exchange
from electrolites.dlpno_nevpt2 import dlpno_nevpt2

if __package__:
    from . import dlpno_nevpt2_presets as archive
    from .dlpno_nevpt2_bound import projected_fock
else:
    import dlpno_nevpt2_presets as archive
    from dlpno_nevpt2_bound import projected_fock


def sources(mc, result, fv, mkn, seed):
    """Get unsymmetrized K_ij(ab) and non-diagonal virtual Fock blocks."""
    c = result.localized
    nc = c.shape[1]
    a = mc.mo_coeff[:, mc.ncore : mc.ncore + mc.ncas]
    v = mc.mo_coeff[:, mc.ncore + mc.ncas :]
    local = Exchange(
        mc.mol,
        mc.mol.intor_symmetric("int1e_ovlp"),
        np.column_stack([c, a]),
        nc,
        archive.JK_AUX,
        mkn,
        mc.max_memory / 2,
    )
    rng = np.random.default_rng(seed)
    spaces, focks, rhs = {}, {}, {}
    for (i, j), (_, r) in result.ranks["H"].items():
        if not r:
            continue
        p = result.spaces["H", (i, j)]
        if p.shape[1] != r or np.max(abs(p.T @ p - np.eye(r))) > 1e-9:
            raise ArithmeticError("inconsistent projected H space")
        if seed is not None:
            p = p @ np.linalg.qr(rng.normal(size=(r, r)))[0]
        keys = (i, j) if i != j else (i, nc)
        k = local([i], [j], v @ p, keys)[0, 0]
        spaces[i, j] = spaces[j, i] = p
        focks[i, j] = focks[j, i] = p.T @ fv @ p
        rhs[i, j] = k
        if i != j:
            rhs[j, i] = k.T
    if not rhs:
        raise ArithmeticError("no nonempty H space")
    return spaces, focks, rhs


def solve_ordered(fc, spaces, focks, rhs, cutoff, overlap_mb=128):
    """Return E, norm and true residual from the ordered-pair equations.

    For each directed pair, either hole can change to any other retained
    hole. There are no parity signs or multiplicity factors. The virtual
    Fock matrices can be non-diagonal. Cache only the overlaps that fit.
    """
    sections = {}
    offset = 0
    for key, k in rhs.items():
        sections[key] = slice(offset, offset + k.size)
        offset += k.size

    def split(x):
        return {key: x[sl].reshape(rhs[key].shape) for key, sl in sections.items()}

    coupling = fc.copy()
    coupling[abs(fc) < cutoff] = 0.0
    np.fill_diagonal(coupling, 0.0)
    active = [np.flatnonzero(row) for row in coupling]
    edges, overlaps = [], {}
    used = 0
    local, eig = {}, {}
    for i, j in sections:
        key = (i, j)
        f = focks[key] - 0.5 * (fc[i, i] + fc[j, j]) * np.eye(len(rhs[key]))
        local[key] = f
        e, u = np.linalg.eigh(f)
        if e.min() <= 0:
            raise ValueError("nonpositive virtual preconditioner")
        eig[key] = u, 1 / (e[:, None] + e)
        neighbors = [((k, j), fc[i, k]) for k in active[i]] + [
            ((i, k), fc[j, k]) for k in active[j]
        ]
        for other, weight in neighbors:
            if other not in sections:
                continue
            target, source = spaces[key], spaces[other]
            pair = id(target), id(source)
            s = overlaps.get(pair)
            if (
                s is None
                and used + 8 * target.shape[1] * source.shape[1] <= overlap_mb * 1e6
            ):
                s = target.T @ source
                overlaps[pair] = s
                overlaps[pair[::-1]] = s.T
                used += s.nbytes
            edges.append((key, other, weight, s))

    def apply(x):
        t = split(x)
        y = np.empty_like(x)
        blocks = split(y)
        for key, f in local.items():
            blocks[key][:] = f @ t[key] + t[key] @ f.T
        for key, other, weight, s in edges:
            if s is None:
                s = spaces[key].T @ spaces[other]
            blocks[key] -= weight * (s @ t[other] @ s.T)
        return y

    def precondition(x):
        y = np.empty_like(x)
        out = split(y)
        for key, block in split(x).items():
            u, d = eig[key]
            out[key][:] = u @ (d * (u.T @ block @ u)) @ u.T
        return y

    b = np.concatenate([k.ravel() for k in rhs.values()])
    a = LinearOperator((offset, offset), matvec=apply, dtype=float)
    m = LinearOperator(a.shape, matvec=precondition, dtype=float)
    x, info = cg(a, -b, x0=-(m @ b), M=m, rtol=0.0, atol=1e-12, maxiter=100)
    resid = np.linalg.norm(a @ x + b)
    if info or not resid < 2e-12:
        raise ArithmeticError(f"ordered H failed to converge ({info}, {resid:g})")
    t = split(x)
    energy = norm2 = asymmetry = 0.0
    for (i, j), v in t.items():
        z = 2 * v - v.T
        energy += np.vdot(rhs[i, j], z)
        norm2 += np.vdot(v, z)
        asymmetry = max(asymmetry, np.max(abs(v - t[j, i].T)))
    if not asymmetry < 1e-11:
        raise ArithmeticError("inconsistent transposed ordered pair amplitudes")
    return dict(
        ordered_entries=offset,
        links=len(edges),
        overlap_bytes=used,
        projected=float(energy),
        norm=float(np.sqrt(norm2)),
        residual=float(resid),
        transpose_error=float(asymmetry),
    )


def audit(mc, result, mkn=1e-3, cutoff=1e-5, seed=720):
    fc, fv = projected_fock(mc, result)
    data = solve_ordered(fc, *sources(mc, result, fv, mkn, seed), cutoff)
    delta = data["projected"] - result.projected["H"]
    if not abs(delta) < 1e-9:
        raise ArithmeticError(f"ordered and packed H differ by {delta:g} Eh")
    norm2_delta = data["norm"] ** 2 - result.norm_class["H"]
    if not abs(norm2_delta) < 1e-9:
        raise ArithmeticError(f"ordered and packed H norms differ by {norm2_delta:g}")
    return dict(data, difference=delta, squared_norm_difference=norm2_delta)


def verify(mc, case, label, tag, backend, sizes, check_host):
    options = archive.water.options(tag)
    plans = [(backend, size) for size in sizes]
    if backend is not None and check_host:
        plans.insert(0, (None, 0.0))
    reference = None
    for mode, size in plans:
        result = dlpno_nevpt2(
            mc,
            nfrozen=case["nfrozen"],
            return_spaces=True,
            h_backend=mode,
            h_workspace_mb=size,
            **options,
        )
        if mode is not None and not result.h_plan.workspace_bytes <= size * 1e6:
            raise ArithmeticError("projected H arrays exceed the budget")
        print(label, tag, result.h_plan, result.timings, flush=True)
        if reference is None:
            reference = result
            data = audit(mc, result, options.get("t_cut_mkn", 1e-3))
            observed = case["results"][tag]["screen"]["H"]["projected"]
            print(
                label,
                tag,
                data,
                "ORCA H minus ordered",
                observed - data["projected"],
                flush=True,
            )
        else:
            delta = max(
                abs(result.e_corr - reference.e_corr),
                abs(result.norm - reference.norm),
                abs(result.projected["H"] - reference.projected["H"]),
                abs(result.norm_class["H"] - reference.norm_class["H"]),
            )
            if not delta < 1e-10 or reference.fock_links != result.fock_links:
                raise ArithmeticError("inconsistent projected H solve")
            print(label, tag, "maximum change", delta, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=["separation", "water", "water81"], default="separation"
    )
    parser.add_argument("--memory", type=int, default=4000)
    parser.add_argument("--h-backend", choices=("cpu", "gpu"))
    parser.add_argument("--workspace", nargs="+", type=float, default=[64])
    parser.add_argument("--check-host", action="store_true")
    args = parser.parse_args()
    records = archive.load_archive(args.suite)
    if args.suite == "separation":
        runs = {
            "x9.5": (
                "Default",
                "Projection",
                "ProjectionAll",
                "CompletePAO",
                "GlobalRank",
            )
        }
    else:
        runs = {label: ("Default",) for label in records}
    for label, tags in runs.items():
        case = records[label]
        mc = archive.reference(case, args.memory)
        for tag in tags:
            verify(
                mc, case, label, tag, args.h_backend, args.workspace, args.check_host
            )


if __name__ == "__main__":
    main()
