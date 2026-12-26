"""Independent class H checks on six atoms with a complete auxiliary basis.

Form the raw three-centre integrals and solve the Coulomb system directly.
Build all ordered hole/particle tensors in the full virtual space. Compare
with the solver using packed spin channels, pair overlaps and RI blocks.
This diagnostic is intentionally limited to small references.
"""

import numpy as np
from pyscf import df, fci
from scipy.sparse.linalg import LinearOperator, cg

from electrolites.dlpno_nevpt2 import dlpno_nevpt2

if __package__:
    from . import dlpno_nevpt2_presets as archive
else:
    import dlpno_nevpt2_presets as archive

LABELS = ("x9.5", "swap-x9.5", "x8.0", "z7.0")
CONTROLS = ("Projection", "ProjectionAll", "CompletePAO", "ProjectionDIIS", "Full")


class OrderedH:
    """Independent spin-summed Dyall equation with both orders of every pair."""

    def __init__(self, mc, nfrozen):
        mol, mo = mc.mol, mc.mo_coeff
        if mol.nao > 60:
            raise ValueError("the explicit four-index control is for small systems")
        aux = df.addons.make_auxmol(mol, archive.JK_AUX)
        three = df.incore.aux_e2(mol, aux)
        pairs = np.einsum("mp,nq,mnP->pqP", mo, mo, three, optimize=True)
        pairs = pairs.reshape(-1, aux.nao)
        fitted = np.linalg.solve(aux.intor_symmetric("int2c2e"), pairs.T)
        eri = (pairs @ fitted).reshape((mo.shape[1],) * 4)
        density = np.zeros(eri.shape[:2])
        nc = mc.ncore
        act = slice(nc, nc + mc.ncas)
        density[:nc, :nc] = 2 * np.eye(nc)
        density[act, act] = fci.direct_spin1.make_rdm1(mc.ci, mc.ncas, mc.nelecas)
        f = (
            mo.T @ mc.get_hcore() @ mo
            + np.einsum("pqrs,rs->pq", eri, density)
            - 0.5 * np.einsum("prsq,rs->pq", eri, density)
        )
        core, vir = slice(nfrozen, nc), slice(nc + mc.ncas, None)
        self.fc = f[core, core]
        self.fv = f[vir, vir]
        self.k = eri[core, vir, core, vir].transpose(0, 2, 1, 3)
        self.core = mo[:, core]
        self.s = mol.intor_symmetric("int1e_ovlp")
        ec, u = np.linalg.eigh(self.fc)
        ev, v = np.linalg.eigh(self.fv)
        k = np.einsum("ijab,ik,jl,ac,bd->klcd", self.k, u, u, v, v, optimize=True)
        den = (
            ev[None, None, :, None]
            + ev[None, None, None, :]
            - ec[:, None, None, None]
            - ec[None, :, None, None]
        )
        self.gap = float(den.min())
        if not self.gap > 0:
            raise ArithmeticError("class H has a nonpositive denominator")
        self.energy = self._energy(k, -k / den)

    @staticmethod
    def _energy(k, t):
        return float(np.sum(k * (2 * t - t.swapaxes(2, 3))))

    def rank_loss(self, pao, pno):
        """Spin-summed PAO correction and contribution of empty PNO spaces."""
        if not np.allclose(pao.localized, pno.localized, atol=1e-11, rtol=0):
            raise ArithmeticError("different local orbitals in the rank comparison")
        rotate = self.core.T @ self.s @ pao.localized
        fc = rotate.T @ self.fc @ rotate
        k = np.einsum("ki,lj,klab->ijab", rotate, rotate, self.k, optimize=True)
        full = np.zeros_like(k)
        reduced = np.zeros_like(k)
        empty = np.zeros_like(k)
        for i, j in np.ndindex(k.shape[:2]):
            key = ("H", tuple(sorted((i, j))))
            p = pao.spaces[key]
            eps = np.diag(p.T @ self.fv @ p)
            den = eps[:, None] + eps - fc[i, i] - fc[j, j]
            full[i, j] = -p @ ((p.T @ k[i, j] @ p) / den) @ p.T
            q = pno.spaces.get(key)
            if q is None:
                empty[i, j] = full[i, j]
            else:
                projector = q @ q.T
                reduced[i, j] = projector @ full[i, j] @ projector
        return self._energy(k, full - reduced), self._energy(k, empty)

    def project(self, result, cutoff=1e-5, level_shift=0.2):
        """Apply the full ordered Fock sum before restricting to pair spaces."""
        c = result.localized
        rotate = self.core.T @ self.s @ c
        fc = rotate.T @ self.fc @ rotate
        if not np.allclose(fc, result.fock_core, rtol=0, atol=1e-10):
            raise ArithmeticError("inconsistent localized Fock matrix")
        delta = np.where(abs(fc) < cutoff, fc, 0)
        np.fill_diagonal(delta, 0.0)
        d = 2 * float(np.linalg.norm(delta, ord=np.inf))
        if self.gap <= d:
            raise ArithmeticError("inconclusive screened denominator")
        floor = self.energy / (1 - d / self.gap)
        fc -= delta
        k = np.einsum("ki,lj,klab->ijab", rotate, rotate, self.k, optimize=True)
        n = len(fc)
        cursor = 0
        blocks = []
        diag = []
        for i, j in np.ndindex(n, n):
            key = tuple(sorted((i, j)))
            p = result.spaces.get(("H", key))
            if p is None:
                continue
            if not np.allclose(p.T @ p, np.eye(p.shape[1]), rtol=0, atol=1e-9):
                raise ArithmeticError("nonorthogonal external basis")
            eps = np.diag(p.T @ self.fv @ p)
            dp = eps[:, None] + eps - fc[i, i] - fc[j, j]
            blocks.append((i, j, p, slice(cursor, cursor + dp.size)))
            diag.append(dp.ravel())
            cursor += dp.size
        diagonal = np.hstack(diag)

        def expand(x):
            t = np.zeros_like(k)
            for i, j, p, sl in blocks:
                t[i, j] = p @ x[sl].reshape(p.shape[1], -1) @ p.T
            return t

        def restrict(y):
            return np.concatenate(
                [(p.T @ y[i, j] @ p).ravel() for i, j, p, _ in blocks]
            )

        def action(x):
            t = expand(x)
            y = self.fv @ t + t @ self.fv
            y -= np.einsum("ik,kjab->ijab", fc, t)
            y -= np.einsum("jk,ikab->ijab", fc, t)
            return restrict(y)

        dim = (cursor, cursor)
        op = LinearOperator(dim, action, dtype=float)
        inv = LinearOperator(dim, lambda x: x / diagonal, dtype=float)
        rhs = -restrict(k)
        x0 = rhs / diagonal
        residual = action(x0) - rhs
        first = x0 - residual / (diagonal + level_shift)
        x, info = cg(op, rhs, x0=x0, M=inv, rtol=0.0, atol=1e-13, maxiter=100)
        norm = np.linalg.norm(action(x) - rhs)
        energy = self._energy(k, expand(x))
        if info != 0 or norm > 1e-11 or energy < floor - 1e-10:
            raise ArithmeticError("independent ordered-pair calculation failed")
        if abs(energy - result.projected["H"]) > 1e-10:
            raise ArithmeticError("packed and ordered class H energies disagree")
        return dict(
            ordered=energy,
            norm=float(norm),
            gap=self.gap,
            d=d,
            floor=floor,
            semicanonical=self._energy(k, expand(x0)),
            first=self._energy(k, expand(first)),
        )


def verify_permutation(data, d):
    case, swapped = (data[prefix + f"x{d:.1f}"] for prefix in ("", "swap-"))
    m = archive._molecule(case)
    s = m.intor_symmetric("int1e_ovlp")
    c = case["occupied"]
    order = np.r_[24:48, 0:24]
    p = swapped["occupied"][order]
    if abs(case["e0"] - swapped["e0"]) > 1e-8:
        raise ArithmeticError("fragment permutation changed the reference")
    error = 0.0
    for lo, hi in ((0, 2), (2, 8), (8, 10)):
        singular = np.linalg.svd(c[:, lo:hi].T @ s @ p[:, lo:hi], compute_uv=False)
        error = max(error, float(np.max(abs(singular - 1.0))))
    if error > 1e-8:
        raise ArithmeticError("fragment permutation changed a reference subspace")
    return error


def run(data):
    for d in (8.0, 9.5):
        print(d, "largest subspace singular value change", verify_permutation(data, d))
    for label in LABELS:
        case = data[label]
        mc = archive.reference(case)
        check = OrderedH(mc, case["nfrozen"])
        ref = case["results"]["FIC"]["terms"]["H"]
        print(
            label,
            "independent canonical H",
            check.energy,
            "minus ORCA",
            check.energy - ref,
        )
        if abs(check.energy - ref) > 1e-9:
            raise ArithmeticError("inconsistent canonical H comparison")
        if "GlobalRank" in case["results"]:
            pao, pno = (
                dlpno_nevpt2(mc, return_spaces=True, **archive.options(case, tag))
                for tag in ("ProjectionAll", "GlobalRank")
            )
            tail, empty = check.rank_loss(pao, pno)
            ordered = check.project(pno)["ordered"]
            h = case["results"]["GlobalRank"]["screen"]["H"]
            print(label, "GlobalRank", ordered, tail, empty, "ORCA", h, flush=True)
            if not (
                empty < -1e-8
                and abs(empty - sum(pno.zero_rank_h.values())) < 1e-11
                and abs(tail - pno.pno_tail["H"]) < 1e-11
                and abs(tail - h["pno"]) < 1e-10
                and abs(ordered + empty - h["projected"]) < 1e-10
            ):
                raise ArithmeticError("zero-rank H comparison changed")
        for tag in CONTROLS:
            if tag not in case["results"]:
                continue
            row = case["results"][tag]
            observed = row["screen"]["H"]
            r = dlpno_nevpt2(mc, return_spaces=True, **archive.options(case, tag))
            audit = check.project(r, level_shift=0 if tag == "ProjectionDIIS" else 0.2)
            print(label, tag, audit, "ORCA", observed, flush=True)
            if abs(observed["pno"]) > 1e-12 or r.pno_tail["H"] != 0:
                raise ArithmeticError("unexpected PNO tail")
            discrepancy = observed["projected"] - audit["ordered"]
            first_error = abs(observed["first"] - audit["first"])
            if tag in ("Projection", "ProjectionDIIS"):
                if not observed["projected"] < audit["floor"] - 1e-3:
                    raise ArithmeticError("expected ORCA 7.0.0 projection anomaly")
                if not r.diagonal_pao_additions or first_error < 1e-3:
                    raise ArithmeticError("expected a mismatch in the first H update")
            elif abs(discrepancy) > 1e-9 or first_error > 1e-9:
                raise ArithmeticError("unexpected control discrepancy")


if __name__ == "__main__":
    run(archive.load_archive("separation"))
