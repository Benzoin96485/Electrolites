"""Separate the class D pair list, the iterative solve and its reported tail.

For CH2 and one water, try every subset with the printed number of removed
holes. For the larger control restrict the candidates to complete waters.
This is a diagnostic inversion of the energy comparisons. The solver never
uses the inferred lists or corrections.
"""

from itertools import combinations

import numpy as np

from electrolites._nevpt2_domains import Domains, Exchange
from electrolites.dlpno_nevpt2 import _reference, dlpno_nevpt2

if __package__:
    from . import dlpno_nevpt2_presets as archive
else:
    import dlpno_nevpt2_presets as archive


class SingleHole:
    """Build the full virtual Fock sum for the retained D spaces."""

    def __init__(self, mc, nfrozen, result):
        _, s, _, a, v, h, _, fv, eqs, _ = _reference(
            mc, nfrozen, 0, False, 1e-6, 6, "cpu", {}, "energy", 0
        )
        c, fc = result.localized, result.fock_core
        nc, n = c.shape[1], a.shape[1]
        if nc > 40 or n != 2:
            raise ValueError("the dense D reference is for the small water controls")
        internal = np.column_stack([c, a])
        domains = Domains(mc.mol, s, internal, nc, v, fv, 0.01, 1e-5, 1e-8)
        # The production route can use a sparse RI table. Rebuild the
        # projected source from a dense raw table for this check.
        eri = Exchange(mc.mol, s, internal, nc, archive.JK_AUX, 1e-3, mc.max_memory)
        model = eqs["D"][0].model
        self.shifts = shifts = model.shifts
        self.tail = np.zeros(nc)
        basis, projected, labels = [], [], []
        for i in range(nc):
            pao = domains(i, nc)
            ext = np.column_stack([a, v @ pao.u])
            block = eri([i], range(nc, nc + n), ext, (i, nc))[0]
            direct = block[:, n:, :n].transpose(2, 0, 1)
            one = np.eye(n)[:, :, None] * (ext[:, n:].T @ h @ c[:, i]) / n
            exchange = block[:, :n, n:].transpose(1, 0, 2)
            source = np.stack([direct + one, exchange]).reshape(2 * n * n, -1)
            b = model.project @ source
            x0 = -b / (shifts[:, None] + pao.eps - fc[i, i])
            p = result.spaces["D", (i,)]
            reduced = pao.u.T @ p
            self.tail[i] = np.sum(b * x0) - np.sum((b @ reduced) * (x0 @ reduced))
            labels.extend([i] * p.shape[1])
            basis.append(p)
            projected.append(b @ reduced)
        self.i = ix = np.array(labels)
        self.b = np.column_stack(projected)
        all_p = np.column_stack(basis)
        mask = ix[:, None] == ix
        occ = fc[np.ix_(ix, ix)]
        screened = np.where(mask | (abs(occ) >= 1e-5), occ, 0.0)
        self.a = mask * (all_p.T @ fv @ all_p) - screened * (all_p.T @ all_p)
        # Methylene, then three atoms per water or a single helium atom.
        starts = mc.mol.aoslice_by_atom()[::3, 2]
        pop = np.add.reduceat(c * (s @ c), starts, axis=0)
        if min(pop.max(axis=0)) < 0.98:
            raise ArithmeticError("ambiguous inactive fragment labels")
        self.fragments = pop.argmax(axis=0)
        if abs(self.tail.sum() - result.pno_tail["D"]) > 1e-11:
            raise ArithmeticError("independent D PNO correction disagrees")
        if abs(self.energy(()) - result.e_class["D"]) > 1e-10:
            raise ArithmeticError("direct and local D solves disagree")

    def energy(self, omitted):
        keep = ~np.isin(self.i, omitted)
        a = self.a[np.ix_(keep, keep)]
        # Each internal eigenvector gives a different scalar shift of
        # the same projected virtual minus hole Fock operator.
        spectrum, u = np.linalg.eigh(a)
        d = spectrum + self.shifts[:, None]
        if not np.all(d > 0):
            raise ArithmeticError("indefinite projected D denominator")
        t = self.tail[~np.isin(np.arange(len(self.tail)), omitted)]
        return float(t.sum() - np.sum((self.b[:, keep] @ u) ** 2 / d))

    def candidates(self, n):
        if not 0 < n < len(self.fragments):
            raise ValueError("expected a nonempty proper subset of inactive holes")
        if len(self.fragments) <= 6:
            yield from combinations(range(len(self.fragments)), n)
        elif n % 4 == 0:
            for subset in combinations(range(1, max(self.fragments) + 1), n // 4):
                omit = tuple(np.flatnonzero(np.isin(self.fragments, subset)).tolist())
                if len(omit) != n:
                    raise ArithmeticError("unexpected orbital count in water")
                yield omit


def compare(case):
    mc = archive.reference(case)
    row = case["results"]["Default"]
    result = dlpno_nevpt2(mc, return_spaces=True, **archive.options(case, "Default"))
    h = SingleHole(mc, case["nfrozen"], result)
    expected = row["screen"]["D"]
    retained = row["terms"]["D"] - expected["tail"]
    ranked = sorted(
        (abs(h.energy(keys) - retained), keys)
        for keys in h.candidates(expected["skipped"])
    )
    if len(ranked) < 2:
        raise ArithmeticError("need at least two candidate subsets")
    print(
        "full",
        result.e_class["D"],
        "retained",
        retained,
        "omitted",
        ranked[0][1],
        "retained error",
        ranked[0][0],
        "next error",
        ranked[1][0],
        "reported tail",
        expected["tail"],
        flush=True,
    )
    return ranked


if __name__ == "__main__":
    systems = archive.load_archive("separation") | archive.load_archive("water")
    for label in ("x7.0", "y7.0", "u7.0", "x8.0", "x9.5", "CH2-W8"):
        print(label, end=" ", flush=True)
        ranked = compare(systems[label])
        if ranked[0][0] > 1e-11 or ranked[1][0] < 1e-8:
            raise ArithmeticError("unresolved D retained energy")
