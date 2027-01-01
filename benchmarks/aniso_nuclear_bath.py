"""Compare a wavefunction bath and a 12-nucleus experiment to independent controls."""

import argparse
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares

from benchmarks.aniso_eseem import ISOTOPES, amidogen
from electrolites import aniso, aniso_hyperfine_epr as hf, pnmr
from electrolites import aniso_nuclear_bath as nb

# Abobeih et al., https://arxiv.org/abs/1801.01196, Supplementary Tables I, III, IV.
B = [0.0, 0.0, 0.0403553]
GC = 10.705 / nb.MU_N_MHZ_T
LARMOR = 0.432004
X = np.array([0.244, 0.247, 0.083, 2.0827, 0.1868, 0.1338])
Z = np.array([7.890, 6.582, 4.42, 0.230, 2.801, 1.826])
LATTICE = np.array([[2, 2, 0], [2, 2, 0], [2, 2, 4], [1, 1, 1], [1, 1, 3], [1, -3, 1]])


def dipoles_khz():
    n = np.ones(3) / np.sqrt(3)
    out = []
    for r in LATTICE * 3.5668 / 4:
        _, _, tensor = nb.dipolar_pairs([GC, GC], [np.zeros(3), r], secular_axis=n)[0]
        out.append(abs(n @ tensor @ n) / 2)
    return 1000 * np.array(out)


def diamond(x=X, z=Z):
    """Six independent pairs of actual spins, with antiparallel splittings X and Z."""
    sites, pairs = [], []
    for i, (coupling, gradient) in enumerate(zip(x, z, strict=True)):
        for sign in (1, -1):
            sites.append(nb.Site(0.5, GC, [[0.0, 0.0, 0.0], [0.0, 0.0, sign * gradient * 0.0005]]))
        pairs.append((2 * i, 2 * i + 1, coupling * 0.001 * np.array([1.0, 1.0, -2.0])))
    return nb.Bath(B, sites, pairs=pairs)


def pseudospins(tau_us, pulses):
    """Direct propagation of six 2D antiparallel subspaces for Eq. (6)."""
    response = 1.0
    for x, z in zip(X, Z, strict=True):
        a = np.array([[0.0, x], [x, 0.0]])
        half = [expm(-1j * np.pi * 1.0e-3 * tau_us * h) for h in (a, a + np.diag([z, -z]))]
        u = []
        for initial in range(2):
            state = np.eye(2)
            for j in range(pulses + 1):
                op = half[(j + initial) % 2]
                state = op @ state
                if 0 < j < pulses:
                    state = op @ state
            u.append(state)
        response *= 0.5 + np.trace(u[0] @ u[1].conj().T).real / 4
    return response


def read_measurements(path):
    """Read just the filled blue observations (no theory or fit lines) in Fig. 4b."""
    import pypdf

    if (
        sha256(path.read_bytes()).hexdigest()
        != "c6494c49516f932fe93886578f0aef00f1ef6498e9a03fd15b0cbeb63b6a2686"
    ):
        raise ValueError("use the documented arXiv manuscript for the coordinate calibration")
    form = pypdf.PdfReader(str(path)).pages[4]["/Resources"]["/XObject"]["/Im4"].get_data()
    markers = np.array(
        re.findall(rb"0.122 0.467 0.706 rg\s+q 1 0 0 1 ([\d.]+) ([\d.]+) cm", form), float
    )
    for pulses, count, subset, x0, x50, y06, y10 in (
        (16, 224, markers[:, 1] > 200, 249.3612, 278.7408, 250.1199, 332.5554),
        (32, 192, markers[:, 1] < 200, 248.6772, 282.9798, 72.8109, 162.0945),
    ):
        x, y = markers[subset].T
        tau = 50 * (x - x0) / (x50 - x0)
        # The PDF marker path starts at the bottom of each circle.
        fidelity = 0.6 + 0.4 * (y + 1.2455 - y06) / (y10 - y06)
        m = np.rint(tau * LARMOR)
        if len(tau) != count or len(np.unique(m)) != count or max(abs(tau - m / LARMOR)) > 0.05:
            raise ValueError("unexpected figure coordinates")
        yield pulses, m / LARMOR, fidelity


def signal(params, modulation, time_ms):
    amplitude, lifetime_ms, power = params
    return 0.5 + amplitude * modulation * np.exp(-((time_ms / lifetime_ms) ** power))


def rmse(a, b):
    return np.sqrt(np.mean(abs(a - b) ** 2))


def fits(path):
    # Also check the direct Ramsey-frequency inference for pair 4, whose gradient
    # the authors obtained by fitting the decoupling spectra instead.
    inferred = Z.copy()
    inferred[3] = np.sqrt(2.0843**2 - 2.0827**2)
    cases = [
        ("no pairs", diamond(), 1),
        ("pair 4 from splitting", diamond(z=inferred), 2),
        ("geometry", diamond(x=dipoles_khz()), 2),
        ("Table IV", diamond(), 2),
    ]
    measurements = list(read_measurements(path))
    for name, bath, order in cases:
        for pulses, tau, y in measurements:
            t = 2 * pulses * tau
            m = bath.coherence(t, pulses=pulses, order=order).real
            fit = least_squares(
                lambda p: signal(p, m, t * 0.001) - y,
                [0.5, 10.0, 2.0],
                bounds=([0.0, 0.01, 0.1], [1.0, 100.0, 10.0]),
            )
            if not fit.success:
                raise ArithmeticError("failed to fit the residual envelope")
            pred = signal(fit.x, m, t * 0.001)
            print(
                name,
                "N",
                pulses,
                len(tau),
                "A, T (ms), n",
                fit.x,
                "RMSE",
                rmse(y, pred),
                "Pearson",
                np.corrcoef(pred, y)[0, 1],
            )
            if pulses == 16:
                forward = fit.x * np.array([1.0, 2**0.799, 1.0])
            else:
                print("transfer N16 -> N32 RMSE", rmse(y, signal(forward, m, t * 0.001)))


def full_hahn(soc, field, times, transverse=True):
    """Independent 80-state propagation, swapping only the lowest two electronic roots."""
    model = aniso.SpinOrbitModel.from_qdpt(soc)
    h = np.diag(model.energies_cm) + aniso.MUB_CM * np.einsum("a,aij->ij", field, model.moment)
    e, v = np.linalg.eigh(h * hf.MHZ_PER_CM)
    e -= e[0]
    spin = aniso._spin(0.5)
    n = len(e)
    dim = 8
    local = []
    for k in range(3):
        local.append(
            np.array([np.kron(np.eye(2**k), np.kron(a, np.eye(2 ** (2 - k)))) for a in spin])
        )
    htot = np.kron(np.diag(e), np.eye(dim)).astype(complex)
    for k, iso in ISOTOPES.items():
        a = v.conj().T @ pnmr.cas_hyperfine(soc, k, iso.g_n) @ v
        if not transverse:
            a = np.array([np.diag(op.diagonal()) for op in a])
        for m in range(3):
            htot += np.kron(a[m] - np.eye(n) * field[m] * iso.g_n * nb.MU_N_MHZ_T, local[k][m])
    for i, j, tensor in nb.dipolar_pairs(
        [iso.g_n for iso in ISOTOPES.values()], soc.mol.atom_coords(unit="Angstrom")
    ):
        htot += np.kron(np.eye(n), np.einsum("ab,akl,bln->kn", tensor, local[i], local[j]))
    e, v = np.linalg.eigh(htot)
    start = np.zeros((len(e), dim), dtype=complex)
    start[:dim] = start[dim : 2 * dim] = np.eye(dim) / np.sqrt(2)
    ys = []
    for total_us in times:

        def interval(p):
            return v @ (np.exp(-1j * np.pi * total_us * e)[:, None] * (v.conj().T @ p))

        # Each column starts in a distinct nuclear basis state. An ideal
        # selective electron flip exchanges the first two blocks.
        p = interval(start)
        p[:dim], p[dim : 2 * dim] = -1j * p[dim : 2 * dim], -1j * p[:dim]
        p = interval(p)
        ys.append(2 * np.sum(p[dim : 2 * dim] * p[:dim].conj()) / dim)
    return np.array(ys)


def molecular():
    soc = amidogen()
    bath = nb.Bath.from_qdpt(soc, ISOTOPES, [0.15, -0.19, 0.24])
    print(
        "NH2 electronic gaps / MHz",
        bath.projection.gaps_mhz,
        "mixing diagnostics",
        bath.projection.ratios,
    )
    print(
        "dipolar singular values / kHz",
        [np.linalg.svd(j * 1.0e3, compute_uv=False) for j in bath.pairs.values()],
    )
    short = np.linspace(0.0, 0.5, 101)
    for scale in (1.0, 10.0, 50.0):
        field = np.array([0.15, -0.19, 0.24]) * scale
        projected = nb.Bath.from_qdpt(soc, ISOTOPES, field)
        ref = projected.coherence(short, order=None)
        print(
            "NH2 field",
            field,
            "mixing",
            projected.projection.ratios,
            "80-state errors with diagonal/full hyperfine",
            max(abs(full_hahn(soc, field, short, False) - ref)),
            max(abs(full_hahn(soc, field, short, True) - ref)),
        )
    t = np.linspace(0.0, 40.0, 1601)
    for n in (0, 1, 8):
        ref = bath.coherence(t, pulses=n, order=None)
        print(
            "NH2 pulses",
            n,
            "minimum |L|",
            min(abs(ref)),
            "CCE 1..3 max errors",
            [max(abs(bath.coherence(t, pulses=n, order=k) - ref)) for k in (1, 2, 3)],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nv", type=Path, help="Abobeih et al. arXiv preprint with SI")
    args = parser.parse_args()
    print("geometry |X|/2pi (kHz)", dipoles_khz())
    for n in (1, 3, 16, 32):
        delay = np.array([6.944, 62.5, 76.4, 111.0, 120.0, 171.2, 277.0])
        y = diamond().coherence(2 * n * delay, pulses=n)
        print(
            "N", n, "max error vs six pseudospins", max(abs(y - [pseudospins(t, n) for t in delay]))
        )
    if args.nv:
        fits(args.nv)
    molecular()


if __name__ == "__main__":
    main()
