"""Independent Slater-Condon residual for the NH2 beta attachment comparison.

Run with `python -m benchmarks.eom_charged_determinants`. Requires numba.
The check uses a conventional UHF reference. No EOM or CC intermediates
enter the reference action. The largest basis here fits in 63 bits.
"""

from itertools import combinations
import argparse

import numpy as np
from numba import njit, types
from numba.typed import Dict
from pyscf import ao2mo, cc, gto, lib, scf
from pyscf.cc import addons, eom_gccsd, eom_uccsd

from benchmarks.eom_charged_orca import XYZ, STEP, SHIFTS
from electrolites import _charged_roots, eom_charged_grad


@njit
def _count(x):
    n = 0
    while x:
        x &= x - 1
        n += 1
    return n


@njit
def _sign(det, i):
    return 1 - 2 * (_count(det & ((1 << i) - 1)) % 2)


@njit
def _single(det, i, a):
    t = det ^ (1 << i)
    return t ^ (1 << a), _sign(det, i) * _sign(t, a)


@njit
def _double(det, i, j, a, b):
    t = det ^ (1 << i)
    u = t ^ (1 << j)
    v = u ^ (1 << b)
    return v ^ (1 << a), _sign(det, i) * _sign(t, j) * _sign(u, b) * _sign(v, a)


@njit
def _cluster(vec, nocc, rank, singles, doubles):
    """Apply T in determinant coordinates, truncating only unreachable ranks."""
    out = Dict.empty(types.int64, types.float64)
    ref = (1 << nocc) - 1
    for det, r in vec.items():
        room = rank - _count(ref & ~det)
        if room < 1:
            continue
        for i, a, t in singles:
            if (det >> i) & 1 and not (det >> a) & 1:
                d, p = _single(det, i, a)
                out[d] = out.get(d, 0.0) + p * t * r
        if room >= 2:
            for i, j, a, b, t in doubles:
                if ((det >> i) & (det >> j) & 1) and not (((det >> a) | (det >> b)) & 1):
                    d, p = _double(det, i, j, a, b)
                    out[d] = out.get(d, 0.0) + p * t * r
    return out


@njit
def _exp(vec, nocc, rank, singles, doubles, sign):
    """Evaluate the terminating excitation series through the given rank."""
    total = vec.copy()
    for k in range(1, rank + 1):
        vec = _cluster(vec, nocc, rank, singles, doubles)
        for det, r in vec.items():
            vec[det] = sign * r / k
            total[det] = total.get(det, 0.0) + vec[det]
    return total


@njit
def _hamiltonian(h, v, rows, vec):
    """Selected rows of H in an orthonormal spin determinant basis."""
    out = Dict.empty(types.int64, types.float64)
    for det in rows:
        occ = [i for i in range(len(h)) if (det >> i) & 1]
        vir = [i for i in range(len(h)) if not (det >> i) & 1]
        s = 0.0
        for i in occ:
            s += h[i, i]
            for j in occ:
                s += 0.5 * v[i, j, i, j]
        value = s * vec.get(det, 0.0)
        for ii, i in enumerate(occ):
            for a in vir:
                s = h[a, i]
                for j in occ:
                    s += v[a, j, i, j]
                if s:
                    d, p = _single(det, i, a)
                    value += p * s * vec.get(d, 0.0)
            for j in occ[:ii]:
                for aa, a in enumerate(vir):
                    for b in vir[:aa]:
                        s = v[a, b, i, j]
                        if s:
                            d, p = _double(det, i, j, a, b)
                            value += p * s * vec.get(d, 0.0)
        out[det] = value
    return out


def _transform(mc):
    """Active spin orbitals ordered by occupied/virtual and then alpha/beta."""
    mf, nf = mc._scf, mc.frozen or 0
    ca, cb = mc.mo_coeff[:, :, nf:]
    na, nb = mc.nocc
    c = np.hstack((ca[:, :na], cb[:, :nb], ca[:, na:], cb[:, nb:]))
    spin = np.repeat([0, 1, 0, 1], [na, nb, ca.shape[1] - na, cb.shape[1] - nb])
    n = len(spin)
    assert n <= 63
    core = mc.mo_coeff[:, :, :nf]
    f = mf.get_hcore() + mf.get_veff(dm=core @ core.transpose(0, 2, 1))
    h = np.zeros((n, n))
    for s in (0, 1):
        i = spin == s
        h[np.ix_(i, i)] = c[:, i].T @ f[s] @ c[:, i]
    eri = ao2mo.kernel(mf.mol, c, compact=False).reshape((n,) * 4)
    same = spin[:, None] == spin
    eri *= same[:, :, None, None] * same[None, None, :, :]
    v = (eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)).copy()
    t1, t2 = (addons.spatial2spin(a, spin) for a in (mc.t1, mc.t2))
    no, nv = t1.shape
    singles = [(i, no + a, t1[i, a]) for i in range(no) for a in range(nv) if t1[i, a]]
    doubles = [
        (i, j, no + a, no + b, t2[i, j, a, b])
        for i, j in combinations(range(no), 2)
        for a, b in combinations(range(nv), 2)
        if t2[i, j, a, b]
    ]
    return spin, h, v, singles, doubles


def _vector(a, b, nocc, spin, added):
    """Coefficients of a† and a†a†a including their determinant phases."""
    out = Dict.empty(types.int64, types.float64)
    ref = (1 << nocc) - 1
    for p in range(len(a)):
        if spin[p + nocc] == added:
            out[ref ^ (1 << (nocc + p))] = (-1.0) ** nocc * a[p]
    for i in range(nocc):
        for p, q in combinations(range(len(a)), 2):
            if spin[nocc + p] + spin[nocc + q] - spin[i] != added:
                continue
            # Destroy i, create q, then p. The two creation signs cancel.
            det = (ref ^ (1 << i)) | (1 << (nocc + p)) | (1 << (nocc + q))
            out[det] = (-1.0) ** i * b[i, p, q]
    return out


def _ground(orb, h, v, singles, doubles, no, energy):
    """Independent CCSD amplitudes and reference energy in the active space."""
    ref = (1 << no) - 1
    rows = Dict.empty(types.int64, types.float64)
    rows[ref] = 1.0
    # H can connect up to four holes to the projected doubles rows.
    ket = _exp(rows, no, 4, singles, doubles, 1.0)
    occ, vir = range(no), range(no, len(orb))
    for i in occ:
        for a in vir:
            if orb[i] == orb[a]:
                rows[ref ^ (1 << i) ^ (1 << a)] = 0.0
    for i, j in combinations(occ, 2):
        for a, b in combinations(vir, 2):
            if orb[i] + orb[j] == orb[a] + orb[b]:
                rows[ref ^ (1 << i) ^ (1 << j) ^ (1 << a) ^ (1 << b)] = 0.0
    out = _exp(_hamiltonian(h, v, rows, ket), no, 2, singles, doubles, -1.0)
    err = abs(out[ref] - energy)
    residual = np.linalg.norm([out[d] for d in rows if d != ref])
    print(
        f'CCSD rows {len(rows)} ket {len(ket)} energy error {err:.3e} '
        f'amplitude residual {residual:.3e}',
        flush=True,
    )
    assert err < 1e-10 and residual < 2e-8


def check(mc, spin, check_ground=False):
    """Compute the independent full EA right residual in one spin sector."""
    roots = _charged_roots.solve(mc, True, False, 'EA', spin, 1, 1e-12, mc.ao2mo())
    w = roots.energy[0]
    orb, h, v, singles, doubles = _transform(mc)
    no = sum(mc.nocc)
    ground = np.trace(h[:no, :no]) + 0.5 * np.einsum('ijij', v[:no, :no, :no, :no]) + mc.e_corr
    if check_ground:
        _ground(orb, h, v, singles, doubles, no, ground)
    a, b = (
        eom_uccsd.spatial2spin_ea(x, orb)
        for x in _charged_roots.unpack(mc, True, 'EA', roots.right[0])
    )
    rows = _vector(a, b, no, orb, int(spin == 'beta'))
    assert np.isclose(sum(x * x for x in rows.values()), 1.0, rtol=0, atol=1e-10)
    # H changes at most two occupations. The rows have zero or one
    # hole, hence terms above three holes in exp(T) cannot contribute.
    ket = _exp(rows, no, 3, singles, doubles, 1.0)
    acted = _hamiltonian(h, v, rows, ket)
    projected = _exp(acted, no, 1, singles, doubles, -1.0)
    r = np.array(list(rows.values()))
    y = np.array([projected[d] for d in rows]) - ground * r
    err = np.linalg.norm(y - w * r)

    # Also test PySCF's general spin-orbital action and its transpose.
    nf = mc.frozen or 0
    mf = mc._scf.to_ghf()
    gc = cc.GCCSD(mf, frozen=2 * nf)
    gspin = mf.mo_coeff.orbspin[2 * nf :]
    gc.t1, gc.t2 = (addons.spatial2spin(a, gspin) for a in (mc.t1, mc.t2))
    obj = eom_gccsd.EOMEA(gc)
    imds = obj.make_imds()

    def vector(v):
        return obj.amplitudes_to_vector(
            *(eom_uccsd.spatial2spin_ea(a, gspin) for a in _charged_roots.unpack(mc, True, 'EA', v))
        )

    dual, r1 = vector(roots.left[0]), vector(roots.right[0])
    assert abs(dual @ r1 - 1.0) < 1e-10
    gr = np.linalg.norm(obj.matvec(r1, imds=imds) - w * r1)
    gl = np.linalg.norm(obj.l_matvec(dual, imds=imds) - w * dual)
    print(
        f'EA {spin} frozen {nf} omega {w:.12f} rows {len(rows)} ket {len(ket)} '
        f'R.Hbar.R {r@y:.12f} determinant residual {err:.3e} '
        f'GCCSD right {gr:.3e} left {gl:.3e} singles {100*a@a:.6f}% '
        f'dominant amplitude {abs(a).max():.6f}',
        flush=True,
    )
    assert max(err, gr, gl) < 2e-8
    return mc.e_tot + r @ y


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', default='cc-pvdz')
    parser.add_argument('--all-electron', action='store_true')
    parser.add_argument('--alpha', action='store_true')
    parser.add_argument(
        '--check-ground',
        action='store_true',
        help='also verify the unperturbed ground-state amplitudes',
    )
    parser.add_argument(
        '--gradient',
        action='store_true',
        help='also check the nitrogen z derivative by five-point differences',
    )
    args = parser.parse_args()
    spin = 'alpha' if args.alpha else 'beta'

    def reference(order):
        xyz = XYZ.copy()
        xyz[0, 2] += order * STEP * lib.param.BOHR
        mol = gto.M(atom=list(zip('NHH', xyz)), basis=args.basis, spin=1, verbose=0)
        mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=180)
        mc = cc.UCCSD(mf, frozen=0 if args.all_electron else 1)
        mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 5e-11, 150
        mc.kernel()
        assert mf.converged and mc.converged
        return mc

    mc = reference(0)
    check(mc, spin, args.check_ground)
    if args.gradient:
        q = eom_charged_grad.kernel(mc, 'EA', spin=spin, z_tol=1e-10, relative=False)
        energies = [check(reference(i), spin) for i in SHIFTS]
        fd = np.dot([1.0, -8.0, 8.0, -1.0], energies) / (12 * STEP)
        print(
            f'N z gradient {q.gradient[0,2]:.12f} determinant FD {fd:.12f} '
            f'error {q.gradient[0,2]-fd:.3e}'
        )
        assert abs(q.gradient[0, 2] - fd) < 2e-8


if __name__ == '__main__':
    main()
