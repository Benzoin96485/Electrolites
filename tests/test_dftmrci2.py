"""Perturbative selected CI, dense variational controls and root handling."""

from dataclasses import replace
import json

import numpy as np
import pytest

from benchmarks import dftmrci2_graci as bench
from electrolites import dftmrci as ci, dftmrci2 as pt


@pytest.fixture(scope="module")
def anchor():
    pytest.importorskip("numba")
    return bench.ref._native(bench.ref.MOLECULES["h4"])


def test_regularization_and_symmetric_denominators():
    e0 = np.array([0.04, -0.01, 0])
    diag = np.array([0, 1e-16, 1.0, 0.2])
    coupling = np.array(
        [[0.0, 0.0, 0.002], [0.01, 0.01, 0.012], [1.0, 0.3, 0.4], [0.005, 0.002, 0.0]]
    )
    for kind, b in [("isa", 0.005), ("sigmap", 0.025)]:
        h, first, suppressed = pt._effective(e0, diag, coupling, kind, b, 0.055)
        assert np.all(suppressed == [True, True, False, False])
        assert first[0, 2] == 0 and -1e-12 < first[1, 2] < 0
        expected = np.diag(e0)
        for row, energy in zip(coupling, diag):
            gap = e0 - energy
            if kind == "isa":
                v = np.array([1 / (d + b / d) if d else 0 for d in gap])
            else:
                v = np.array([-np.expm1(-((d / b) ** 2)) / d if d else 0 for d in gap])
            for i, j in np.ndindex((3, 3)):
                expected[i, j] += row[i] * row[j] * (v[i] + v[j]) / 2
        np.testing.assert_allclose(h, expected, atol=1e-14, rtol=0)
        np.testing.assert_array_equal(h, h.T)
        assert not pt._effective(e0, diag, coupling * 0, kind, b, 0.055)[2].any()


@pytest.mark.parametrize("spin", [0, 1, 2])
@pytest.mark.parametrize("reg", ["isa", "sigmap"])
def test_dense_partition_and_properties(anchor, spin, reg):
    roots = 1 if spin == 2 else 4
    opts = dict(spin=spin, nroots=roots, nmo=6, window=np.inf)
    actual = pt.kernel(anchor, 4, 4, **opts, nbuffer=3, regularizer=reg)
    full = ci.kernel(anchor, 4, 4, **opts, engine="links")
    np.testing.assert_array_equal(actual.configs, full.configs)
    h = full.space.matrix.toarray()
    nr = np.count_nonzero(full.space.csf_id < full.nref)
    e, u = np.linalg.eigh(h[:nr, :nr])
    e, u = e[: roots + 3], u[:, : roots + 3]
    b = h[nr:, :nr] @ u
    gap = e[None, :] - h.diagonal()[nr:, None]
    if reg == "isa":
        a = b / (gap + 0.005 / gap)
    else:
        a = b * (1 - np.exp(-((gap / 0.025) ** 2))) / gap
    hsmall = np.diag(e) + 0.5 * (a.T @ b + b.T @ a)
    val, mix = np.linalg.eigh(hsmall)
    raw = np.vstack((u, a)) @ mix[:, :roots]
    # Orthogonal polar factor of unit-length columns, computed via SVD.
    x, _, y = np.linalg.svd(raw / np.linalg.norm(raw, axis=0), full_matrices=False)
    polar = x @ y
    np.testing.assert_allclose(
        actual.e_tot, val[:roots] + anchor.e_tot, atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        abs(actual.coefficients.T @ polar), np.eye(roots), atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        actual.reference_weight, np.sum(polar[:nr] ** 2, axis=0), atol=1e-11
    )
    np.testing.assert_allclose(
        actual.q_norm, np.linalg.norm(raw[nr:], axis=0), atol=1e-10
    )
    assert actual.space.matrix is None
    assert len(actual.model_energies) == len(e)
    np.testing.assert_allclose(
        actual.effective @ actual.mixing,
        actual.mixing * actual.e_tot,
        atol=1e-11,
        rtol=0,
    )
    np.testing.assert_allclose(
        actual.coefficients.T @ actual.coefficients, np.eye(roots), atol=1e-12
    )
    # Check all single replacements, including external-external links.
    same = replace(actual, space=full.space)
    for i, j in np.ndindex((roots, roots)):
        dm = actual.rdm1(i, j)
        np.testing.assert_allclose(dm, same.rdm1(i, j), atol=1e-12, rtol=0)
        np.testing.assert_allclose(dm, actual.rdm1(j, i).T, atol=1e-12, rtol=0)
        assert np.trace(dm) == pytest.approx((i == j) * 4, abs=1e-11)


def test_closed_reference_and_empty_external(anchor):
    opts = dict(nroots=3, nmo=4, window=np.inf)
    x = pt.kernel(anchor, 4, 4, **opts, nbuffer=50)
    y = ci.kernel(anchor, 4, 4, **opts, engine="links")
    assert x.ncsf == 20 and len(x.model_energies) == 20
    assert x.coupling_nnz == len(x.intruders) == 0
    np.testing.assert_array_equal(x.q_norm, 0)
    np.testing.assert_allclose(x.e_tot, y.e_tot, atol=1e-12)
    np.testing.assert_allclose(abs(x.overlap(y)), np.eye(3), atol=1e-11)
    single = pt.kernel(anchor, 0, 0, nmo=5, window=np.inf)
    assert single.nref == 1 and single.ncsf > 1
    assert single.raw_reference_weight[0] < 1
    frozen = pt.kernel(anchor, 0, 0, nmo=2)
    assert frozen.ncsf == frozen.ndet == 1
    np.testing.assert_allclose(frozen.rdm1().diagonal()[:2], 2)


def test_no_full_build(anchor, monkeypatch):
    from electrolites import _dftmrci_links as links

    nrefdet = 36
    old_rows = links._rows

    def checked(lo, hi, *args):
        assert hi <= nrefdet
        return old_rows(lo, hi, *args)

    monkeypatch.setattr(links, "_rows", checked)
    out = pt.kernel(anchor, 4, 4, nroots=4, nmo=7, window=np.inf)
    assert out.ndet > nrefdet
    assert out.coupling_nnz > 0
    assert np.isfinite(out.oscillator_strength()).all()


def test_refinement_and_damped_perturbers(anchor):
    first = pt.kernel(anchor, 4, 4, nroots=4, nmo=8)
    assert len(first.damped_csf) > 0
    updated = pt._update(first)
    assert ci._key(first.configs[first.intruders]) <= ci._key(updated)
    out = pt.kernel(
        anchor, 4, 4, nroots=4, nmo=8, refinement=pt.Refinement(max_cycles=2)
    )
    assert out.history and out.stop_reason != "single_pass"
    if len(out.history) > 1:
        assert ci._key(out.configs[: out.nref]) == ci._key(updated)
        np.testing.assert_allclose(
            out.history[-1].overlap, first.overlap(out), atol=1e-11
        )
        assert set(out.history[-1].assignment) == set(range(4))


def test_invalid_options(anchor):
    for kw in [
        dict(nbuffer=-1),
        dict(nbuffer=True),
        dict(nbuffer=0.1),
        dict(regfac=0.0),
        dict(regfac=-1.0),
        dict(regfac=np.nan),
        dict(regfac=np.inf),
        dict(regularizer="guess"),
        dict(refinement=ci.Refinement()),
        dict(max_det=36, nmo=7, window=np.inf),
        dict(nroots=21),
    ]:
        with pytest.raises(ValueError):
            pt.kernel(anchor, 4, 4, **kw)
    for kw in [
        dict(max_cycles=1),
        dict(minimum=0.09),
        dict(maximum=0),
        dict(mu=np.nan),
        dict(mu=-1),
        dict(target_weight=0),
    ]:
        with pytest.raises(ValueError):
            pt.Refinement(**kw)


@pytest.mark.parametrize("name", ["h4_s", "h4_t", "h4_t_sigma", "h4_t_refine"])
def test_graci(anchor, name):
    records = json.loads(bench.DATA.read_text())
    assert records["revision"] == bench.ref.REVISION
    bench.compare(anchor, name, records["cases"][name], "cpu")


@pytest.mark.parametrize("spin", [0, 1])
def test_interleaved_open_shells(anchor, spin):
    # Orbitals 4 and 6 occur in the references, 3 and 5 only in Q.
    # Moving the external orbitals to the end must leave the same EN
    # partition. All singles, overlaps and densities still use the original
    # determinant convention, including the sign of a like-spin exchange.
    ref = ci._cas(4, 2, spin, 8000, 4)
    refs = np.zeros((len(ref), 6), dtype=np.int8)
    refs[:, [0, 1, 3, 5]] = ref
    args = dict(nroots=4, nmo=7, spin=spin, window=np.inf)
    out = pt.kernel(anchor, 6, 4, refs=refs, **args)
    perm = np.arange(len(anchor.mo_energy))
    perm[:6] = [0, 1, 3, 5, 2, 4]
    i, j = np.tril_indices(len(perm))
    a, b = perm[i], perm[j]
    hi = np.maximum(a, b)
    reordered = replace(
        anchor,
        mo_energy=anchor.mo_energy[perm],
        mo_coeff=anchor.mo_coeff[:, perm],
        hcore=anchor.hcore[np.ix_(perm, perm)],
        bkji=anchor.bkji[hi * (hi + 1) // 2 + np.minimum(a, b)],
    )
    control = pt.kernel(reordered, 4, 4, **args)
    np.testing.assert_allclose(out.e_tot, control.e_tot, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        out.reference_weight, control.reference_weight, atol=1e-12, rtol=0
    )
    for i, j in np.ndindex(4, 4):
        actual = out.rdm1(i, j)[np.ix_(perm, perm)]
        expected = control.rdm1(i, j)
        phase = -1 if i != j and np.vdot(actual, expected) < 0 else 1
        np.testing.assert_allclose(actual, phase * expected, atol=1e-11, rtol=0)
    # Transform the same wave functions into the canonical variational
    # CSFs. This also checks the determinant phases used by overlap().
    full = ci.kernel(anchor, 6, 4, refs=refs, engine="links", **args)
    canonical = full.space.projector.T @ (out.space.projector @ out.coefficients)
    converted = replace(full, coefficients=canonical)
    np.testing.assert_allclose(out.overlap(converted), np.eye(4), atol=1e-12)
    np.testing.assert_allclose(out.rdm1(0, 2), converted.rdm1(0, 2), atol=1e-12)
