"""Independent controls for spin-adapted molecular CVS-ADC(2).

    python -m benchmarks.radc_cvs --cpu-only
    python -m benchmarks.radc_cvs
    python -m benchmarks.radc_cvs --adcc

Use explicit spin orbitals and highest-weight determinants to avoid any
restricted ADC spin coefficients, coordinates or metric in the control.
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf import gto, scf
from pyscf.adc import radc
from scipy.linalg import eigh, null_space

from .adc_df import RI, ao_fit, fitted_reference, refine_restricted
from .uadc_cvs import spin_orbital
from .uadc_xas import CO, WATER, _excite, determinants


def reference(atom=WATER, basis='sto-3g'):
    mf = scf.RHF(gto.M(atom=atom, basis=basis, verbose=0)).run(conv_tol=1.e-13)
    if not mf.converged:
        raise RuntimeError('RHF did not converge')
    return mf


def _highest_weight(orbitals, dets, twice_ms=0):
    """At M_S=S the null space of S+ consists exactly of spin S states."""
    beta = [(i, orbitals.index((0, p))) for i, (s, p) in enumerate(orbitals) if s == 1]
    indices = []
    rows = {}
    for i, det in enumerate(dets):
        ms = det.bit_count() - 2*sum((det >> b) & 1 for b, _ in beta)
        if ms != twice_ms:
            continue
        indices.append(i)
        for b, a in beta:
            if (det >> b) & 1 and not (det >> a) & 1:
                raised, sign = _excite(det, (b,), (a,))
                rows.setdefault(raised, np.zeros(len(dets)))[i] = sign
    op = np.array(list(rows.values())).reshape(-1, len(dets))[:, indices]
    columns = null_space(op)
    result = np.zeros((len(dets), columns.shape[1]))
    result[indices] = columns
    return result


def independent(mf, kind, core=(0,), frozen=(), *, correlate_core=None,
                include_double_core=None, eri=None, nroots=None, approximate=False):
    """All physical roots by explicit spin projection of a determinant matrix."""
    corr = (kind == 'ip') if correlate_core is None else correlate_core
    both = (kind == 'ip') if include_double_core is None else include_double_core
    options = dict(correlate_core=corr, include_double_core=both,
                   frozen=(frozen, frozen), ao_eri=eri)
    uhf = mf.to_uhf()
    if kind == 'ee':
        if approximate:
            raise ValueError('EE determinant control uses full moments')
        data = determinants(uhf, (core, core), nroots=nroots,
                            spin_basis=_highest_weight, **options)
        # A singlet has identical spin transition blocks. Both contribute
        # coherently to the physical transition dipole.
        np.testing.assert_allclose(*data.transition, atol=2.e-11, rtol=0.)
        return SimpleNamespace(energy=data.energy, strength=data.f, mp2=data.mp2,
                               x=data.transition.sum(axis=0), difference=data.difference)
    data = spin_orbital(uhf, (core, core), approximate=approximate, **options)
    dets, signs = zip(*[_excite(data.reference, h, p) for h, p in data.configurations])
    q = _highest_weight(data.orbitals, dets, twice_ms=1) * np.array(signs)[:, None]
    image = data.matrix @ q
    projected = q.T @ image
    np.testing.assert_allclose(image, q @ projected, atol=2.e-11, rtol=0.)
    w, u = np.linalg.eigh(projected)
    y = q @ u[:, :nroots]
    # One member (M_S=+1/2) of each doublet corresponds to beta removal.
    np.testing.assert_allclose(data.transition[0] @ y, 0., atol=2.e-11, rtol=0.)
    x = data.transition[1] @ y
    return SimpleNamespace(energy=w[:nroots], strength=2.*(x*x).sum(axis=0),
                           x=x.T, mp2=data.mp2)


def native_ip(mf, ncvs=1, nroots=3, frozen=None, approximate=False):
    """PySCF's independently packed IP-CVS implementation."""
    ref = radc.RADC(mf, frozen=frozen)
    ref.method_type, ref.ncvs = 'ip', ncvs
    ref.approx_trans_moments = approximate
    ref.max_space, ref.max_cycle = 64, 150
    ref.conv_tol, ref.tol_residual = 1.e-12, 1.e-9
    ref.if_heri_eris = True
    e, u, p, x, eris = ref.kernel(nroots=nroots)
    diagnostic = {}
    if nroots == 1:
        # A small change in energy need not imply a small residual.
        _, sigma = refine_restricted(ref, eris, nroots)
        es = ref._adc_es
        raw = np.linalg.norm(sigma(u[:, 0].copy()) - e[0]*u[:, 0])
        fixed = np.linalg.norm(sigma(es.U[:, 0].copy()) - es.E[0]*es.U[:, 0])
        if not fixed < 1.e-9:
            raise AssertionError('CPU PySCF CVS residual above tolerance')
        diagnostic.update(raw_cpu_residual=float(raw), refined_cpu_residual=float(fixed))
        e, p, x = es.E, es.P, es.X
    return SimpleNamespace(energy=e, strength=p, x=x.T, mp2=ref.e_corr, diagnostic=diagnostic)


def degenerate_ip(mf):
    """Reconstruct the water IP-CVS matrix in PySCF's own cc/cv/vc order.

    A nonsymmetric eigensolver can return linearly independent eigenvectors
    of an exactly repeated eigenvalue with nonzero metric overlap. Compare
    the raw output to a metric-orthonormal basis of that same matrix.
    """
    ref = radc.RADC(mf)
    ref.method_type, ref.ncvs = 'ip', 1
    ref.max_space, ref.max_cycle = 70, 200
    ref.conv_tol, ref.tol_residual = 1.e-12, 1.e-9
    ref.if_heri_eris = True
    e, u, p, _, eris = ref.kernel(nroots=4)
    es = ref._adc_es
    sigma, diag = es.gen_matvec(eris=eris)
    eye = np.eye(len(diag))
    h = np.column_stack([sigma(col.copy()) for col in eye])
    # Only one core. Exchange leaves every cc pair fixed and swaps
    # the two equal-length blocks cv and vc.
    n = 1 + es._nvir
    block = es._nvir*(es._nocc-1)
    swap = np.concatenate((eye[:n], eye[n+block:], eye[n:n+block]))
    g = 2*eye - swap
    gh = g @ h
    np.testing.assert_allclose(gh, gh.T, atol=1.e-12, rtol=0.)
    w, y = eigh(gh, g)
    if abs(w[1]-w[2]) > 1.e-10 or abs(e[1:3]-w[1:3]).max() > 1.e-8:
        raise AssertionError('expected the water pair at roots two and three')
    pair = u[:, 1:3]
    es.E, es.U = w[:4], y[:, :4].copy()
    p2, x2 = es.get_properties(4)
    diagnostic = dict(raw_overlap=float(pair[:, 0] @ g @ pair[:, 1]),
                      raw_pair_residual=float(np.linalg.norm(h @ pair-pair*e[1:3], axis=0).max()),
                      raw_pair_strength=float(p[1:3].sum()),
                      orthogonal_pair_strength=float(p2[1:3].sum()))
    return SimpleNamespace(energy=es.E, strength=p2, x=x2.T, mp2=ref.e_corr), diagnostic


class AdccConvergenceError(RuntimeError):
    """The external spectrum is incomplete or unconverged."""


def external_states(mf, core=1, nroots=3, eri=None, *, residual_min_norm=None,
                    triplet=False, frozen=0):
    """Full-moment adcc valence or CVS states at the supplied orbitals."""
    import adcc
    from adcc.backends.pyscf import import_scf
    adcc.set_n_threads(1)
    provider = import_scf(mf)
    reads = 0
    if eri is not None:
        # adcc 0.17's PySCF provider transforms from mf.mol even when
        # mf._eri is set. Supply the independent dense fit directly to
        # this one provider, leaving the Fock matrix and moments intact.
        coefficients = provider.eri_builder.coefficients

        def transform(blocks, spins):
            nonlocal reads
            reads += 1
            coeff = [coefficients[b+s] for b, s in zip(blocks, spins)]
            return np.einsum('pqrs,pi,qj,rk,sl->ijkl', eri, *coeff, optimize=True)

        provider.eri_builder.compute_mo_eri = transform
    counts = dict(n_states=nroots) if np.ndim(mf.mo_occ) == 2 else dict(n_singlets=nroots)
    if triplet:
        counts = dict(n_triplets=nroots)
    if frozen:
        counts.update(frozen_core=frozen)
    if core:
        counts.update(core_orbitals=core)
    if residual_min_norm is not None:
        counts.update(residual_min_norm=residual_min_norm)
    solve = adcc.cvs_adc2 if core else adcc.adc2
    ad = solve(provider, conv_tol=1.e-9, output=None, **counts)
    if not ad.converged or len(ad.excitation_energy) != nroots:
        raise AdccConvergenceError('adcc failed to converge')
    if eri is not None and not reads:
        raise RuntimeError('adcc did not read the requested fitted ERIs')
    return ad


def external_ee(mf, core=1, nroots=3, eri=None):
    """Use adcc's singlet solver, including the independent AO transition operator."""
    ad = external_states(mf, core, nroots, eri)
    x = np.array([sum(mat.to_ndarray() for mat in op.to_ao_basis()) for op in ad.transition_dm])
    return SimpleNamespace(energy=ad.excitation_energy, strength=ad.oscillator_strength, x=x)


def device_result(solver):
    if solver.method_type == 'ip':
        x = solver.X.T
    else:
        c = solver.mo_coeff
        x = np.sqrt(2.) * (c @ solver.X.swapaxes(1, 2) @ c.T)
    return SimpleNamespace(energy=solver.E, strength=solver.P, x=x, mp2=solver.e_corr)


def errors(ref, actual):
    """Compare whole multiplets, allowing a common orthogonal rotation."""
    groups = np.split(np.arange(len(ref.energy)), np.where(np.diff(ref.energy) > 1.e-8)[0]+1)
    delta = dict(energy=float(abs(ref.energy-actual.energy).max()), strength=0., transition=0.)
    if hasattr(ref, 'mp2') and hasattr(actual, 'mp2'):
        delta['mp2'] = float(abs(ref.mp2-actual.mp2))
    for rows in groups:
        a, b = [v.x[rows].reshape(len(rows), -1) for v in (ref, actual)]
        u, _, vt = np.linalg.svd(a @ b.T)
        delta['transition'] = max(delta['transition'], float(abs(a-u @ vt @ b).max()))
        ps = abs(sum(ref.strength[rows])-sum(actual.strength[rows]))
        delta['strength'] = max(delta['strength'], float(ps))
    return delta


def _run(solver, nroots):
    solver.max_cycle, solver.max_space = 180, 80
    solver.conv_tol, solver.tol_residual = 1.e-12, 1.e-9
    solver.kernel(nroots=nroots)
    return device_result(solver)


def _report(label, kind, control, ref, actual, solver=None, **more):
    delta = errors(ref, actual)
    more.update(getattr(ref, 'diagnostic', {}))
    if solver is not None:
        delta['residual'] = float(max(solver.residual))
        more.update(dimension=solver.dimension, full_size=solver.U.shape[0])
    print(json.dumps(dict(system=label, sector=kind, control=control, roots=len(actual.energy),
                          energy=actual.energy[:4].tolist(), strength=actual.strength[:4].tolist(),
                          error=delta, **more)), flush=True)
    if not max(delta.values()) < 1.e-7:
        raise AssertionError(delta)


def _controls(device, adcc):
    if device:
        from electrolites.radc_cvs import CVSIP, CVSEE

    mf = reference()
    water = reference(basis='cc-pvdz')
    pair, diagnostic = degenerate_ip(water)
    if device:
        s = CVSIP(water, ncvs=1)
        _report('water cc-pVDZ', 'ip', 'PySCF generalized Hermitian',
                pair, _run(s, 4), s, **diagnostic)
    else:
        print(json.dumps(dict(system='water cc-pVDZ', sector='ip', **diagnostic)), flush=True)
    for kind in ('ip', 'ee'):
        sample = independent(mf, kind, nroots=4)
        if kind == 'ip':
            _report('water STO-3G', kind, 'determinants vs PySCF CVS',
                    sample, native_ip(mf, nroots=4))
        elif adcc:
            _report('water STO-3G', kind, 'determinants vs adcc',
                    sample, external_ee(mf, nroots=4))
        if not device:
            continue
        cls = CVSIP if kind == 'ip' else CVSEE
        for corr in (False, True):
            for both in (False, True):
                settings = dict(correlate_core=corr, include_double_core=both)
                ref = independent(mf, kind, **settings)
                s = cls(mf, ncvs=1, **settings)
                _report('water STO-3G', kind, 'spin projection', ref, _run(s, s.dimension),
                        s, **settings)
        s = cls(mf, ncvs=1).density_fit(RI)
        ref = independent(mf, kind, eri=ao_fit(mf.mol))
        _report('water STO-3G', kind, 'spin projection and dense AO fit', ref,
                _run(s, s.dimension), s, auxiliary=RI)
    if not device:
        return
    for label, molecule in [('water', WATER), ('CO', CO)]:
        mf = water if molecule == WATER else reference(molecule, 'cc-pvdz')
        eri = ao_fit(mf.mol)
        fitted = fitted_reference(mf, eri)
        for fit in (False, True):
            for count in ([1, 2] if label == 'CO' else [1]):
                s = CVSIP(mf, ncvs=count)
                if fit:
                    s.density_fit(RI)
                # A single low-energy core line avoids cutting a multiplet
                # and does not require targeting a high interior satellite.
                ref = native_ip(fitted if fit else mf, count, 1)
                _report(label+' cc-pVDZ', 'ip', 'PySCF CVS', ref, _run(s, 1), s,
                        auxiliary=RI if fit else None, ncvs=count)
            if adcc:
                s = CVSEE(mf, ncvs=1)
                if fit:
                    s.density_fit(RI)
                # CO roots 4 and 5 are exactly degenerate. Comparing a single
                # transition density from that two-dimensional space is invalid.
                roots = 5 if molecule == CO else 4
                ref = external_ee(mf, 1, nroots=roots, eri=eri if fit else None)
                _report(label+' cc-pVDZ', 'ee', 'adcc', ref, _run(s, roots), s,
                        auxiliary=RI if fit else None)


def published(directory):
    """RHF CVS-IP validation against the SR-ADC(2) column of Table 1."""
    from pyscf.data.nist import HARTREE2EV
    from electrolites.radc_cvs import CVSIP
    from .uadc_cvs_x2c import CASES, read_cfour_x2c

    for label, atom, table in CASES:
        elements = {site.split()[0] for site in atom.split(';')}
        basis = {s: read_cfour_x2c(directory, s) for s in elements}
        mol = gto.M(atom=atom, basis=basis, unit='Bohr', verbose=0)
        mf = scf.RHF(mol).sfx2c1e().run(conv_tol=1.e-12)
        for count, target in enumerate(table, 1):
            s = CVSIP(mf, ncvs=count)
            ref = native_ip(mf, count, 1)
            actual = _run(s, 1)
            ev = float(s.E[0]*HARTREE2EV)
            _report(label+' SFX2C-1e', 'ip', 'PySCF CVS and published SR-ADC(2)',
                    ref, actual, s, ncvs=count, target_ev=target, computed_ev=ev)
            np.testing.assert_allclose(ev, target, atol=.005, rtol=0.)


def main():
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--cpu-only', action='store_true')
    mode.add_argument('--cfour', type=Path, help='CFOUR basis pages for published K edges')
    p.add_argument('--adcc', action='store_true')
    args = p.parse_args()
    if args.cfour:
        published(args.cfour)
    else:
        _controls(not args.cpu_only, args.adcc)


if __name__ == '__main__':
    main()
