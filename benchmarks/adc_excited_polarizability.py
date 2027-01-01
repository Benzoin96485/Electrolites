"""Independent excited-state polarizabilities, static and optical Stark shifts.

python -m benchmarks.adc_excited_polarizability
python -m benchmarks.adc_excited_polarizability --archive h2o_sto3g_adc2.zarr
python -m benchmarks.adc_excited_polarizability --author
python -m benchmarks.adc_excited_polarizability --table
python -m benchmarks.adc_excited_polarizability --author-table
"""
import argparse
from itertools import product
import json

import numpy as np
from numpy.testing import assert_allclose
from pyscf.data.nist import HARTREE2EV

from electrolites import adc_ee, adc_excited_polarizability as ep
from . import adc_df, adc_hyperpolarizability as beta, adc_mcd_b as mcd
from . import adc_polarizability as ap, adc_two_photon as tpa, radc_cvs
from .adc_polarizability import _max

# Original, unrounded dataframe in results/formaldehyde-adc2.pkl.
TABLE = np.array([712.9145705414514, 243.78962213065932, 310.03264934400994])
ENERGY = .2303782421551428
MOMENT = .34912058043685706
FREQ = np.array([0., .031, .1+.001j, -.083+.003j, .3j])


def sos(groups, freq, energy, dipole):
    """Direct spectral sum, including the ground state as index zero."""
    levels = np.r_[0., energy]
    out = np.empty((3, len(freq), len(groups), 3, 3), complex)
    for g, group in enumerate(groups):
        rows = np.array(group)+1
        mu = dipole[rows]
        delta = levels-levels[rows].mean()
        keep = np.ones(len(delta), bool)
        keep[rows] = False

        def contract(z):
            return np.einsum('fka,fkb,k->kab', mu[:, keep], mu[:, keep],
                             1./(delta[keep]-z))/len(rows)

        for i, z in enumerate(freq):
            plus, minus = contract(z), contract(-z).swapaxes(1, 2)
            out[:, i, g] = plus[1:].sum(0), minus[1:].sum(0), plus[0]+minus[0]
    return out


def finite(groups, energy, dipole, freq, p):
    """Quadratic level shifts by finite field, with ±1 photon replicas for AC."""
    levels = np.r_[0., energy]
    h = np.diag(levels)
    v = -(dipole @ p)
    start = 1
    if freq:
        # The central block and its two nearest Floquet replicas are
        # sufficient at second order in the peak field.
        start += len(levels)
        h = np.diag(np.r_[levels-freq, levels, levels+freq])
        v = np.kron(np.eye(3, k=1)+np.eye(3, k=-1), v)/2.

    def slopes(field):
        _, u = np.linalg.eigh(h+field*v)
        out = []
        for g in groups:
            w = np.sum(u[np.array(g)+start]**2, axis=0)
            idx = np.argsort(w)[-len(g):]
            assert min(w[idx]) > .99
            selected = u[:, idx]
            out.append(np.sum(selected*(v @ selected))/len(g))
        return np.array(out)

    def coefficient(step):
        return (slopes(step)-slopes(-step))/(4.*step)
    return (4.*coefficient(1.e-5)-coefficient(2.e-5))/3.


def determinants(name, fit=False, gpu=False):
    mf, frozen = ap.molecule(name)
    origin = np.array([.37, -.61, .42])
    levels, dipole, _ = mcd.operators(mf, frozen, fit, origin)
    a = adc_ee.solve(mf, tpa.CASES[name], frozen=frozen, gpu=gpu,
                     auxbasis=adc_df.RI if fit else None)
    r = ep.analyze(a, freq=FREQ, origin=origin, block_size=1, batch_size=2)
    reference = sos(r.groups, FREQ, levels, dipole)
    assert_allclose(a.E, levels[:len(a.E)], atol=2.e-10, rtol=0.)
    difference = reference-np.stack((r.positive, r.negative, r.ground))
    individual = _max(difference)
    combined = reference.sum(axis=0)
    tensor = _max(combined-r.tensor)
    # The damped water peak has components up to 295 bohr^3. Scale
    # each order, frequency and group separately with a 1 bohr^3 floor.
    def scaled(delta, ref):
        scale = np.max(abs(ref), axis=(-2, -1), keepdims=True)
        return _max(delta/np.maximum(1., scale))

    relative = max(scaled(difference, reference), scaled(combined-r.tensor, combined))
    p = np.array([2., 3., -1.])/np.sqrt(14.)
    expected = np.stack([finite(r.groups, levels, dipole, z.real, p) for z in FREQ[:2]])
    field = _max(expected-ep.analyze(a, freq=FREQ[:2], origin=origin).stark(1., p))
    assert individual < 1.e-7 and tensor < 1.e-7 and field < 2.e-7, (individual, tensor, field)
    assert relative < 1.e-9, relative
    return dict(name=name, fit=fit, gpu=gpu, initial=len(a.E), intermediate=len(levels),
                individual=individual, tensor=tensor, scaled=relative, stark=field,
                overlap=_max(r.overlap), residual=_max(r.residual))


def archive(path, gpu=False):
    """All 65 initial states with the authors' full Gator dipole archive."""
    import zarr
    adcc, respondo = ap.author_modules()
    data = zarr.open_group(path, mode='r')
    ex = data['excitation']
    mf = tpa._water(adcc)
    assert abs(mf.e_tot-data['reference_state/energy_scf'][()]) < 1.e-11
    levels = ex['excitation_energy_uncorrected'][:]
    assert len(levels) == 65
    dipole = np.zeros((66, 66, 3))
    dipole[0, 1:] = dipole[1:, 0] = ex['transition_dipole_moment'][:]
    dipole[1:, 1:] = ex['transition_dipole_moment_s2s'][:]
    r = ep.analyze(adc_ee.solve(mf, 65, gpu=gpu), freq=FREQ[[0, 2]], origin=np.zeros(3))
    ref = sos(r.groups, r.freq, levels, dipole).sum(axis=0)
    delta = _max(ref-r.tensor)
    counts = r.retained_doubles[0, :, 0]
    assert delta < 1.e-5 and counts.sum() > 0, delta
    return dict(name='h2o_sto3g_adc2', gpu=gpu, initial=len(r.groups), error=delta,
                energy=_max(r.energy-levels), overlap=_max(r.overlap), residual=_max(r.residual),
                retained=int(counts.sum()), affected=np.flatnonzero(counts).tolist(),
                adcc=adcc.__version__, respondo=respondo.__version__)


def _original(rf, state, root, freq, tol):
    """Authors' symbolic expression in examples/esp.py."""
    from responsefun import symbols_and_labels as s
    direct = rf.TransitionMoment(s.f, s.mu_a, s.n)*rf.TransitionMoment(s.n, s.mu_b, s.f)
    reverse = rf.TransitionMoment(s.f, s.mu_b, s.n)*rf.TransitionMoment(s.n, s.mu_a, s.f)
    expr = (direct/(s.w_n-s.w_f-s.w-1j*s.gamma)+reverse/(s.w_n-s.w_f+s.w+1j*s.gamma))
    return rf.evaluate_property_isr(
        state, expr, [s.n], excluded_states=s.f, excited_state=root,
        freqs_in=[(s.w, freq.real)], freqs_out=[(s.w, freq.real)], damping=freq.imag,
        conv_tol=tol, max_iter=260)


def author(gpu=False):
    adcc, respondo, rf = beta._package()
    mf = ap.molecule('water')[0]
    state = adcc.run_adc(ap.author_matrix(mf, adcc), n_singlets=5, conv_tol=1.e-10, output=None)
    assert state.converged
    points = [(0, .1+.001j), (0, 0.), (1, .075+.003j)]
    ref = [_original(rf, state, root, z, 1.e-9) for root, z in points]
    adc = adc_ee.solve(mf, 5, gpu=gpu)
    assert_allclose(adc.E, state.excitation_energy, atol=1.e-9, rtol=0.)
    r = ep.analyze(adc, [0, 1], freq=[z for _, z in points])
    for i, (root, z) in enumerate(points):
        delta = _max(ref[i]-r.tensor[i, root])
        assert delta < 1.e-6, delta
        value = r.isotropic[i, root]
        yield dict(name='water', gpu=gpu, root=root, freq=[z.real, z.imag], error=delta,
                   isotropic=[value.real, value.imag], adcc=adcc.__version__,
                   responsefun=rf.__version__, respondo=respondo.__version__)


def _formal(mf, gpu):
    adc = adc_ee.solve(mf, 3, solver='davidson', gpu=gpu, tol_residual=1.e-10)
    # The archived 1 B1 is the second singlet. The first is dark.
    assert abs(adc.E[1]-ENERGY) < 2.e-7 and adc.P[0] < 1.e-12
    assert abs(adc.P[1]-.0187) < .00005
    r = ep.analyze(adc, [1], block_size=24)
    assert r.metadata['dimension'] == 101024
    return adc, r


def table(gpu=False):
    """Original input and a separate rounding sensitivity control."""
    mf = ap.molecule('formaldehyde')[0]
    assert abs(mf.e_tot+113.88485256) < 5.e-9 and mf.mol.nao == 64
    mol = mf.mol
    xyz = mol.atom_coords(unit='Angstrom').round(6)
    rounded = radc_cvs.reference([(mol.atom_symbol(i), x) for i, x in enumerate(xyz)],
                                  'aug-cc-pvdz')
    for digits, reference in [(10, mf), (6, rounded)]:
        adc, r = _formal(reference, gpu)
        tensor = r.tensor[0, 0].real
        diag = tensor.diagonal()
        # Preserve the archival discrepancy separately from the same-input
        # direct comparison with the current responsefun solver.
        assert_allclose(tensor, np.diag([712.99637, 243.78110, 309.94816]), atol=.001, rtol=0.)
        yield dict(name='formaldehyde', gpu=gpu, digits=digits, scf=reference.e_tot,
                   states=(adc.E*HARTREE2EV).tolist(), energy_error=adc.E[1]-ENERGY,
                   moment=np.sqrt(1.5*adc.P[1]/adc.E[1]), result=diag.tolist(),
                   reference=TABLE.tolist(), delta=(diag-TABLE).tolist(),
                   isotropic=diag.mean(), residual=_max(r.residual))


def author_table(gpu=False):
    """Independent initial-vector and response-solver convergence controls."""
    adcc, respondo, rf = beta._package()
    mf = ap.molecule('formaldehyde')[0]
    matrix = ap.author_matrix(mf, adcc)
    records = []
    # Old adcc compared squared norms to 1e-6 and expanded all eight
    # guesses. Change these two choices separately on the same orbitals.
    for root_tol, block in ((1.e-8, 4), (1.e-3, 4), (1.e-3, 8)):
        state = adcc.run_adc(matrix, n_singlets=4, n_guesses=8, n_block=block,
                             conv_tol=root_tol, output=None)
        assert state.converged and abs(state.excitation_energy[1]-ENERGY) < 1.e-6
        for response_tol in ([1.e-8, 1.e-4] if root_tol == 1.e-8 else [1.e-8]):
            value = _original(rf, state, 1, 0., response_tol)
            records.append((state, root_tol, block, response_tol, value))
    adc, r = _formal(mf, gpu)
    for state, root_tol, block, response_tol, value in records:
        err = _max(value-r.tensor[0, 0])
        if root_tol == response_tol == 1.e-8:
            assert_allclose(adc.E, state.excitation_energy[:3], atol=1.e-9, rtol=0.)
            assert err < .0001, err
        yield dict(name='formaldehyde', gpu=gpu, vector_tol=root_tol, response_tol=response_tol,
                   block=block, iterations=state.n_iter, error=err, author=value.diagonal().tolist(),
                   energy=state.excitation_energy[1],
                   moment=abs(state.transition_dipole_moment[1, 0]), archive_moment=MOMENT,
                   archived_difference=(value.diagonal()-TABLE).tolist(), adcc=adcc.__version__,
                   responsefun=rf.__version__, respondo=respondo.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for key in ('author', 'table', 'author-table'):
        modes.add_argument('--'+key, action='store_true')
    modes.add_argument('--archive', metavar='ZARR_PATH')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.archive:
        rows = [archive(args.archive, args.gpu)]
    elif args.author:
        rows = author(args.gpu)
    elif args.author_table:
        rows = author_table(args.gpu)
    elif args.table:
        rows = table(args.gpu)
    else:
        rows = (determinants(name, fit, args.gpu) for name, fit in product(tpa.CASES, (False, True)))
    for row in rows:
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
