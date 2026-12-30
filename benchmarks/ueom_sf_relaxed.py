"""Check relaxed SF populations by independent finite fields on one atom.

--cpu FILE generates PySCF DF-UCCSD and dense SF total energy stencils.
--gpu FILE compares the analytic reference, target and difference densities
with the energy derivatives. Also reuse the independent SF gradient probes.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from pyscf import df
from pyscf.cc import dfuccsd

from . import ueom_sf_grad as grad


METHODS = ('mulliken', 'lowdin', 'hirshfeld')
ATOMS = {'uhf': 0, 'rohf': 1, 'frozen': 2, 'unequal': 0, 'h2': 0}
LEVEL = 3


def operators(mol, atom):
    """Construct AO potential matrices before solving the field problems."""
    from pyscf.dft import gen_grid, numint
    from scipy.linalg import sqrtm
    from electrolites._hirshfeld import radial_weights

    i, j = mol.aoslice_by_atom()[atom, 2:]
    p = np.zeros((mol.nao, mol.nao))
    p[i:j, i:j] = np.eye(j-i)
    s = mol.intor_symmetric('int1e_ovlp')
    root = sqrtm(s)
    grids = gen_grid.Grids(mol)
    grids.level = LEVEL
    grids.build(with_non0tab=False)
    coords = grids.coords
    radii = np.linalg.norm(coords[None] - mol.atom_coords()[:, None], axis=-1)
    # Reuse the calibrated radial profiles, independently integrate the
    # fixed one-electron operator, without density or population routines.
    weights = radial_weights(mol.atom_charges(), np)(radii)[atom]
    ao = numint.eval_ao(mol, coords)
    h = (ao.T * (weights*grids.weights)) @ ao
    return (.5*(p@s + s@p), root@p@root, .5*(h+h.T))


def _energies(case, potential, initial):
    """Independent, right-only energy calculation including the parent."""
    mol = grad.molecule(case)
    mf = grad.reference(case, mol, potential, initial)
    u = mf.to_uhf()
    u.get_hcore = mf.get_hcore
    frozen, roots = grad.CASES[case][4:]
    mc = dfuccsd.UCCSD(u, frozen=frozen)
    mc.with_df = df.DF(mol, auxbasis=df.make_auxbasis(mol, mp2fit=True))
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-13, 2e-11, 180
    mc.diis = False if case == 'h2' else grad._AmplitudeDIIS(mc, incore=True)
    eris = mc.ao2mo()
    mc.kernel(eris=eris)
    if not mc.converged:
        raise RuntimeError('PySCF UCCSD did not converge')
    spectra = {}
    for sector, _, matrix in grad.sector_matrices(mc, eris):
        w = np.linalg.eigvals(matrix)
        spectra[sector] = w[np.argsort(w.real)]
    out = [float(mc.e_tot)]
    for sector, i in roots:
        w = spectra[sector]
        if abs(w[i].imag) > 1e-9 or np.min(abs(np.delete(w, i)-w[i]), initial=np.inf) < 1e-4:
            raise RuntimeError('complex or non-isolated SF control')
        out.append(float(mc.e_tot+w[i].real))
    return out


def cpu(case, pool, full=False):
    mol = grad.molecule(case)
    initial = grad.reference(case, mol).make_rdm1()
    atom = ATOMS[case]
    step = .0002
    tasks = []
    for op in operators(mol, atom):
        for spin in (0, 1):
            v = np.zeros((2, mol.nao, mol.nao))
            v[spin] = op
            tasks.extend((case, k*step*v, initial) for k in grad.STEPS)
    samples = pool.starmap(_energies, tasks)
    result = dict(case=case, atom=atom, level=LEVEL, methods=METHODS, step=step,
                  energies=_energies(case, None, initial), samples=samples)
    if full:
        # Derivative w.r.t. half the sum of ij and ji gives one symmetric
        # AO matrix element, including the diagonal when i == j.
        tasks = []
        for spin in (0, 1):
            for i, j in zip(*np.triu_indices(mol.nao)):
                v = np.zeros((2, mol.nao, mol.nao))
                v[spin, i, j] += .5
                v[spin, j, i] += .5
                tasks.extend((case, k*step*v, initial) for k in grad.STEPS)
        result['ao_samples'] = pool.starmap(_energies, tasks)
    return result


def _stencil(samples, step):
    values = np.asarray(samples).reshape(-1, len(grad.STEPS), len(samples[0]))
    return grad.derivative(values, step)


def _full(control, state, k):
    from scipy.linalg import eigh

    n = state.mol.nao
    s = state.mol.intor_symmetric('int1e_ovlp')
    ao = np.empty((2, 2, n, n))
    i, j = np.triu_indices(n)
    ders = _stencil(control['ao_samples'], control['step'])[[0, k+1]]
    ao[:, :, i, j] = ao[:, :, j, i] = ders.reshape(2, 2, -1)
    sc = s @ state.mo_coeff
    mo = sc.transpose(0, 2, 1) @ ao @ sc
    errors = dict(ao=float(abs(ao-[state.ground, state.excited]).max()),
                  mo=float(abs(mo-[state.ground_mo, state.excited_mo]).max()))
    for spin in (False, True):
        change = ao[1]-ao[0]
        blocks = change if spin else [change.sum(axis=0)]
        w, v = state.ndo(spin_resolved=spin)
        independent = [eigh(d, np.linalg.inv(s), eigvals_only=True) for d in blocks]
        errors[f'occupations_{spin}'] = float(abs(np.asarray(independent)-w).max())
        errors[f'orbital_residual_{spin}'] = float(abs(blocks @ s @ v - v*w[..., None, :]).max())
    print(json.dumps(dict(case=control['case'], delta_ms=state.delta_ms, full=errors)), flush=True)
    assert max(errors.values()) < 2e-7


def gpu(control):
    from electrolites import ueom_sf_relaxed as sf

    case = control['case']
    mc = grad.build_cc(case)
    atom, methods = control['atom'], control['methods']
    deriv = _stencil(control['samples'], control['step']).reshape(-1, len(methods), 2)
    path = Path(__file__).parent / 'data' / 'ueom_sf_grad_pyscf.json'
    old = json.loads(path.read_text())[case]
    moments = grad.derivative(old['fields'], old['steps'][1])
    for k, (sector, i) in enumerate(grad.CASES[case][5]):
        state, = sf.solve(mc, i, delta_ms=sector)
        result = state.analyze(methods=methods, spin_resolved=True, level=control['level'])
        calc = np.array([[result[m][key][:, atom] for m in methods] for key in
                         ('ground_populations', 'populations', 'delta_populations')])
        exact = np.stack((deriv[0], deriv[k+1], deriv[k+1]-deriv[0]))
        err = abs(calc-exact)
        f = np.array([np.sum(state.excited*op) for op in grad.fields(mc.mol)])
        energies = [state.energy-state.excitation, state.energy]
        print(json.dumps(dict(case=case, delta_ms=sector, index=i, atom=atom,
                              error_by_state=err.max(axis=(1, 2)).tolist(),
                              error_by_method=err.max(axis=(0, 2)).tolist(),
                              probe_error=float(abs(f-moments[k]).max()),
                              density_errors=[state.ground_density_error, state.density_error],
                              weight=result['weight'], summed_weight=state.analyze()['weight'],
                              grid_error=result['hirshfeld']['population_error'].tolist())),
              flush=True)
        assert_allclose(energies, np.array(control['energies'])[[0, k+1]], atol=2e-9, rtol=0)
        assert_allclose(calc, exact, atol=2e-7, rtol=0)
        assert_allclose(f, moments[k], atol=2e-7, rtol=0)
        assert abs(state.ground_density_error) < 2e-8 and abs(state.density_error) < 2e-8
        if 'ao_samples' in control:
            _full(control, state, k)
        for method in methods:
            t = result[method]
            tol = 2e-5 if method == 'hirshfeld' else 2e-9
            assert_allclose(t['ground_population_error'], 0., atol=tol)
            assert_allclose(t['population_error'], 0., atol=tol)
            assert_allclose(t['delta_populations'].sum(axis=1), [sector, -sector],
                            atol=2*tol, rtol=0)
            assert_allclose(t['attachment_by_spin']-t['detachment_by_spin'],
                            t['delta_populations'], atol=1e-10, rtol=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument('--cpu', type=Path)
    paths.add_argument('--gpu', type=Path)
    parser.add_argument('--cases', nargs='+', choices=tuple(ATOMS), default=tuple(ATOMS))
    parser.add_argument('--workers', type=int, default=1, help='CPU energy workers')
    parser.add_argument('--full', action='store_true', help='also perturb every symmetric AO pair')
    args = parser.parse_args()
    if args.cpu:
        from multiprocessing import get_context
        records = {}
        with get_context('spawn').Pool(args.workers) as pool:
            for case in args.cases:
                records[case] = cpu(case, pool, args.full)
                print(case, records[case]['energies'], flush=True)
                args.cpu.write_text(json.dumps(records, indent=2)+'\n')
    else:
        records = json.loads(args.gpu.read_text())
        for case in args.cases:
            gpu(records[case])
