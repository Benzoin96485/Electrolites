"""Independent UHF ADC(2) controls for spin densities and total gradients.

    python -m benchmarks.uadc_grad --cpu-only
    python -m benchmarks.uadc_grad
    python -m benchmarks.uadc_grad --matrices
    python -m benchmarks.uadc_grad --native
    python -m benchmarks.uadc_grad --molecular --cartesian
"""
import argparse
import json
from multiprocessing import get_context
import os
from warnings import warn

import numpy as np
from pyscf import gto, lib, scf
from pyscf.adc import uadc

from electrolites import uadc_grad
from .adc_df import JK, RI, ao_fit, independent as spin_adc
from .radc_grad import ORIGIN, central
from .uadc import CH2, NH2


def radical(name='NH2', basis='sto-3g'):
    atom, spin = {'CH2': (CH2, 2), 'NH2': (NH2, 1)}[name]
    return gto.M(atom=atom, basis=basis, spin=spin, verbose=0)


def reference(mol, *, jk=False, field=None, potential=None, origin=ORIGIN):
    """Fresh UHF at every point. The two spin Hamiltonians may differ."""
    mf = scf.UHF(mol)
    if jk:
        mf = mf.density_fit(auxbasis=JK)
    shift = 0.
    if field is not None or potential is not None:
        h = mf.get_hcore()
        if field is not None:
            with mol.with_common_orig(origin):
                h += np.einsum('x,xij->ij', field, mol.intor_symmetric('int1e_r'))
            shift = -mol.atom_charges() @ (mol.atom_coords()-origin) @ field
        if potential is not None:
            h = h+potential
        mf.get_hcore = lambda *args, **kwargs: h
    for space in (mf.diis_space, 16, 24):
        mf.run(conv_tol=1.e-13, conv_tol_grad=2.e-9, max_cycle=160, diis_space=space)
        if mf.converged:
            return mf, shift
        warn(f'perturbed UHF did not converge with DIIS history {space}', RuntimeWarning)
    raise RuntimeError('independently perturbed UHF did not converge')


def solver(mf, kind, *, gpu=False, fit=False, core=None, frozen=((), ()), nroots=4,
           correlate_core=False, include_double_core=False, properties=False):
    frozen = frozen if any(frozen) else None
    if gpu:
        from electrolites import uadc_gpu, uadc_cvs, uadc_xas
        if core is None:
            a = uadc_gpu.UADC(mf, frozen=frozen, method_type=kind)
        elif kind == 'ip':
            a = uadc_cvs.CVSIP(mf, frozen=frozen, core_orbitals=core)
        elif kind == 'ee':
            a = uadc_xas.CVSEE(mf, frozen=frozen, core_orbitals=core,
                               correlate_core=correlate_core, include_double_core=include_double_core)
        else:
            raise ValueError('invalid CVS sector')
    else:
        a = uadc.UADC(mf, frozen=frozen)
        a.method_type, a.if_heri_eris = kind, True
        if core is not None:
            n = len(core[0])
            if kind != 'ip' or any(tuple(c) != tuple(np.flatnonzero(m)[:n])
                                   for c, m in zip(core, a.get_frozen_mask())):
                raise ValueError('PySCF needs prefix IP-CVS core orbitals')
            a.ncvs = n
    if fit:
        a.density_fit(auxbasis=RI)
    a.compute_properties, a.approx_trans_moments = properties, not properties
    a.conv_tol, a.tol_residual = 1.e-12, 1.e-9
    a.max_cycle, a.max_space = 160, 80
    output = a.kernel(nroots=nroots)
    if not gpu:
        # Tighten the native Krylov dependence cutoff only for this comparison.
        es = a._adc_es
        sigma, diag = es.gen_matvec(eris=output[-1])
        conv, e, u = lib.linalg_helper.davidson1(
            lambda xs: [sigma(x.copy()) for x in xs], list(es.U.T.copy()), diag,
            nroots=nroots, tol=1.e-13, tol_residual=1.e-10, lindep=1.e-26,
            max_cycle=160, max_space=80, verbose=0)
        if not np.all(conv):
            raise RuntimeError('CPU UADC refinement failed')
        es.E, es.U = e, np.asarray(u).T.copy()
        if properties:
            es.P, es.X = es.get_properties(nroots)
    return a


def options(name, gpu, jk=False):
    """Unequal frozen counts and independent UHF/ADC fitting choices."""
    valence = ((0, 1, 2), (0, 1) if name == 'NH2' else (0,))
    other = ((1, 2, 3), (1, 2) if name == 'NH2' else (1,))
    systems = []
    for fit in ((False, True) if gpu or not jk else (True,)):
        for kind in ('ip', 'ea', 'ee'):
            systems.append(dict(kind=kind, fit=fit, frozen=valence))
        fixed = dict(core=((0,), (0,)), fit=fit, frozen=other)
        systems.append(dict(kind='ip', **fixed))
        if gpu:
            for corr in (False, True):
                for both in (False, True):
                    systems.append(dict(kind='ee', correlate_core=corr,
                                        include_double_core=both, **fixed))
    return systems


def independent(mf, systems, index=0, reference_mode='solver'):
    """Independent spin IP, hole-particle dual EA or determinant EE matrices."""
    fitted = ao_fit(mf.mol) if any(s.get('fit') for s in systems) else None
    out = []
    for row in systems:
        opt = dict(row)
        eri = fitted if opt.pop('fit', False) else None
        data = spin_adc(mf, eri, **opt, nroots=index+1, approximate=True)
        mp = data.mp2
        if reference_mode == 'all-active' and opt.get('core') and opt['kind'] == 'ee':
            mp = spin_adc(mf, eri, 'ip', frozen=opt['frozen'], nroots=1, approximate=True).mp2
        out.append(mf.e_tot+mp+np.array([data.energy[index], 0.]))
    return np.stack(out)


def directional(mol, systems, *, jk=False, field=None, motion=None, potential=None,
                step=4.e-4, index=0, reference_mode='solver'):
    def energies(h):
        geom = mol if motion is None else mol.set_geom_(mol.atom_coords()+h*motion,
                                                        unit='Bohr', inplace=False)
        mf, shift = reference(geom, jk=jk, field=None if field is None else h*field,
                              potential=None if potential is None else h*potential)
        return independent(mf, systems, index, reference_mode)+shift
    return central(energies, step)


def probes(mol):
    field = np.array([.25, -.46, .57])
    motion = np.array([[.27, -.14, .21], [.41, .59, -.32], [-.4, .09, .28]])
    d = np.random.default_rng(7309).normal(size=(2, mol.nao, mol.nao))
    return field, motion, .06*(d+d.transpose(0, 2, 1))


def check(mol, systems, gpu, jk, *, index=0, reference_mode='solver'):
    mf, _ = reference(mol, jk=jk)
    field, motion, op = probes(mol)
    targets = independent(mf, systems, index, reference_mode)
    results = []
    for s, target in zip(systems, targets, strict=True):
        a = solver(mf, gpu=gpu, **s)
        r = uadc_grad.kernel(a, index=index, origin=ORIGIN, root_tol=2.e-8,
                             reference=reference_mode)
        np.testing.assert_allclose([r.energy, r.reference_energy], target, atol=2.e-9, rtol=0.)
        results.append(r)
    kwargs = dict(jk=jk, index=index, reference_mode=reference_mode)
    f = directional(mol, systems, field=field, **kwargs)
    g = directional(mol, systems, motion=motion, **kwargs)
    d = directional(mol, systems, potential=op, **kwargs)
    for s, r, ef, eg, ed in zip(systems, results, f, g, d, strict=True):
        err = dict(field=max(abs(-np.array([r.dipole, r.reference_dipole]) @ field-ef)),
                   nuclear=max(abs(np.einsum('nij,ij->n', [r.gradient, r.reference_gradient],
                                              motion)-eg)),
                   density=max(abs(np.einsum('nsij,sij->n', [r.dm1, r.reference_dm1], op)-ed)))
        print(json.dumps(dict(test='determinant', jk=jk, spin=mol.spin, mode=reference_mode,
                              **s, index=index, energy=r.energy, omega=r.omega, gap=r.gap,
                              delta=r.delta_occupations, root=r.root_residual, z=r.z_residual,
                              stationarity=r.orbital_residual, errors=err)), flush=True)
        if max(err.values()) > 4.e-7:
            raise AssertionError('UADC derivatives differ from fresh determinant energies')


def small(gpu):
    for name in ('NH2', 'CH2'):
        mol = radical(name)
        for jk in (False, True):
            check(mol, options(name, gpu, jk), gpu, jk)


def matrices(gpu):
    """Reconstruct both relaxed densities and atomic populations from energy slopes."""
    from .uadc_population import decomposition, reference_table

    mol = radical()
    mf, _ = reference(mol)
    systems = [row for row in options('NH2', gpu)
               if not row.get('correlate_core') and not row.get('include_double_core')]
    data = np.empty((len(systems), 2, 2, mol.nao, mol.nao))
    for s in (0, 1):
        for i, j in zip(*np.tril_indices(mol.nao)):
            op = np.zeros((2, mol.nao, mol.nao))
            op[s, i, j] = op[s, j, i] = 1. if i == j else .5
            slope = directional(mol, systems, potential=op, step=7.5e-4)
            data[:, :, s, i, j] = data[:, :, s, j, i] = slope
    factor = np.linalg.cholesky(mol.intor_symmetric('int1e_ovlp'))
    for opt, (d, ref) in zip(systems, data, strict=True):
        a = solver(mf, gpu=gpu, **opt)
        r = uadc_grad.kernel(a, gradient=False)
        err = dict(state=abs(d-r.dm1).max(), reference=abs(ref-r.reference_dm1).max(),
                   occupations=0., split=0., populations=0.)
        for spin in (False, True):
            blocks = d-ref if spin else (d-ref).sum(0, keepdims=True)
            occ, pos, neg = map(np.stack, zip(*(decomposition(x, factor) for x in blocks)))
            ndo = r.ndo(spin_resolved=spin)
            err['occupations'] = max(err['occupations'], abs(ndo.occupations-occ).max())
            for value, expect in zip(ndo.split(), (pos, neg)):
                err['split'] = max(err['split'], abs(value-expect).max())
            result = r.analyze(spin_resolved=spin)
            for method in ('mulliken', 'lowdin'):
                expect = reference_table(mol, ref, d, pos, neg, {}, method)
                err['populations'] = max(err['populations'], *(
                    abs(result[method][key]-x).max() for key, x in expect.items()))
        print(json.dumps(dict(test='AO', sector=r.sector, fit=opt['fit'], errors=err)),
              flush=True)
        if max(err.values()) > 1.e-6:
            raise AssertionError('relaxed state populations differ from energy slopes')


def external(mf, fit):
    """Native UADC and adcc on independently built conventional or RI interactions."""
    from .adc_df import fitted_reference
    from .radc_cvs import external_states

    eri = ao_fit(mf.mol) if fit else None
    base = fitted_reference(mf, eri) if fit else mf
    values = []
    for kind, core in (('ip', None), ('ea', None), ('ip', ((0,), (0,)))):
        a = solver(base, kind, core=core)
        values.append([a._adc_es.E[0], mf.e_tot+a.e_corr])
    for n in (0, 1):
        st = external_states(mf, core=n, nroots=4, eri=eri)
        mp = st.ground_state
        corr = mp.energy_correction(2)
        if n:
            # The default CVS-EE solver also excludes MP2 core pairs.
            matched = -.25*mp.reference_state.oovv.dot(mp.t2oo)
            values.append([st.excitation_energy[0], mf.e_tot+matched])
        values.append([st.excitation_energy[0], mf.e_tot+corr])
    result = np.asarray(values)
    result[:, 0] += result[:, 1]
    return result


def _external_slope(fit, f, m, p, step):
    mol = radical(basis='cc-pvdz')

    def stencil(h):
        geom = mol.set_geom_(mol.atom_coords()+h*m, unit='Bohr', inplace=False)
        mf, shift = reference(geom, field=h*f, potential=None if p is None else h*p)
        return external(mf, fit)+shift

    return central(stencil, step)


def molecular(cartesian=False, workers=1):
    """NH2/cc-pVDZ, conventional and fitted, independent reoptimized UHF stencils."""
    mol = radical(basis='cc-pvdz')
    mean = reference(mol)[0]
    field, motion, op = probes(mol)
    fields = np.eye(3) if cartesian else [field]
    motions = np.eye(9).reshape(9, 3, 3) if cartesian else [motion]
    for fit in (False, True):
        target = external(mean, fit)
        analytic = []
        for label in ('ip', 'ea', 'cvs-ip', 'ee', 'cvs-ee'):
            core = ((0,), (0,)) if label.startswith('cvs-') else None
            a = solver(mean, label.split('-')[-1], gpu=True, core=core, fit=fit)
            modes = ('solver', 'all-active') if label == 'cvs-ee' else ('solver',)
            for mode in modes:
                r = uadc_grad.kernel(a, origin=ORIGIN, root_tol=2.e-8, reference=mode)
                np.testing.assert_allclose([r.energy, r.reference_energy], target[len(analytic)],
                                           atol=1.e-8, rtol=0.)
                analytic.append(r)

        zero3, zero33 = np.zeros(3), np.zeros((3, 3))
        jobs = [(fit, f, zero33, None, 3.e-4) for f in fields]
        jobs.extend((fit, zero3, m, None, 5.e-4) for m in motions)
        jobs.append((fit, zero3, zero33, op, 3.e-4))
        if workers == 1:
            fd = [_external_slope(*task) for task in jobs]
        else:
            # Spawn CPU references without inheriting the device context.
            with get_context('spawn').Pool(min(workers, len(jobs))) as pool:
                fd = pool.starmap(_external_slope, jobs, chunksize=1)
        f = -np.einsum('ni,sti->nst', fields, [[r.dipole, r.reference_dipole] for r in analytic])
        g = np.einsum('nij,stij->nst', motions, [[r.gradient, r.reference_gradient]
                                                 for r in analytic])
        d = np.einsum('kij,stkij->st', op, [[r.dm1, r.reference_dm1] for r in analytic])
        ferr = abs(fd[:len(f)]-f).max(0)
        gerr = abs(fd[len(f):-1]-g).max(0)
        derr = abs(fd[-1]-d)
        for i, r in enumerate(analytic):
            print(json.dumps(dict(test='cc-pVDZ', sector=r.sector, fit=fit, energy=r.energy,
                                  spin_square=mean.spin_square()[0], mode=r.reference_mode,
                                  omega=r.omega, delta=r.delta_occupations, gap=r.gap,
                                  dipole=r.dipole.tolist(), gradient=r.gradient.tolist(),
                                  cartesian=cartesian, field_errors=ferr[i].tolist(),
                                  gradient_errors=gerr[i].tolist(), spin_errors=derr[i].tolist(),
                                  root=r.root_residual, orbital=r.orbital_residual,
                                  z=r.z_residual, reconstruction=r.density_error)), flush=True)
        if max(ferr.max(), gerr.max(), derr.max()) > 2.e-6:
            raise AssertionError('molecular differences exceed tolerance')


def native_references():
    """Compare the reference derivative to PySCF UMP2 and DFUMP2 CPU implementations."""
    from functools import partial
    from unittest.mock import patch
    from pyscf import mp
    from pyscf.mp.dfump2_native import DFUMP2

    mol = radical()
    mean, _ = reference(mol)
    exact = uadc_grad.kernel(solver(mean, 'ip'), z_tol=1.e-11)
    fitted = uadc_grad.kernel(solver(mean, 'ip', fit=True), z_tol=1.e-11)

    def derivatives():
        a = mp.UMP2(mean).run()
        b = DFUMP2(mean, auxbasis=RI)
        b.kernel()
        np.testing.assert_allclose([mean.e_tot+a.e_corr, mean.e_tot+b.e_corr],
                                   [exact.reference_energy, fitted.reference_energy],
                                   atol=1.e-10, rtol=0.)
        return a.nuc_grad_method().kernel(), b.make_rdm1(relaxed=True, ao_repr=True)

    default = derivatives()
    # Test only the Krylov dependence cutoff. Restore the unmodified solver
    # before independent finite differences or any subsequent calculation.
    with patch.object(lib, 'krylov', partial(lib.krylov, lindep=1.e-26)):
        tight = derivatives()
    g, d = exact.reference_gradient, fitted.reference_dm1
    ig = np.unravel_index(abs(g-default[0]).argmax(), g.shape)
    p, i, j = np.unravel_index(abs(d-default[1]).argmax(), d.shape)
    op = np.zeros_like(d)
    op[p, i, j] = op[p, j, i] = 1. if i == j else .5

    def conventional(h):
        xyz = mol.atom_coords()
        xyz[ig] += h
        mf = reference(mol.set_geom_(xyz, unit='Bohr', inplace=False))[0]
        return mf.e_tot+mp.UMP2(mf).run().e_corr

    def fit(h):
        mf = reference(mol, potential=h*op)[0]
        return mf.e_tot+DFUMP2(mf, auxbasis=RI).kernel()

    for name, r, k, x, y, fn in [('gradient', g, ig, default[0], tight[0], conventional),
                                 ('density', d, (p, i, j), default[1], tight[1], fit)]:
        fd = central(fn, .001, order=6)
        print(json.dumps(dict(test='UMP2', quantity=name, index=list(map(int, k)),
                              analytic=r[k], finite=fd, default=x[k], refined=y[k],
                              default_error=abs(x-r).max(), refined_error=abs(y-r).max(),
                              finite_error=abs(fd-r[k]))), flush=True)
        np.testing.assert_allclose(r, y, atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(r[k], fd, atol=1.e-7, rtol=0.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--molecular', action='store_true')
    mode.add_argument('--matrices', action='store_true')
    mode.add_argument('--native', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    cpus = int(os.environ.get('SLURM_CPUS_PER_TASK', 1))
    parser.add_argument('--workers', type=int, default=min(4, max(1, cpus//lib.num_threads())),
                        help='CPU processes for displaced molecular references, default 1 '
                             'outside Slurm, up to 4 inside the task CPU allocation')
    opts = parser.parse_args()
    if opts.workers < 1:
        parser.error('workers must be positive')
    if opts.molecular and opts.cpu_only or opts.cartesian and not opts.molecular:
        parser.error('Cartesian checks require --molecular on one GPU')
    if opts.native:
        native_references()
    elif opts.molecular:
        molecular(opts.cartesian, opts.workers)
    elif opts.matrices:
        matrices(not opts.cpu_only)
    else:
        small(not opts.cpu_only)
