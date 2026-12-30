"""Independent controls for relaxed restricted ADC(2) densities and gradients.

    python -m benchmarks.radc_grad --cpu-only
    python -m benchmarks.radc_grad --published
    python -m benchmarks.radc_grad
"""
import argparse
import json

import numpy as np
from pyscf import gto, lib, scf
from pyscf.adc import radc
from pyscf.data.nist import BOHR

from electrolites import radc_grad
from .adc_df import JK, RI, ao_fit, independent as spin_adc
from .radc_cvs import independent as singlet_adc

WATER = 'O 0 0 0; H 0 .8 .4; H .2 -.78 .52'
ORIGIN = np.array([.23, -.31, .47])


def water(basis='sto-3g'):
    return gto.M(atom=WATER, basis=basis, verbose=0)


def reference(mol, *, jk=False, field=None, potential=None, origin=ORIGIN):
    """Start a fresh RHF including +F.r for the electrons. Add -F.ZR separately."""
    mf = scf.RHF(mol)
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
            h += potential
        mf.get_hcore = lambda *args, **kwargs: h
    mf.run(conv_tol=1.e-13, conv_tol_grad=2.e-9, max_cycle=120)
    if not mf.converged:
        raise RuntimeError('independently perturbed RHF did not converge')
    return mf, shift


def solver(mf, kind, *, gpu=False, fit=False, core=(), frozen=(), nroots=3,
           correlate_core=True, include_double_core=True, properties=False):
    """Use the energy-only solve by default. Refine PySCF's host residual explicitly."""
    opts = dict(frozen=frozen or None)
    if gpu:
        from electrolites import adc_gpu, radc_cvs
        if core:
            cls = dict(ip=radc_cvs.CVSIP, ee=radc_cvs.CVSEE)[kind]
            a = cls(mf, core_orbitals=core, correlate_core=correlate_core,
                    include_double_core=include_double_core, **opts)
        else:
            a = adc_gpu.RADC(mf, method_type=kind, **opts)
    else:
        a = radc.RADC(mf, **opts)
        if core:
            if (kind != 'ip' or not correlate_core or not include_double_core
                    or tuple(core) != tuple(np.flatnonzero(a.get_frozen_mask())[:len(core)])):
                raise ValueError('native PySCF requires a prefix IP-CVS selection')
            a.ncvs = len(core)
        a.method_type, a.if_heri_eris = kind, True
    if fit:
        a.density_fit(auxbasis=RI)
    a.compute_properties, a.approx_trans_moments = properties, not properties
    a.conv_tol, a.tol_residual = 1.e-12, 1.e-9
    a.max_cycle, a.max_space = 160, 80
    data = a.kernel(nroots=nroots)
    if not gpu:
        es = a._adc_es
        sigma, diag = es.gen_matvec(eris=data[-1])
        conv, e, u = lib.linalg_helper.davidson_nosym1(
            lambda xs: [sigma(x.copy()) for x in xs], list(es.U.T.copy()), diag,
            nroots=nroots, tol=1.e-13, tol_residual=1.e-10, lindep=1.e-26,
            max_cycle=160, max_space=80, verbose=0)
        if not np.all(conv):
            raise RuntimeError('CPU RADC refinement failed')
        es.E, es.U = e, np.asarray(u).T.copy()
        if properties:
            es.P, es.X = es.get_properties(nroots)
    return a


def independent(mf, kind, *, fit=False, core=(), frozen=(), correlate_core=True,
                include_double_core=True):
    """First state from spin orbitals or singlet-projected determinants.

    The Coulomb metric, ground energy and Hamiltonian are independent
    of the ADC implementation being tested. Return total and MP2 energies.
    """
    eri = ao_fit(mf.mol) if fit else None
    if kind == 'ee' or core:
        holes = core if core else tuple(np.flatnonzero(mf.mo_occ))
        data = singlet_adc(mf, kind, holes, frozen, eri=eri, nroots=1,
                           correlate_core=correlate_core, include_double_core=include_double_core)
    else:
        data = spin_adc(mf.to_uhf(), eri, kind, frozen=(frozen, frozen), nroots=1)
    return mf.e_tot + data.mp2 + np.array([data.energy[0], 0.])


def central(fn, step, order=4):
    """Symmetric two-, four- or six-point difference."""
    weights = {2: (.5,), 4: (2./3, -1./12), 6: (.75, -.15, 1./60)}
    return sum(w*(fn(i*step)-fn(-i*step)) for i, w in enumerate(weights[order], 1))/step


def directional(mol, systems, *, jk=False, field=None, motion=None, potential=None,
                step=2.e-4, order=4):
    """Use one independently reoptimized reference per stencil point."""
    def energy(h):
        geom = mol if motion is None else mol.set_geom_(mol.atom_coords()+h*motion,
                                                        unit='Bohr', inplace=False)
        mf, shift = reference(geom, jk=jk, field=None if field is None else h*field,
                              potential=None if potential is None else h*potential)
        return np.array([independent(mf, **s) for s in systems])+shift
    return central(energy, step, order)


def small(gpu):
    mol = water()
    field = np.array([.3, -.8, .45])
    motion = np.array([[.17, -.24, .21], [.35, .5, -.38], [-.42, .07, .36]])
    a = np.random.default_rng(736).normal(size=(mol.nao, mol.nao))
    op = .1*(a+a.T)
    for jk in (False, True):
        mf = reference(mol, jk=jk)[0]
        systems = []
        for fit in ((False, True) if gpu or not jk else (True,)):
            for kind in ('ip', 'ea', 'ee'):
                # nocc=3, nvir=2 is the ambiguous packed-ovvv case in native PySCF.
                frozen = (0, 1) if gpu else (0, 1, 2)
                systems.append(dict(kind=kind, fit=fit, frozen=frozen))
            systems.append(dict(kind='ip', fit=fit, frozen=(1, 2), core=(0,)))
            if gpu:
                for kind in ('ip', 'ee'):
                    for corr, both in ((False, False), (True, False), (False, True), (True, True)):
                        if kind == 'ip' and corr and both:
                            continue
                        systems.append(dict(kind=kind, fit=fit, frozen=(1, 2), core=(0,),
                                            correlate_core=corr, include_double_core=both))
        analytic = []
        for s in systems:
            a = solver(mf, gpu=gpu, **s)
            r = radc_grad.kernel(a, origin=ORIGIN, root_tol=2.e-8)
            e = independent(mf, **s)
            np.testing.assert_allclose((r.energy, r.reference_energy), e, atol=2.e-9, rtol=0.)
            analytic.append(r)
        f = directional(mol, systems, jk=jk, field=field)
        g = directional(mol, systems, jk=jk, motion=motion)
        d = directional(mol, systems, jk=jk, potential=op)
        for s, r, ef, eg, ed in zip(systems, analytic, f, g, d, strict=True):
            err = dict(field=max(abs(-np.array([r.dipole, r.reference_dipole]) @ field-ef)),
                       nuclear=max(abs(np.einsum('nij,ij->n', [r.gradient, r.reference_gradient],
                                                  motion)-eg)),
                       density=max(abs(np.einsum('nij,ij->n', [r.dm1, r.reference_dm1], op)-ed)))
            print(json.dumps(dict(test='determinant', jk=jk, **s, errors=err, energy=r.energy,
                                  dipole=r.dipole.tolist(), gradient=r.gradient.tolist(),
                                  gap=r.gap, residual=r.root_residual)), flush=True)
            if max(err.values()) > 5.e-7:
                raise AssertionError('discrepancy against a reoptimized determinant control')


def published(gpu):
    """Rehn et al. JPCA 128, 8795, SI (14) and Tables 1–3. Units Eh/Bohr."""
    for a, b, charge, basis, cart, values in [
            ('Li', 'H', 0, 'sto-3g', False, (-.08976170, -.06581230)),
            ('N', 'O', 1, '6-31g', False, (-.10577807, -.00676818)),
            ('Na', 'F', 0, 'cc-pvdz', False, (-.67961430, -.89761843)),
            ('Na', 'F', 0, 'cc-pvdz', True, (-.67961430, -.89761843))]:
        def molecule(r):
            return gto.M(atom=f'{a} 0 0 0; {b} 0 0 {r}', basis=basis, charge=charge,
                         cart=cart, verbose=0)

        mf = reference(molecule(1.3))[0]
        for kind, value in zip(('ip', 'ea'), values, strict=True):
            s = solver(mf, kind, gpu=gpu, nroots=4)
            r = radc_grad.kernel(s, group_degenerate=True, root_tol=2.e-8)

            def energy(h):
                new = solver(reference(molecule(1.3+h))[0], kind, nroots=4)
                return new.scf_energy+new.e_corr+np.mean(new._adc_es.E[list(r.indices)])

            fd = central(energy, .001, 6)*BOHR
            actual = r.gradient[1, 2]
            print(json.dumps(dict(test='published', system=a+b, basis=basis, charge=charge,
                                  kind=kind, cart=cart, roots=r.indices, energy=r.energy, analytic=actual,
                                  finite=fd, published=value, error=abs(fd-actual),
                                  literature_error=abs(value-actual))), flush=True)
            if abs(fd-actual) > 1.e-6:
                raise AssertionError('discrepancy against sixth-order differences')


def diagnose(gpu):
    """Resolve the NO+ IP root assignment by diagonalizing an independent spin matrix."""
    from scipy.linalg import eigh
    from .uadc_cvs import spin_orbital

    def molecule(h):
        mol = gto.M(atom=f'N 0 0 0; O 0 0 {1.3+h}', basis='6-31g', charge=1, verbose=0)
        return reference(mol)[0]

    def spin(mf):
        holes = tuple(np.flatnonzero(mf.mo_occ))
        d = spin_orbital(mf.to_uhf(), (holes, holes))
        w = eigh(d.matrix, eigvals_only=True, subset_by_index=(0, 7))
        # Two spin partners per spatial doublet.
        np.testing.assert_allclose(w[::2], w[1::2], atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(w[2:4], w[4:6], atol=1.e-10, rtol=0.)
        return mf.e_tot+d.mp2+w[::2]

    mf = molecule(0.)
    s = solver(mf, 'ip', gpu=gpu, nroots=4, properties=True)
    es = s._adc_es
    energy = spin(mf)
    np.testing.assert_allclose(energy, mf.e_tot+s.e_corr+es.E, atol=1.e-9, rtol=0.)
    fd = central(lambda h: spin(molecule(h)), .001, order=6)*BOHR
    one = radc.RADC(mf)
    one.method_type, one.compute_properties = 'ip', False
    one.max_cycle, one.conv_tol, one.tol_residual = 100, 1.e-12, 1.e-8
    guess = float(one.kernel(nroots=1)[0][0])
    for index in (0, 1):
        r = radc_grad.kernel(s, index=index, group_degenerate=True, root_tol=2.e-8)
        gradient = r.gradient[1, 2]
        y = es.U[:s._nocc, list(r.indices)]
        print(json.dumps(dict(test='NO+ IP assignment', roots=r.indices, ip=r.omega,
                              one_root=guess, singles=(y*y).sum(axis=1).tolist(),
                              gradient=gradient, spin_fd=fd[index], published=-.10577807,
                              error=abs(gradient-fd[index]))), flush=True)
        np.testing.assert_allclose(gradient, fd[index], atol=3.e-7, rtol=0.)


def published_cvs():
    """Optional independent analytic gradients from Brumboiu et al.'s cvs-adc-grad."""
    import adc_gradient
    from .radc_cvs import external_states

    for basis in ('sto-3g', 'cc-pvdz'):
        mol = water(basis)
        mf = reference(mol)[0]
        states = external_states(mf, core=1)
        grad = adc_gradient.gradient(states.reference_state, states.excitation_vector[0],
                                     'cvs-adc2', backend='pyscf', molecule=mol, scf=mf)
        grad.compute_ao()
        external_grad = grad.get_gradient()
        a = solver(mf, 'ee', gpu=True, core=(0,), correlate_core=False,
                   include_double_core=False)
        matched = radc_grad.kernel(a)
        all_active = radc_grad.kernel(a, reference='all-active')

        def energies(h, axis):
            xyz = mol.atom_coords()
            xyz.flat[axis] += h
            mean = reference(mol.set_geom_(xyz, unit='Bohr', inplace=False))[0]
            st = external_states(mean, core=1)
            mp = st.ground_state
            corr = [-.25*mp.reference_state.oovv.dot(mp.t2oo), mp.energy_correction(2)]
            return mean.e_tot+st.excitation_energy[0]+np.asarray(corr)

        fd = np.asarray([central(lambda h: energies(h, axis), 5.e-4)
                         for axis in range(mol.natm*3)]).T.reshape(2, -1, 3)
        derivatives = np.stack([matched.gradient, all_active.gradient])
        # Report the error of the external analytic implementation independently.
        # The pass criterion is the derivative of each specified adcc energy.
        axis = int(abs(external_grad-all_active.gradient).argmax())
        refine = central(lambda h: energies(h, axis), 1.e-3, order=6)
        print(json.dumps(dict(test='cvs-adc-grad', basis=basis, omega=matched.omega,
                              adcc_omega=states.excitation_energy[0],
                              gradients=derivatives.tolist(), finite=fd.tolist(),
                              author_gradient=external_grad.tolist(), check_axis=axis,
                              refined=refine.tolist(),
                              original_error=abs(external_grad-matched.gradient).max(),
                              author_error=abs(external_grad-all_active.gradient).max(),
                              author_finite_error=abs(external_grad-fd[1]).max(),
                              finite_error=abs(fd-derivatives).max())), flush=True)
        np.testing.assert_allclose(matched.omega, states.excitation_energy[0], atol=1.e-9, rtol=0.)
        np.testing.assert_allclose(derivatives, fd, atol=2.e-7, rtol=0.)
        np.testing.assert_allclose(derivatives.reshape(2, -1)[:, axis], refine,
                                   atol=2.e-7, rtol=0.)


def external(mf, fit):
    """Separate spin UADC, PySCF IP-CVS and adcc energy calculations."""
    from .adc_df import fitted_reference
    from .radc_cvs import external_states
    from .uadc import native

    eri = ao_fit(mf.mol) if fit else None
    base = fitted_reference(mf, eri) if fit else mf
    data = []
    for k in ('ip', 'ea'):
        u = native(base.to_uhf(), k, frozen=None, nroots=4, approximate=True)[0]
        w = u._adc_es.E
        np.testing.assert_allclose(w[0], w[1], atol=1.e-9, rtol=0.)
        data.append([mf.e_tot+u.e_corr, w[0]])
    a = solver(base, 'ip', core=(0,))
    data.append([mf.e_tot+a.e_corr, a._adc_es.E[0]])
    for core in (0, 1):
        st = external_states(mf, core=core, nroots=3, eri=eri)
        # adcc's public energy_correction(2) includes oc and cc terms
        # even for the CVS matrix. Match the frozen-core reference here.
        mp = st.ground_state
        corr = -.25*mp.reference_state.oovv.dot(mp.t2oo) if core else mp.energy_correction(2)
        data.append([mf.e_tot+corr, st.excitation_energy[0]])
    out = np.asarray(data)
    out[:, 1] += out[:, 0]
    return out


def molecular(cartesian=False):
    """A100 results against reoptimized H2O/cc-pVDZ finite differences."""
    mol = water('cc-pvdz')
    mean = reference(mol)[0]
    systems = ('ip', 'ea', 'cvs-ip', 'ee', 'cvs-ee')
    for fit in (False, True):
        analytic = []
        target = external(mean, fit)
        for i, label in enumerate(systems):
            core = (0,) if label.startswith('cvs-') else ()
            corr = label != 'cvs-ee'
            a = solver(mean, label.split('-')[-1], gpu=True, core=core, fit=fit,
                       correlate_core=corr, include_double_core=corr)
            r = radc_grad.kernel(a, origin=ORIGIN, root_tol=2.e-8)
            np.testing.assert_allclose((r.reference_energy, r.energy), target[i],
                                       atol=1.e-8, rtol=0.)
            analytic.append(r)

        def check(field, motion, step):
            def energies(h):
                geom = mol.set_geom_(mol.atom_coords()+h*motion, unit='Bohr', inplace=False)
                mf, shift = reference(geom, field=h*field)
                return external(mf, fit)+shift

            fd = central(energies, step, order=4)
            derivatives = np.array([[-r.reference_dipole @ field
                                     + np.vdot(r.reference_gradient, motion),
                                     -r.dipole @ field+np.vdot(r.gradient, motion)]
                                    for r in analytic])
            return abs(fd-derivatives)

        fields = np.eye(3) if cartesian else [np.array([.47, .62, -.57])]
        motions = (np.eye(9).reshape(9, 3, 3) if cartesian else
                   [np.array([[.3, .17, .22], [.28, .47, -.38], [-.42, .35, .12]])])
        ferr = np.max([check(f, np.zeros((3, 3)), 3.e-4) for f in fields], axis=0)
        gerr = np.max([check(np.zeros(3), m, 5.e-4) for m in motions], axis=0)
        for i, (label, r) in enumerate(zip(systems, analytic, strict=True)):
            print(json.dumps(dict(test='cc-pVDZ', sector=label, fit=fit, energy=r.energy,
                                  omega=r.omega, dipole=r.dipole.tolist(),
                                  gradient=r.gradient.tolist(), cartesian=cartesian,
                                  field_errors=ferr[i].tolist(), gradient_errors=gerr[i].tolist(),
                                  root=r.root_residual, orbital=r.orbital_residual,
                                  z=r.z_residual, reconstruction=r.density_error)), flush=True)
        if max(ferr.max(), gerr.max()) > 2.e-6:
            raise AssertionError('molecular finite differences exceed tolerance')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--published', action='store_true')
    mode.add_argument('--published-cvs', action='store_true',
                      help='compare to the optional cvs-adc-grad package and adcc')
    mode.add_argument('--diagnose', action='store_true')
    mode.add_argument('--molecular', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    opts = parser.parse_args()
    if (opts.molecular or opts.published_cvs) and opts.cpu_only:
        parser.error('the adcc comparisons require one GPU')
    if opts.cartesian and not opts.molecular:
        parser.error('Cartesian checks require --molecular')
    if opts.molecular:
        molecular(opts.cartesian)
    elif opts.published_cvs:
        published_cvs()
    elif opts.diagnose:
        diagnose(not opts.cpu_only)
    else:
        (published if opts.published else small)(not opts.cpu_only)
