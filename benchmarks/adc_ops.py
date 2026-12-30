"""Independent EE-ADC(2) optical controls. See docs/M3_ADC_OPS.md.

    python -m benchmarks.adc_ops --cpu-only
    python -m benchmarks.adc_ops --adcc
    python -m benchmarks.adc_ops --published
"""
import argparse
import json
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo, dft, gto, scf
from pyscf.data.nist import ALPHA

from electrolites import adc_ops

from .adc_df import RI, ao_fit, restricted_reference
from .radc_cvs import external_states, independent
from .uadc import native
from .uadc_xas import determinants


def peroxide(charge=0, basis='sto-3g', *, rotation=None, shift=None):
    """Rounded bond lengths (angstrom) and angles in Scott et al., Sec. III C."""
    oo, oh = 1.452, .967
    angle, twist = np.deg2rad([99.67, 112.16])
    x, z = oh*np.sin(angle), oh*np.cos(angle)
    xyz = np.array([[0., 0., 0.], [0., 0., oo], [x, 0., z],
                    [x*np.cos(twist), x*np.sin(twist), oo-z]])
    if rotation is not None:
        xyz = xyz @ np.asarray(rotation).T
    if shift is not None:
        xyz += shift
    return gto.M(atom=list(zip('OOHH', xyz)), basis=basis, charge=charge, spin=charge, verbose=0)


def reference(charge=0, basis='sto-3g', **kwargs):
    mol = peroxide(charge, basis, **kwargs)
    mf = scf.UHF(mol) if charge else scf.RHF(mol)
    mf.run(conv_tol=1.e-13)
    if not mf.converged:
        raise RuntimeError('peroxide HF did not converge')
    return mf


def solver(mf, nroots=3, *, gpu=False, fit=False, core=(), frozen=(),
           correlate_core=False, include_double_core=False, **kwargs):
    """Use the same canonical orbitals for the CPU or GPU controls."""
    restricted = mf.mo_occ.ndim == 1
    frozen = (frozen if restricted else (frozen, frozen)) if frozen else None
    if not gpu:
        if core or fit:
            raise ValueError('the host solver control uses conventional valence ADC')
        solve = restricted_reference if restricted else native
        return solve(mf, 'ee', frozen, nroots)[0]
    from electrolites import adc_gpu, radc_cvs, uadc_gpu, uadc_xas
    options = dict(frozen=frozen, compute_properties=True, approx_trans_moments=False)
    if core:
        cls = radc_cvs.CVSEE if restricted else uadc_xas.CVSEE
        options.update(core_orbitals=core if restricted else (core, core),
                       correlate_core=correlate_core, include_double_core=include_double_core)
    else:
        cls = adc_gpu.RADC if restricted else uadc_gpu.UADC
    options.update(kwargs)
    a = cls(mf, **options)
    if fit:
        a.density_fit(RI)
    a.conv_tol, a.tol_residual = 1.e-12, 1.e-9
    a.max_cycle, a.max_space = 180, 80
    a.kernel(nroots=nroots)
    return a


def determinant_lines(mf, nroots=3, *, core=(), frozen=(), fit=False,
                      correlate_core=False, include_double_core=False):
    """Explicitly excite the Fock-space determinants and retain the ordered OPDM."""
    eri = ao_fit(mf.mol) if fit else None
    restricted = mf.mo_occ.ndim == 1
    if not core:
        # All occupied holes, all doubles and a fully correlated reference.
        correlate_core = include_double_core = True
        holes = tuple(tuple(np.flatnonzero(n)) for n in mf.to_uhf().mo_occ)
    else:
        holes = (core, core)
    options = dict(correlate_core=correlate_core, include_double_core=include_double_core)
    if restricted:
        ref = independent(mf, 'ee', holes[0], frozen, eri=eri, nroots=nroots, **options)
        return ref.energy, ref.x
    ref = determinants(mf, holes, nroots, frozen=(frozen, frozen), ao_eri=eri, **options)
    return ref.energy, ref.transition.sum(axis=0)


def direct(mol, energy, density, origin):
    """Particle-row transition matrix and a separate magnetic-dipole integral."""
    def evaluate(name):
        return np.einsum('xpq,nqp->nx', mol.intor(name), density)

    def dot(a, b):
        return (a*b).sum(axis=1)

    with mol.with_common_orig(origin):
        d = evaluate('int1e_r')
        v = -evaluate('int1e_ipovlp')
        m = evaluate('int1e_cg_irxp')
        q = evaluate('int1e_rr').reshape(-1, 3, 3)
        a = evaluate('int1e_irp').reshape(-1, 3, 3)
    return dict(energy=energy, dipole=d, velocity=v, angular_momentum=m, quadrupole_length=q,
                quadrupole_velocity=a+a.swapaxes(1, 2), f_length=2*energy*dot(d, d)/3,
                f_velocity=2*dot(v, v)/(3*energy), R_length=.5*dot(d, m),
                R_velocity=.5*dot(v, m)/energy)


def adcc_lines(mf, origin, nroots=3, *, core=(), fit=False):
    """adcc 0.17.0 properties plus its AO transition matrix for velocity Q."""
    if tuple(range(len(core))) != tuple(core):
        raise ValueError('use a prefix core in adcc comparisons')
    st = external_states(mf, len(core), nroots, ao_fit(mf.mol) if fit else None)
    origin = tuple(map(float, origin))
    # adcc 0.17.0's PySCF provider has a non-skew velocity quadrupole
    # (see quadrupole_probe). The ordered transition matrix is usable.
    dm = np.array([sum(m.to_ndarray() for m in t.to_ao_basis()) for t in st.transition_dm])
    qv = direct(mf.mol, st.excitation_energy, dm, origin)['quadrupole_velocity']
    return dict(energy=st.excitation_energy, f_length=st.oscillator_strength,
                f_velocity=st.oscillator_strength_velocity, R_velocity=st.rotatory_strength,
                R_length=st.rotatory_strength_length(origin), dipole=-st.transition_dipole_moment,
                velocity=st.transition_dipole_moment_velocity,
                angular_momentum=2*st.transition_magnetic_dipole_moment(origin),
                quadrupole_length=-st.transition_quadrupole_moment(origin),
                quadrupole_velocity=qv)


def quadrupole_probe():
    """Record the native external operator status separately from ADC spectra."""
    import adcc
    mf = reference(0, 'cc-pvdz')
    origin = (.45, -.38, 1.35)
    st = external_states(mf, core=0)
    with mf.mol.with_common_orig(origin):
        a = mf.mol.intor('int1e_irp').reshape(3, 3, mf.mol.nao, mf.mol.nao)
    b = a+a.swapaxes(0, 1)
    s = np.eye(3)[:, :, None, None]*mf.get_ovlp()

    def skew_error(x):
        return float(abs(x+x.swapaxes(2, 3)).max())

    data = dict(adcc=adcc.__version__, minus_overlap=skew_error(b-s), plus_overlap=skew_error(b+s))
    try:
        st.transition_quadrupole_moment_velocity(origin)
    except RuntimeError as exc:
        data['native_exception'] = str(exc).splitlines()[-1]
    else:
        data['native_exception'] = None
    print(json.dumps(data), flush=True)


def errors(actual, expected):
    """One independent phase for each isolated state, shared across all moments."""
    signed = ('dipole', 'velocity', 'angular_momentum', 'quadrupole_length',
              'quadrupole_velocity')
    a, b = [np.hstack([data[k].reshape(len(data['energy']), -1) for k in signed])
            for data in (actual, expected)]
    phase = np.where((a*b).sum(axis=1) < 0., -1., 1.)
    return {k: float(abs(actual[k]-v*(phase.reshape((-1,)+(1,)*(v.ndim-1))
                                     if k in signed else 1.)).max())
            for k, v in expected.items()}


def real_space(mol, energy, dm, origin, *, level=4):
    """Numerical grid integral of the current and both circular polarizations.

    dm[q,p] = <0|p+ q|n>. Use no multipole integrals or AO Fourier kernel.
    """
    grid = dft.gen_grid.Grids(mol).set(level=level).build()
    ao = dft.numint.eval_ao(mol, grid.coords, deriv=1)
    coords = grid.coords-origin
    density = (ao[0] @ dm * ao[0]).sum(axis=1)
    d = (grid.weights*density) @ coords
    current = np.einsum('pi,xpi->px', ao[0] @ (.5*(dm.T-dm)), ao[1:])
    current *= grid.weights[:, None]
    v = current.sum(axis=0)
    m = np.cross(coords, current).sum(axis=0)
    full = second = diff = 0.
    phi = 2*np.pi*np.arange(12)/12
    for z, weight in zip(*np.polynomial.legendre.leggauss(6), strict=True):
        s = np.sqrt(1-z*z)
        n = np.column_stack((s*np.cos(phi), s*np.sin(phi), np.full(12, z)))
        u = np.column_stack((-np.sin(phi), np.cos(phi), np.zeros(12)))
        w = np.cross(n, u)
        phase = ALPHA*energy*(n @ coords.T)
        wave = np.exp(-1j*phase) @ current
        left = abs(((u-1j*w)*wave).sum(axis=1))**2/2
        right = abs(((u+1j*w)*wave).sum(axis=1))**2/2
        full += weight*(left+right).sum()
        diff += weight*(left-right).sum()
        j0, j1, j2 = (np.cross(n, a) for a in (v, phase @ current, phase**2 @ current))
        second += weight*(j0*j0+j1*j1-j0*j2).sum()
    scale = 1./(24*energy)
    return dict(f_length=2*energy*(d@d)/3, f_velocity=2*(v@v)/(3*energy),
                R_length=.5*(d@m), R_velocity=.5*(v@m)/energy,
                f_semiclassical=scale*full, f_second_velocity=scale*second,
                df_semiclassical=scale*diff, R_semiclassical=3*scale*diff/(4*ALPHA*energy))


def controls(gpu, adcc):
    origin = np.array([.45, -.38, 1.35])
    for charge in (0, 1):
        mf = reference(charge)
        for core in ([(), (0, 1)] if gpu else [()]):
            frozen = tuple(range(2, 7) if core else range(5))
            for fit in ([False, True] if gpu else [False]):
                opts = dict(core=core, fit=fit, frozen=frozen)
                e, dm = determinant_lines(mf, **opts)
                result = adc_ops.analyze(solver(mf, gpu=gpu, **opts), origin=origin,
                                         semiclassical=True)
                delta = errors(result, direct(mf.mol, e, dm, origin))
                grid = real_space(mf.mol, e[0], dm[0], origin)
                real = {k: float(abs(result[k][0]-v)) for k, v in grid.items()}
                print(json.dumps(dict(control='determinants', charge=charge, **opts,
                                      energy=e.tolist(), errors=delta, grid=real)), flush=True)
                if max(delta.values()) > 1.e-7 or max(real.values()) > 1.e-7:
                    raise AssertionError('determinant or current discrepancy')
        if not adcc:
            continue
        mf = reference(charge, basis='cc-pvdz')
        for core in ([(), (0, 1)] if gpu else [()]):
            for fit in ([False, True] if gpu else [False]):
                opts = dict(core=core, fit=fit)
                ref = adcc_lines(mf, origin, **opts)
                result = adc_ops.analyze(solver(mf, gpu=gpu, **opts), origin=origin,
                                         semiclassical=True)
                delta = errors(result, ref)
                keys = ('energy_ev', 'f_length', 'f_velocity', 'f_semiclassical',
                        'R_length_cgs', 'R_velocity_cgs', 'R_semiclassical_cgs')
                print(json.dumps(dict(control='adcc', charge=charge, **opts, errors=delta,
                                      **{k: result[k].tolist() for k in keys})), flush=True)
                if max(delta.values()) > 2.e-7:
                    raise AssertionError('adcc discrepancy')


def host_pairs(mf):
    """Exact conventional host AO-to-MO transformation, packed triangular pairs."""
    ao = mf._eri
    if ao is None:
        ao = mf.mol.intor('int2e', aosym='s8')
    n = mf.mo_coeff.shape[1]
    pairs = n*(n+1)//2
    return ao2mo.incore.full(ao, mf.mo_coeff).reshape(pairs, pairs)


def conventional_blocks(adc, pairs, xp, *, with_vvvv=True):
    """Expand exact host pairs directly into the restricted device layouts."""
    active = np.flatnonzero(adc.get_frozen_mask())
    i, j = active[:, None], active[None, :]
    high = np.maximum(i, j)
    index = xp.asarray((high*(high+1)//2 + np.minimum(i, j)).astype(np.int32))
    o, v = adc._nocc, adc._nvir
    axis = {'o': slice(0, o), 'v': slice(o, None)}
    ints = SimpleNamespace(Lov=None, Lvv=None)
    for key in ('oooo', 'ovoo', 'oovv', 'ovvo', 'ovvv'):
        a, b, c, d = (axis[k] for k in key)
        setattr(ints, key, pairs[index[a, b][:, :, None, None], index[c, d]])
    if not with_vvvv:
        ints.vvvv = None
        return ints
    vv = index[o:, o:]
    # Destination rows ab, columns cd, value (ac|bd). Keep one a-slab
    # while expanding to avoid two simultaneous four-virtual tensors.
    out = xp.empty((v, v, v, v))
    for a in range(v):
        out[a] = pairs[vv[a, :, None, None], vv].transpose(1, 0, 2)
    ints.vvvv = out.reshape(v*v, v*v)
    return ints


def published(host_eris=False):
    """Scott et al. Table III geometry, with explicit RI or packed conventional ERIs."""
    import cupy as cp
    from electrolites.adc_gpu import RADC

    # Install basis_set_exchange for this optional 188-AO basis.
    mol = peroxide(basis='d-aug-cc-pVTZ')
    mf = scf.RHF(mol).run(max_memory=14000, conv_tol=1.e-11,
                          conv_tol_grad=1.e-6, max_cycle=100)
    if not mf.converged:
        raise RuntimeError('d-aug-cc-pVTZ RHF failed')
    pairs = cp.asarray(host_pairs(mf)) if host_eris else None
    mf._eri = None
    aux = None if host_eris else 'aug-cc-pvtz-ri'
    for frozen in (None, 2):
        adc = RADC(mf, frozen=frozen, compute_properties=True, approx_trans_moments=False)
        if aux:
            adc.density_fit(aux)
        adc.conv_tol, adc.tol_residual = 1.e-11, 5.e-8
        adc.max_cycle, adc.max_space = 140, 110
        eris = conventional_blocks(adc, pairs, cp) if host_eris else None
        adc.kernel(nroots=9, eris=eris)
        result = adc_ops.analyze(adc, origin=(0., 0., 0.), semiclassical=True)
        keys = ('energy_ev', 'f_length', 'f_velocity', 'R_length_cgs',
                'R_velocity_cgs', 'R_semiclassical_cgs')
        print(json.dumps(dict(frozen=frozen, aux=aux, hf=mf.e_tot,
                              **{k: result[k].tolist() for k in keys})), flush=True)
        del adc, eris
        cp.get_default_memory_pool().free_all_blocks()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    parser.add_argument('--adcc', action='store_true')
    parser.add_argument('--quadrupole-probe', action='store_true')
    parser.add_argument('--published', action='store_true')
    parser.add_argument('--host-eris', action='store_true')
    args = parser.parse_args()
    if args.host_eris and not args.published:
        parser.error('use --host-eris with --published')
    if args.quadrupole_probe:
        quadrupole_probe()
    elif args.published:
        published(args.host_eris)
    else:
        controls(not args.cpu_only, args.adcc)
