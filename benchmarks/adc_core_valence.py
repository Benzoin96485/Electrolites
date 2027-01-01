"""Independent mixed neutral ADC(2) controls. See docs/M3_ADC_CORE_VALENCE.md.

    python -m benchmarks.adc_core_valence --cpu-only
    python -m benchmarks.adc_core_valence --adcc
    python -m benchmarks.adc_core_valence --window
    python -m benchmarks.adc_core_valence --time
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import gto, scf, symm
from pyscf.adc import radc, uadc
from pyscf.data import nist

from electrolites import adc_ops

from .adc_df import RI, ao_fit
from .adc_esa import ORIGIN, errors
from .adc_ops import direct, reference, solver
from .radc_cvs import _highest_weight, external_states
from .uadc_xas import determinants

WATER = 'O 0 0 0; H 0 .757 .586; H 0 -.757 .586'


def valence(mf, frozen, gpu=False, fit=False, nroots=3):
    if gpu or not fit:
        return solver(mf, nroots, frozen=frozen, gpu=gpu, fit=fit)
    parent = (radc.RADC(mf, frozen=frozen) if mf.mo_occ.ndim == 1
              else uadc.UADC(mf, frozen=(frozen, frozen)))
    parent = parent.density_fit(auxbasis=RI)
    parent.method_type, parent.approx_trans_moments = 'ee', False
    parent.conv_tol, parent.tol_residual = 1.e-12, 1.e-7
    parent.max_cycle, parent.max_space = 150, 80
    parent.kernel(nroots=nroots)
    return parent


def _errors(mol, result, ve, ce, spin):
    i, j = result['initial'], result['final']
    ref = direct(mol, ce[j]-ve[i], spin.sum(axis=0), result['origin'])
    ref.update(transition_density=spin.sum(axis=0), core_energy=ce, valence_energy=ve)
    delta = errors(result, ref)
    # Use all components to set a common sign even for dark spin sums.
    x = result['spin_transition_density']
    sign = np.where((spin*x).sum(axis=(0, 2, 3)) < 0., -1., 1.)
    delta['spin'] = float(np.max(abs(spin - x*sign[None, :, None, None])))
    return delta


def determinant_errors(mf, result, spectators, *, fit=False):
    """Slater-Condon matrices with disjoint valence/core determinant lists."""
    restricted = mf.mo_occ.ndim == 1
    core = result['core_orbitals']
    spin_basis = _highest_weight if restricted else None
    if result.get('multiplicity') == 3:
        from .radc_triplet import _spin_one
        spin_basis = _spin_one
    elif restricted:
        core = (core, core)
    nv = len(result['valence_energy'])
    ref = determinants(
        mf.to_uhf(), core, nroots=len(result['core_energy']), mixed_valence_roots=nv,
        frozen=(spectators, spectators), include_double_core=result['include_double_core'],
        spin_basis=spin_basis, ao_eri=ao_fit(mf.mol) if fit else None,
        state_pairs=list(zip(result['initial'], result['final']+nv, strict=True)))
    return _errors(mf.mol, result, ref.energy[:nv], ref.energy[nv:], ref.state_pairs)


def adcc_states(mf, result, *, eri=None):
    """Use adcc for both solves, CVS transfer, MP amplitudes and the ISR operator.

    Only a common contiguous prefix of core orbitals is used here. Embed
    adcc's frozen valence amplitudes and MP difference density by matching
    its spin-orbital labels. No Electrolites densities, orbital mappings,
    solver vectors or MP data are used on the reference side.
    """
    import adcc
    adcc.set_n_threads(1)
    restricted = mf.mo_occ.ndim == 1
    cores = result['core_orbitals']
    triplet = result.get('multiplicity') == 3
    if triplet:
        if not restricted or cores[0] != cores[1]:
            raise ValueError('use a common RHF core for both triplet spin channels')
        cores = cores[0]
    nc = len(cores) if restricted else len(cores[0])
    prefix = tuple(range(nc))
    if (cores != (prefix if restricted else (prefix, prefix)) or result['include_double_core']):
        raise ValueError('adcc control requires a core prefix and singly core-excited states')
    n = len(result['valence_energy'])
    val = external_states(mf, 0, n, eri, triplet=triplet, frozen=nc)
    core = external_states(mf, nc, len(result['core_energy']), eri, triplet=triplet)
    pad, c, ground = adcc_embed(mf, val, core)
    v = [adcc.AmplitudeVector(ph=pad(c[0].ph, x.ph), pphh=pad(c[0].pphh, x.pphh))
         for x in val.excitation_vector]
    return val, core, v, c, ground


def adcc_embed(mf, val, core):
    """Transfer adcc vectors and the core-frozen MP reference into the full space."""
    import adcc
    from adcc.backends.pyscf import import_scf
    from adcc.projection import transfer_cvs_to_full

    full = adcc.AdcMatrix('adc2', import_scf(mf))
    c = transfer_cvs_to_full(core, full)
    occupied = full.mospaces.occupied_orbitals
    use = [occupied.index(i) for i in val.matrix.mospaces.occupied_orbitals]

    def pad(dst, src):
        x = np.zeros(dst.shape)
        indices = [use if s == 'o1' else np.arange(n)
                   for s, n in zip(dst.subspaces, dst.shape, strict=True)]
        x[np.ix_(*indices)] = src.to_ndarray()
        y = dst.zeros_like()
        y.set_from_ndarray(x, 1.e-9)
        return y

    mp = full.ground_state
    t = pad(mp.t2oo, val.ground_state.t2oo)
    dm = mp.mp2_diffdm
    for key in ('oo', 'ov', 'vv'):
        setattr(dm, key, pad(getattr(dm, key), getattr(val.ground_state.mp2_diffdm, key)))

    class Frozen(adcc.LazyMp):
        def t2(self, space):
            assert space == 'o1o1v1v1'
            return t

        @property
        def mp2_diffdm(self):
            return dm

    return pad, c, Frozen(mp.reference_state)


def adcc_errors(mf, result, *, eri=None):
    from adcc.adc_pp.state2state_transition_dm import state2state_transition_dm
    val, core, v, c, ground = adcc_states(mf, result, eri=eri)
    # adcc uses final-state bra. Its real AO arrays are in the Tr(O D)
    # convention needed here for the reverse matrix element.
    blocks = []
    for i, j in zip(result['initial'], result['final'], strict=True):
        d = state2state_transition_dm('adc2', ground, v[i], c[j])
        blocks.append([a.to_ndarray() for a in d.to_ao_basis()])
    return _errors(mf.mol, result, val.excitation_energy, core.excitation_energy,
                   np.stack(blocks, axis=1))


def water(gpu):
    """List et al. SI S2 symmetry diagnostic. Our core solver uses strict ADC(2)."""
    basis = '6-31+G*'
    mol = gto.M(atom=WATER, verbose=0, basis=basis)
    ref = gto.M(atom=WATER, verbose=0, basis=basis, symmetry='C2v')
    mf = scf.RHF(mol).run(conv_tol=1.e-13)
    a = valence(mf, (0,), gpu=gpu, nroots=4)
    b = adc_ops.core_states(a, (0,), nroots=4)

    def labels(es):
        irr = symm.label_orb_symm(ref, ref.irrep_id, ref.symm_orb, es.mo_coeff, check=False)
        n = es._nocc
        products = irr[:n, None]^irr[None, n:]
        names = []
        for x in es.U[:products.size].T:
            weights = np.bincount(products.ravel(), x*x)
            if weights.max() < .8 or weights.max() < .9999*weights.sum():
                raise RuntimeError('ambiguous symmetry assignment')
            names.append(symm.irrep_id2name('C2v', int(weights.argmax())))
        return names

    vi, ci = labels(a._adc_es), labels(b._adc_es)
    if vi[0] != 'B1' or ci[:2] != ['A1', 'B2']:
        raise RuntimeError('unexpected state ordering for water')
    x = adc_ops.core_valence(a, b, multipoles=True, semiclassical=True)
    y = adc_ops.core_valence(a, b, direction='emission')
    if not (x['f_length'][0] > .04 and x['f_length'][1] < 1.e-18):
        raise RuntimeError('unexpected allowed or dipole-forbidden water transition')
    return dict(source='water', basis=basis, gpu=gpu, valence_irrep=vi, core_irrep=ci,
                valence_ev=(x['valence_energy']*nist.HARTREE2EV).tolist(),
                core_ev=(x['core_energy']*nist.HARTREE2EV).tolist(),
                absorption_ev=x['energy_ev'].tolist(), f_length=x['f_length'].tolist(),
                f_velocity=x['f_velocity'].tolist(), f_semiclassical=x['f_semiclassical'].tolist(),
                xes_ev=y['energy_ev'].tolist(), rate_length_s=y['rate_length_s'].tolist())


def controls(gpu, external):
    for charge in (0, 1):
        mf = reference(charge)
        if external:
            # The UHF example selects one oxygen orbital. With two selected
            # the installed PySCF 2.13 valence OVvv unpacker misidentifies
            # its packed axis for exactly six active beta holes.
            core = (0,) if charge else (0, 1)
            cases = [(False, False, ())]
        else:
            core = (0, 1)
            cases = [(fit, both, tuple(range(2, 5 if both else 7)))
                     for fit in (False, True) for both in (False, True)]
        for fit, both, spectators in cases:
            a = valence(mf, core+spectators, gpu=gpu, fit=fit)
            c = adc_ops.core_states(a, (core, core) if charge else core, include_double_core=both)
            x = adc_ops.core_valence(a, c, 'all', return_density=True, multipoles=True, origin=ORIGIN)
            delta = (adcc_errors(mf, x) if external
                     else determinant_errors(mf, x, spectators, fit=fit))
            yield dict(source='adcc' if external else 'determinants', gpu=gpu, charge=charge,
                       fit=fit, both=both, spectators=spectators, errors=delta, pairs=len(x['energy']))
            if max(delta.values()) > 1.e-6:
                raise RuntimeError('independent controls disagree')


def adcc_water(gpu):
    """O K-edge controls without additional frozen spectator orbitals."""
    for charge, basis in [(0, '6-31+G*'), (1, 'cc-pvdz')]:
        mol = gto.M(atom=WATER, basis=basis, verbose=0, charge=charge, spin=charge)
        mf = scf.UHF(mol) if charge else scf.RHF(mol)
        mf.run(conv_tol=1.e-13)
        # The fourth UHF eigenvalue is dominated by the fifth diagonal
        # coordinate. A four-root PySCF/adcc window can skip that state.
        a = valence(mf, (0,), gpu=gpu, nroots=6 if charge else 4)
        c = adc_ops.core_states(a, ((0,), (0,)) if charge else (0,), nroots=4)
        x = adc_ops.core_valence(a, c, 'all', multipoles=True, origin=ORIGIN, return_density=True)
        delta = adcc_errors(mf, x)
        yield dict(source='adcc-water', gpu=gpu, charge=charge, basis=basis,
                   core_ev=(x['core_energy']*nist.HARTREE2EV).tolist(), errors=delta,
                   pairs=len(x['energy']))
        if max(delta.values()) > 1.e-6:
            raise RuntimeError('adcc water controls disagree')


def root_window(gpu):
    """Resolve the water cation's fourth valence state independently of Davidson."""
    import adcc
    from adcc.backends.pyscf import import_scf
    from scipy.sparse.linalg import LinearOperator, eigsh
    from .uadc import cpu

    adcc.set_n_threads(1)
    mol = gto.M(atom=WATER, basis='cc-pvdz', verbose=0, charge=1, spin=1)
    mf = scf.UHF(mol).run(conv_tol=1.e-13)
    a = cpu(mf, 'ee', ((0,), (0,)))
    a.if_heri_eris = True
    *_, eris = a.kernel(nroots=4)
    es = a._adc_es
    sigma, diag = es.gen_matvec(eris=eris)
    ns = sum(o*v for o, v in zip(es._nocc, es._nvir, strict=True))
    dim = len(diag)
    # Retain all singles rows. The doubles submatrix is diagonal at
    # strict second order. Check every Ritz vector in the original action.
    rows = np.empty((ns, dim))
    for i in range(ns):
        unit = np.zeros(dim)
        unit[i] = 1.
        rows[i] = sigma(unit)

    def apply(z):
        return np.r_[rows @ z, z[:ns] @ rows[:, ns:] + diag[ns:]*z[ns:]]

    matrix = LinearOperator((dim, dim), matvec=apply, dtype=np.float64)
    e, u = eigsh(matrix, k=12, which='SA', tol=1.e-12, v0=np.random.default_rng(723).normal(size=dim))
    residual = [np.linalg.norm(sigma(x.copy())-w*x) for w, x in zip(e, u.T, strict=True)]
    if not np.all(np.asarray(residual) < 1.e-10):
        raise RuntimeError('large residual in reconstructed ADC(2) action')
    idx = abs(u).argmax(axis=0)
    yield dict(source='ARPACK', dim=dim, singles=ns, energy=e.tolist(), largest=idx.tolist(),
               weight=(u[idx, np.arange(len(e))]**2).tolist(),
               diagonal_rank=(1+np.argsort(np.argsort(diag))[idx]).tolist(),
               max_residual=float(max(residual)))
    for count in (4, 5, 6):
        for label in (['cpu', 'adcc', 'gpu'] if gpu else ['cpu', 'adcc']):
            if label == 'adcc':
                external = adcc.adc2(import_scf(mf), frozen_core=1, conv_tol=1.e-9,
                                     output=None, n_states=count)
                if not external.converged:
                    raise RuntimeError('unconverged adcc window')
                w, f = external.excitation_energy, external.oscillator_strength
            else:
                from electrolites._population import host
                states = valence(mf, (0,), gpu=label == 'gpu', nroots=count)._adc_es
                w, f = host(states.E), host(states.P)
            roots = abs(e[:, None]-w).argmin(axis=0)
            if not np.allclose(w, e[roots], atol=1.e-8, rtol=0.):
                raise RuntimeError('root outside the ARPACK reference')
            yield dict(source=label, nroots=count, energy=w.tolist(), roots=roots.tolist(),
                       f_length=f.tolist())


def timing(mf, nroots, gpu, repeat):
    def sync():
        if gpu:
            import cupy as cp
            cp.cuda.get_current_stream().synchronize()

    sync()
    start = perf_counter()
    a = valence(mf, (0, 1), gpu=gpu, nroots=nroots)
    sync()
    t1 = perf_counter()
    c = adc_ops.core_states(a, (0, 1), nroots=nroots)
    sync()
    t2 = perf_counter()
    elapsed = []
    for _ in range(repeat+1):
        sync()
        t = perf_counter()
        x = adc_ops.core_valence(a, c, 'all', return_density=True)
        sync()
        elapsed.append(perf_counter()-t)
    return x, dict(source='timing', basis=mf.mol.basis, nao=mf.mol.nao, gpu=gpu,
                   nroots=nroots, pairs=len(x['energy']), valence_s=t1-start, core_s=t2-t1,
                   first_s=elapsed[0], warm_s=float(np.median(elapsed[1:])), repeat=repeat)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cpu-only', action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--adcc', action='store_true')
    mode.add_argument('--window', action='store_true')
    mode.add_argument('--time', action='store_true')
    p.add_argument('--basis', nargs='+', default=['sto-3g', 'cc-pvdz'])
    p.add_argument('--nroots', type=int, default=4)
    p.add_argument('--repeat', type=int, default=3)
    args = p.parse_args()

    def report(row):
        print(json.dumps(row), flush=True)

    if args.window:
        for row in root_window(not args.cpu_only):
            report(row)
    elif args.time:
        if args.repeat < 1:
            p.error('--repeat must be positive')
        for basis in args.basis:
            mf = reference(basis=basis)
            cpu, stats = timing(mf, args.nroots, False, args.repeat)
            report(stats)
            if not args.cpu_only:
                gpu, stats = timing(mf, args.nroots, True, args.repeat)
                delta = errors(gpu, {k: cpu[k] for k in ('energy', 'f_length', 'f_velocity',
                                                          'transition_density')})
                report(dict(stats, errors=delta))
                if max(delta.values()) > 1.e-6:
                    raise RuntimeError('CPU/GPU timing check failed')
    else:
        for gpu in ([False] if args.cpu_only else [False, True]):
            for row in controls(gpu, args.adcc):
                report(row)
            if args.adcc:
                for row in adcc_water(gpu):
                    report(row)
            else:
                report(water(gpu))


if __name__ == '__main__':
    main()
