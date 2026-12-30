"""Independent spin-resolved electronic and scattering controls.

    python -m benchmarks.adc_rixs --cpu-only
    python -m benchmarks.adc_rixs --adcc
    python -m benchmarks.adc_rixs --window
    python -m benchmarks.adc_rixs --time

See docs/M3_ADC_RIXS.md for assumptions and the comparison protocol.
"""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import gto, scf
from pyscf.data.nist import ALPHA, HARTREE2EV
from scipy import constants

from electrolites import adc_rixs, adc_ops

from .adc_core_valence import WATER, adcc_states, valence
from .adc_df import ao_fit
from .adc_esa import ORIGIN
from .adc_ops import reference
from .radc_cvs import _highest_weight
from .uadc_xas import determinants


def determinant_reference(mf, result, spectators, fit=False):
    """One independent Fock-space construction for both scattering legs."""
    restricted = mf.mo_occ.ndim == 1
    core = result['core_orbitals']
    nv, nc = len(result['valence_energy']), len(result['core_energy'])
    ref = determinants(
        mf.to_uhf(), (core, core) if restricted else core, nroots=nc, mixed_valence_roots=nv,
        frozen=(spectators, spectators), include_double_core=result['include_double_core'],
        spin_basis=_highest_weight if restricted else None, ao_eri=ao_fit(mf.mol) if fit else None,
        state_pairs=[(i, nv+j) for i in range(nv) for j in range(nc)])
    r = mf.mol.intor_symmetric('int1e_r', comp=3)
    a = np.einsum('xpq,siqp->six', r, ref.transition[:, nv:])
    b = np.einsum('xpq,siqp->six', r, ref.state_pairs).reshape(2, nv, nc, 3)
    return ref.energy[:nv], ref.energy[nv:], a, b


def adcc_reference(mf, result):
    """Independent signed adcc XAS and state-to-state dipole operators."""
    from adcc.adc_pp.state2state_transition_dm import state2state_transition_dm
    val, core, v, c, ground = adcc_states(mf, result)
    r = mf.mol.intor_symmetric('int1e_r', comp=3)

    def moment(dm):
        return np.array([np.einsum('xpq,qp->x', r, z.to_ndarray()) for z in dm.to_ao_basis()])

    a = np.stack(list(map(moment, core.transition_dm)), axis=1)
    b = np.array([[moment(state2state_transition_dm('adc2', ground, i, j))
                   for j in c] for i in v]).transpose(2, 0, 1, 3)
    return val.excitation_energy, core.excitation_energy, a, b


def _photon(incident, scattered):
    """SI photon prefactor for a dipole squared per hartree amplitude."""
    e, c, h = constants.e, constants.c, constants.hbar
    a0 = constants.physical_constants['Bohr radius'][0]
    polarizability = (e*a0)**2/(HARTREE2EV*e)
    return (incident*scattered**3*(e/h)**4
            * (polarizability/(4*np.pi*constants.epsilon_0*c*c*a0))**2)


def _reference(v, c, a, b, x, y, gamma, width, pol):
    """Explicit pole-by-pole KHD sum with a common phase across the two legs."""
    f = np.zeros((len(x), len(v)+1, 3, 3), complex)
    total, direct = [np.zeros((len(x), len(y))) for _ in range(2)]
    absorb = a.sum(axis=0)
    emit = np.concatenate((absorb[None], b.sum(axis=0)))
    for k, w in enumerate(x):
        for m, loss in enumerate(np.r_[0., v*HARTREE2EV]):
            terms = []
            for j, e in enumerate(c):
                residue = np.outer(emit[m, j], absorb[j])
                term = residue/(e-(w+.5j*gamma[j])/HARTREE2EV)
                f[k, m] += term
                terms.append(pol[1].conj() @ term @ pol[0])
            line = (width[m]/2)/np.pi/((y-loss)**2+(width[m]/2)**2)
            scale = _photon(w, np.maximum(w-y, 0.))*line
            total[k] += scale*abs(sum(terms))**2
            direct[k] += scale*sum(abs(t)**2 for t in terms)
    return f, total, direct


def checks(result, reference):
    v, c, a, b = reference
    x = np.unique(np.concatenate((c*HARTREE2EV,
                    np.linspace(c.min()*HARTREE2EV-.4, c.max()*HARTREE2EV+.4, 37))))
    y = np.r_[0., v*HARTREE2EV, np.linspace(-2., v.max()*HARTREE2EV+2., 101)]
    gamma = np.linspace(.3, .7, len(c))
    width = np.linspace(.15, .6, len(v)+1)
    pol = np.array([[1., 1j, -1.], [1j, -1., 1j]])/np.sqrt(3.)
    tensor, total, direct = _reference(v, c, a, b, x, y, gamma, width, pol)
    opts = dict(gamma_ev=gamma, elastic=True)
    amps = adc_rixs.amplitudes(result, x, **opts)['tensor']
    spec = adc_rixs.spectrum(result, x, y, fwhm_ev=width, polarization=pol, block_size=2, **opts)
    # Align one final-state sign across all incident frequencies, core
    # poles, spin channels and polarizations. No fit on the elastic row.
    def products(i, j):
        return np.einsum('six,tfiy->fstixy', i, j)
    residues = products(a, b)
    actual = products(result['spin_absorption'], result['spin_emission'])
    sign = np.where((residues*actual).sum(axis=(1, 2, 3, 4, 5)) < 0., -1., 1.)
    amps[:, 1:] *= sign[None, :, None, None]
    # Report the raw SI difference, then isolate the effect of the
    # PySCF and SciPy constants with the ratio at a fixed 1 eV.
    ratio = _photon(1., 1.)/(ALPHA/HARTREE2EV)**4
    err = dict(energy=max(np.max(abs(result['core_energy']-c)),
                          np.max(abs(result['valence_energy']-v))),
               residue=np.max(abs(actual-sign[:, None, None, None, None, None]*residues)),
               tensor=np.max(abs(amps-tensor)), elastic=np.max(abs(amps[:, 0]-tensor[:, 0])),
               total=np.max(abs(spec['total']-total))/total.max(),
               direct=np.max(abs(spec['direct']-direct))/direct.max(),
               same_constants=max(np.max(abs(ratio*spec[name]-ref))/ref.max()
                                  for name, ref in [('total', total), ('direct', direct)]))
    return {k: float(value) for k, value in err.items()}


def controls(gpu, external):
    for charge in (0, 1):
        core = (0, 1)
        peroxide = reference(charge)
        cases = [(peroxide, core, tuple(range(2, 5 if both else 7)), fit, both, 3, 3)
                 for fit in (False, True) for both in (False, True)]
        if external:
            basis = 'cc-pvdz' if charge else '6-31+G*'
            water = gto.M(atom=WATER, basis=basis, charge=charge, spin=charge, verbose=0)
            mf = (scf.UHF(water) if charge else scf.RHF(water)).run(conv_tol=1.e-13)
            # Six cation roots recover a valence state missed with only four.
            cases = [(mf, (0,), (), False, False, 6 if charge else 4, 4),
                     (peroxide, (0,) if charge else core, (), False, False, 3, 3)]
            if not charge:
                cases.append((reference(0, 'cc-pvdz'), core, (), False, False, 6, 6))
        for mf, holes, frozen, fit, both, nv, nc in cases:
            a = valence(mf, holes+frozen, gpu=gpu, fit=fit, nroots=nv)
            b = adc_ops.core_states(a, (holes, holes) if charge else holes, nroots=nc,
                                    include_double_core=both)
            result = adc_rixs.analyze(a, b, origin=ORIGIN)
            ref = (adcc_reference(mf, result) if external
                   else determinant_reference(mf, result, frozen, fit))
            delta = checks(result, ref)
            yield dict(source='adcc' if external else 'determinants', charge=charge,
                       basis=mf.mol.basis, gpu=gpu, fit=fit, both=both, pairs=nv*nc,
                       errors=delta)
            if max(delta.values()) > 1.e-6:
                raise RuntimeError('independent RIXS controls disagree')


def window(gpu):
    """Change the number of selected intermediate states in the same solve."""
    mf = reference(basis='cc-pvdz')
    a = valence(mf, (0, 1), gpu=gpu, nroots=6)
    b = adc_ops.core_states(a, (0, 1), nroots=6)
    poles = np.asarray(b.E)*HARTREE2EV
    x = np.r_[poles[0], .5*(poles[1]+poles[2]), poles[2], poles[4]]
    y = np.linspace(0., 30., 6001)
    for count in [1, 2, 4, 6]:
        result = adc_rixs.analyze(a, b, core_indices=range(count))
        spec = adc_rixs.spectrum(result, x, y, gamma_ev=.4, fwhm_ev=.5)
        areas = {k: np.trapezoid(spec[k], y, axis=1).tolist()
                 for k in ('total', 'direct', 'interference')}
        yield dict(gpu=gpu, core_count=count, poles_ev=poles.tolist(),
                   incident_ev=x.tolist(), **areas)


def _measure(gpu, function):
    def sync():
        if gpu:
            import cupy
            cupy.cuda.get_current_stream().synchronize()
    elapsed = []
    sync()
    for _ in range(4):
        t = perf_counter()
        result = function()
        sync()
        elapsed.append(perf_counter()-t)
    return result, float(np.median(elapsed[1:]))


def timings(bases, nroots, cpu_only):
    for basis in bases:
        mf = reference(basis=basis)
        cpu = {}
        for gpu in ([False] if cpu_only else [False, True]):
            a = valence(mf, (0, 1), gpu=gpu, nroots=nroots)
            b = adc_ops.core_states(a, (0, 1), nroots=nroots)
            res, elapsed = _measure(gpu, lambda: adc_rixs.analyze(a, b))
            row = dict(basis=basis, nroots=nroots, nao=mf.mol.nao, gpu=gpu, analyze_s=elapsed)
            # Keep identical input grids on both devices.
            if not gpu:
                lo, hi = res['core_energy'][[0, -1]]*HARTREE2EV
                end = res['valence_energy'].max()*HARTREE2EV
                x = np.linspace(lo-1., hi+1., 1024)
                grids = dict(loss_ev=np.linspace(-1., end+1., 2048),
                             emission_ev=np.linspace(lo-end-1., hi+1., 2048))
            for key, y in grids.items():
                def run():
                    return adc_rixs.spectrum(res, x, **{key: y}, gamma_ev=.4, fwhm_ev=.5)

                spec, elapsed = _measure(gpu, run)
                row[key+'_s'] = elapsed
                if not gpu:
                    cpu[key] = spec
                else:
                    err = max(np.max(abs(cpu[key][k]-spec[k])) for k in ('total', 'direct'))
                    row[key+'_relative'] = err/cpu[key]['total'].max()
                    if row[key+'_relative'] > 1.e-6:
                        raise RuntimeError('CPU/GPU RIXS maps disagree')
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-only', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--adcc', action='store_true')
    mode.add_argument('--window', action='store_true')
    mode.add_argument('--time', action='store_true')
    parser.add_argument('--basis', nargs='+', default=['sto-3g', 'cc-pvdz', 'cc-pvtz'])
    parser.add_argument('--nroots', type=int, default=4)
    args = parser.parse_args()
    if args.time:
        for row in timings(args.basis, args.nroots, args.cpu_only):
            print(json.dumps(row), flush=True)
        return
    for gpu in ([False] if args.cpu_only else [False, True]):
        for row in (window(gpu) if args.window else controls(gpu, args.adcc)):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
