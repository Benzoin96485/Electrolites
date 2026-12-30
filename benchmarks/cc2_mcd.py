"""Independent CC2 MCD controls and optional CPU/A100 comparisons."""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import gto, scf

from benchmarks._cc2_mcd_determinants import FiniteField
from benchmarks._cc_mcd_sos import _epsilon as _epsilon
from benchmarks._cc_mcd_sos import broaden, faraday_from_states, magnetic, spectrum_from_states
from benchmarks.cc2_quadratic import atom_pair
from benchmarks.cc2_response import defect, molecule
from benchmarks.ccsdtq_orca import CASES, reference
from electrolites.cc2_mcd import mcd
from electrolites.cc2_response import CC2

ORIGIN = np.array([.72, -.35, .19])
FREQ = [0., .1, .13j, .102+.021j]


def spectrum(mf, z, origin=ORIGIN):
    """One electron, explicit SOS using all six orderings and analytic slopes."""
    c, e = mf.mo_coeff[0], mf.mo_energy[0]
    r = c.T @ mf.mol.intor('int1e_r') @ c
    h = c.T @ magnetic(mf.mol, origin) @ c
    return spectrum_from_states(e, r, h, z)


def cases(name, fit=None):
    mf = reference(name)
    best = mf.copy()
    for _ in range(40):
        if defect(mf) < 1.e-13:
            break
        mf.mo_energy, mf.mo_coeff = mf.eig(mf.get_fock(), mf.get_ovlp())
        if defect(mf) < defect(best):
            best = mf.copy()
    best.e_tot = best.energy_tot()
    n = CASES[name][3]
    return (CC2(best, frozen=n, auxbasis=fit, tol=1.e-10),
            FiniteField(best, ORIGIN, n, auxbasis=fit))


def finite(q, d, shifts=FREQ, steps=(.002, .001)):
    result = mcd(q, shifts, origin=ORIGIN, allow_unrestricted=True)
    t = result['dalpha_dB']
    tests = [d.derivative(h, shifts) for h in steps]
    tests.append((4*tests[-1]-tests[-2])/3.)
    return dict(dim=len(d.h), energy=abs(q.e_tot-d.e_tot), maximum=abs(t).max(),
                alpha=abs(d.alpha_in_field(np.zeros(3), shifts)-result['alpha']).max(),
                errors=[abs(v-t).max() for v in tests], residual=result['residual'])


def faraday(mf, origin):
    """Andersen Eqs. (3)–(4) using physical moments -r and -L/2."""
    c, e = mf.mo_coeff[0], mf.mo_energy[0]
    d = -(c.T @ mf.mol.intor('int1e_r') @ c)
    m = -(c.T @ magnetic(mf.mol, origin) @ c)
    return faraday_from_states(e, d, m)


def hydrogen():
    mol = gto.M(atom='H 0 0 0', spin=1, basis='cc-pvdz', verbose=0)
    return scf.UHF(mol).run(conv_tol=1.e-13)


def triangle():
    # Scalene, no p-state degeneracies. Only the B term survives.
    mol = gto.M(atom='H 0 0 0; H .6 .12 0; H -.32 .76 .2', spin=1, charge=2,
                basis='6-31g**', verbose=0)
    return scf.UHF(mol).run(conv_tol=1.e-13)


def poles(mf, origin, *, gpu=False):
    terms = faraday(mf, origin)
    root = terms[np.argmax(abs(terms[:, 1])+abs(terms[:, 2])), 0]
    widths = np.array([.05, .01, .0045563, .001, .0001])
    shifts = root+(-.6+1j)*widths
    bb, aa = broaden(terms, shifts)
    result = mcd(mf, shifts, origin=origin, allow_unrestricted=True, derivatives=True,
                 device='gpu' if gpu else 'cpu', tol=1.e-10)
    for i, z in enumerate(shifts):
        exact, slope = spectrum(mf, z, origin)
        t = result['dalpha_dB'][i]
        dr = result['d2alpha_dB_dz'][i]
        yield dict(z=str(z), a=aa[i], b=bb[i], raw_mcd=result['raw_mcd'][i],
                   tensor_error=abs(t-exact).max()/abs(exact).max(),
                   slope_error=abs(dr-slope).max()/abs(slope).max(),
                   raw_error=abs(result['raw_mcd'][i]/(aa[i]+bb[i])-1))


def compare(name, basis, fit, gpu=False, krylov=False, fresh=False):
    """Use the same orbitals, and optionally fresh GPU SCF calculations."""
    mf = molecule(name, basis)
    ref = None
    for device in (['cpu', 'gpu'] if gpu else ['cpu']):
        for solver in (['direct', 'krylov'] if krylov else ['direct']):
            for new in ([False, True] if fresh and device == 'gpu' and solver == 'direct'
                        else [False]):
                base = molecule(name, basis, gpu=True) if new else mf
                start = perf_counter()
                q = CC2(base, frozen=1, auxbasis=fit, tol=1.e-9, device=device, solver=solver)
                setup = perf_counter()-start
                start = perf_counter()
                out = mcd(q, FREQ, allow_unrestricted=True, derivatives=True)
                duration = perf_counter()-start
                if ref is None:
                    ref = out
                errors = {key: float(np.max(abs(ref[key]-out[key]))) for key in
                          ('alpha', 'dalpha_dB', 'd2alpha_dB_dz', 'raw_mcd', 'theta_mcd')}
                yield dict(name=name, basis=basis, auxbasis=fit, device=device, solver=solver,
                           fresh=new, setup=setup, seconds=duration, residual=out['residual'],
                           maximum=abs(out['dalpha_dB']).max(), errors=errors)


def orbital_control(basis, fit):
    """Compare independent UHF solutions before and after the same host refinement."""
    from benchmarks.cc2_quadratic_orbitals import refine

    cpu = molecule('nh2', basis)
    gpu = molecule('nh2', basis, gpu=True)
    on_host = gpu.to_cpu()

    def calc(mf):
        return mcd(mf, FREQ, frozen=1, auxbasis=fit, allow_unrestricted=True,
                   derivatives=True, tol=1.e-10)

    cpu2, gpu2 = refine(cpu), refine(on_host)
    results = list(map(calc, [cpu, gpu, on_host, cpu2, gpu2]))
    for label, a, b in [('fresh', 0, 1), ('gpu-backend', 2, 1), ('refined', 3, 4)]:
        err = {}
        for k in ('alpha', 'dalpha_dB', 'd2alpha_dB_dz', 'raw_mcd'):
            scale = float(abs(results[a][k]).max())
            delta = float(abs(results[a][k]-results[b][k]).max())
            err[k] = dict(absolute=delta, relative=delta/scale)
        yield dict(basis=basis, comparison=label, errors=err,
                   host_fock_defects=[defect(mf) for mf in (cpu, on_host, cpu2, gpu2)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--finite', action='store_true')
    p.add_argument('--poles', action='store_true')
    p.add_argument('--compare', action='store_true')
    p.add_argument('--orbitals', action='store_true', help='fresh NH2 UHF control, needs a GPU')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--krylov', action='store_true')
    p.add_argument('--fresh', action='store_true')
    p.add_argument('--fit', action='store_true')
    p.add_argument('--basis', default='sto-3g')
    a = p.parse_args()
    fit = 'def2-svp-ri' if a.fit else None
    if a.orbitals:
        for row in orbital_control(a.basis, fit):
            print(json.dumps(row), flush=True)
    if a.finite:
        for name in ('h4', 'water', 'nh2', 'ch2'):
            q, d = cases(name, fit)
            steps = (.0001, .00005) if name in ('nh2', 'ch2') else (.002, .001)
            print(json.dumps(dict(name=name, fit=fit, steps=steps,
                                  **finite(q, d, steps=steps))), flush=True)
    if a.poles:
        for mf, point in [(hydrogen(), np.zeros(3)), (atom_pair(), ORIGIN), (triangle(), ORIGIN)]:
            for row in poles(mf, point, gpu=a.gpu):
                print(json.dumps(dict(natoms=mf.mol.natm, **row)), flush=True)
    if a.compare:
        for name in ('water', 'nh2'):
            for row in compare(name, a.basis, fit, a.gpu, a.krylov, a.fresh):
                print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
