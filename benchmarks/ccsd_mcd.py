"""CCSD MCD with determinant, real-frequency, and device controls."""
import argparse
import json
from time import perf_counter

import numpy as np
from pyscf import gto, lib, scf
from scipy import constants

from benchmarks._cc_mcd_sos import broaden
from benchmarks._ccsd_mcd_determinants import FiniteField, FullCI
from benchmarks._ccsd_quadratic_determinants import hydrogen
from benchmarks.ccsd_quadratic import model, reference
from electrolites.ccsd_mcd import mcd

ORIGIN = np.array([.72, -.35, .19])
FREQ = [.075, .086+.014j, .1j]


def finite(spin):
    mf, _ = hydrogen(spin)
    d = FiniteField(mf, ORIGIN)
    mc = model(mf, frozen=0, tight=True)
    out = mcd(mc, FREQ, origin=ORIGIN, allow_unrestricted=True, tol=1.e-10)
    t = out['dalpha_dB']
    steps = [.001, .0005]
    controls = [d.derivative(FREQ, h) for h in steps]
    controls.append((4*controls[-1]-controls[0])/3)
    return dict(spin=spin, steps=steps, dim=len(d.h), energy=abs(d.energy-mc.e_tot),
                fci=d.energy-d.nuc-np.linalg.eigvalsh(d.h)[0],
                alpha=abs(out['alpha']-d.alpha(np.zeros(3), FREQ)).max(),
                maximum=abs(t).max(), errors=[abs(t-u).max() for u in controls],
                residual=out['residual'])


def two_electrons(kind):
    spec = {
        'he': ('He 0 0 0', 0, 'cc-pvdz'),
        'heh': ('He 0 0 0; H .3 .5 .6', 1, '6-31g**'),
        'triangle': ('H 0 0 0; H .6 .12 0; H -.32 .76 .2', 1, '6-31g')}
    atoms, charge, basis = spec[kind]
    m = gto.M(atom=atoms, basis=basis, charge=charge, verbose=0)
    return scf.RHF(m).run(conv_tol=1.e-13, conv_tol_grad=2.e-10)


def poles(kind, *, gpu=False, tight=False):
    mf = two_electrons(kind)
    origin = np.zeros(3) if kind == 'he' else ORIGIN
    d = FullCI(mf, origin)
    mc = model(mf, frozen=0, tight=tight or not gpu, gpu=gpu)
    root = d.terms[np.argmax(abs(d.terms[:, 1])+abs(d.terms[:, 2])), 0]
    widths = np.array([.05, .01, .0045563, .001])
    z = root+(-.6+1j)*widths
    b, a = broaden(d.terms, z)
    out = mcd(mc, z, origin=origin, derivatives=True, tol=2.e-9 if gpu else 2.e-10)
    for i, w in enumerate(z):
        chi, dt = d.spectrum(w)
        yield dict(kind=kind, gpu=gpu, tight=tight or not gpu,
                   energy=abs(d.energy-mc.e_tot), root=root,
                   width=widths[i], a=a[i], b=b[i], raw_mcd=out['raw_mcd'][i],
                   relative=abs(chi-out['dalpha_dB'][i]).max()/abs(chi).max(),
                   slope_relative=abs(dt-out['d2alpha_dB_dz'][i]).max()/abs(dt).max(),
                   raw_relative=abs(out['raw_mcd'][i]/(a[i]+b[i])-1),
                   residual=out['residual'])


def verdet(kind, basis, *, origin='mass', distance=None, frozen=0, gpu=False):
    """Unrelaxed columns of Tables I-II, Coriani et al. JCP 113 (2000)."""
    separation = {'h2': 1.4*lib.param.BOHR, 'hf': .916808}[kind] if distance is None else distance
    atom = 'H' if kind == 'h2' else 'F'
    mol = gto.M(atom=f'H 0 0 0; {atom} 0 0 {separation}', unit='Angstrom', basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    mc = model(mf, gpu=gpu, frozen=frozen, tight=not gpu)
    w = .11391
    point = [0., 0., 0.] if origin == 'H' else origin
    r = mcd(mc, w, origin=point, tol=5.e-9)
    t = r['dalpha_dB'].imag
    density = constants.atm/(constants.k*273.15)*constants.physical_constants['Bohr radius'][0]**3
    v = np.pi*constants.alpha/3*density*w*2*(t[0, 1, 2]+t[1, 2, 0]+t[2, 0, 1])
    return dict(mol=kind, basis=basis, distance=separation, origin=origin, frozen=frozen,
                backend=r['backend'], twice_xyz=2*t[0, 1, 2], twice_yzx=2*t[1, 2, 0],
                verdet_e7=1.e7*v, residual=r['residual'])


def compare(kind, fit, gpu=False, basis='sto-3g', fresh=False):
    mf = reference(kind, basis)
    base = None
    for device in ([False, True] if gpu else [False]):
        t = perf_counter()
        ref = mf
        restart = False
        if fresh and device:
            ref = type(mf)(mf.mol).to_gpu().run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
            if not ref.converged:
                # A tight open-shell SCF can stall with its initial DIIS history.
                # Restart on-device from the last density at the same tolerance.
                restart = True
                ref.max_cycle = 200
                ref.diis_space = 12
                ref.kernel(dm0=ref.make_rdm1())
            if not ref.converged:
                raise RuntimeError(f'independent device {kind} SCF failed')
        grad = ref.get_grad(ref.mo_coeff, ref.mo_occ, ref.get_fock())
        stationarity = float(abs(grad).max())
        mc = model(ref, fit=fit, gpu=device, frozen=1)
        setup = perf_counter()-t
        t = perf_counter()
        out = mcd(mc, [.06+.018j, .05], allow_unrestricted=True, derivatives=True)
        duration = perf_counter()-t
        if base is None:
            base = out
        errors = {k: abs(out[k]-base[k]).max()
                  for k in ('alpha', 'dalpha_dB', 'd2alpha_dB_dz', 'raw_mcd', 'dtheta_domega')}
        yield dict(kind=kind, fit=fit, gpu=device, fresh=fresh and device, setup=setup,
                   scf_restart=restart, scf_gradient=stationarity, scf_energy=float(ref.e_tot),
                   seconds=duration, energy=float(mc.e_tot),
                   maximum=abs(out['dalpha_dB']).max(), slope=abs(out['d2alpha_dB_dz']).max(),
                   errors=errors, residual=out['residual'], adjoint=out['lambda_error'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('finite', 'poles', 'verdet', 'compare', 'gpu', 'extended'):
        p.add_argument('--'+key, action='store_true')
    p.add_argument('--basis', default='sto-3g', help='basis for --compare')
    p.add_argument('--fresh', action='store_true', help='new device SCF for --compare')
    p.add_argument('--tight', action='store_true', help='tighten GPU CCSD convergence for --poles')
    opt = p.parse_args()

    def show(row):
        print(json.dumps(row), flush=True)

    if opt.finite:
        for spin in (0, 1):
            show(finite(spin))
    if opt.poles:
        for name in ('he', 'triangle', 'heh'):
            for row in poles(name, gpu=opt.gpu, tight=opt.tight):
                show(row)
    if opt.verdet:
        bases = ['cc-pvdz', 'cc-pvtz', 'aug-cc-pvdz']
        if opt.extended:
            bases.append('aug-cc-pvtz')
        for basis in bases:
            show(verdet('h2', basis, gpu=opt.gpu))
        for basis in ('cc-pvdz', 'aug-cc-pvdz'):
            for origin in ('mass', 'H'):
                show(verdet('hf', basis, origin=origin, gpu=opt.gpu))
        if not opt.gpu:
            show(verdet('h2', 'cc-pvdz', distance=.74144))
            show(verdet('hf', 'cc-pvdz', frozen=1))
    if opt.compare:
        for key in ('rhf', 'uhf', 'rohf'):
            for fit in ([False, True] if key == 'rhf' else [True]):
                for row in compare(key, fit, gpu=opt.gpu, basis=opt.basis, fresh=opt.fresh):
                    show(row)


if __name__ == '__main__':
    main()
