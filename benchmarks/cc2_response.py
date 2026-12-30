"""Fixed-orbital linear response controls for CC2.

python -m benchmarks.cc2_response --dense --finite --poles
python -m benchmarks.cc2_response --compare --gpu --basis def2-svp
"""
import argparse
from time import perf_counter

import numpy as np
from pyscf import gto, scf

from benchmarks.ccsdtq_orca import CASES, reference
from electrolites.cc2_response import CC2
from electrolites.cc_triples import IterativeCC

FREQ = [0., .05, .10j, .12+.024j]


def defect(mf):
    c = mf.mo_coeff
    f = c.swapaxes(-1, -2) @ mf.get_fock() @ c
    return float(abs(f-np.eye(f.shape[-1])*mf.mo_energy[..., None]).max())


def radical(*, refine=True):
    """Use the same UHF solution and rediagonalize to remove a small SCF defect."""
    mf = reference('h6_plus')
    if refine:
        for _ in range(65):
            if defect(mf) < 1.e-13:
                break
            mf.mo_energy, mf.mo_coeff = mf.eig(mf.get_fock(), mf.get_ovlp())
        if defect(mf) > 1.e-12:
            raise RuntimeError('H6+ did not reconverge')
        mf.e_tot = mf.energy_tot()
    return mf


def finite(calc, dense, step=1.e-3):
    """Fixed-MO dipole and polarizability from a signed static field."""
    u = np.array([.6, -.48, .64])
    a, b, c, d = [dense.energy(t*step*u) for t in (-2, -1, 1, 2)]
    mu = -(a-8*b+8*c-d)/(12*step)
    alpha = (a-16*b+30*dense.e_tot-16*c+d)/(12*step**2)
    return np.array([mu-calc.dipole @ u, alpha-u @ calc.polarizability()['alpha'] @ u])


def controls(device='cpu', field=False):
    from benchmarks.cc2_response_dense import Dense

    for name in ('h4', 'h6_plus', 'water', 'nh2', 'ch2'):
        nf = CASES[name][3]
        if name == 'h6_plus':
            mf = radical(refine=False)
            q = CC2(mf, frozen=nf, device=device, tol=1.e-10)
            p = q.polarizability(.05)['alpha']
            print(name, 'before refinement', defect(mf),
                  abs(p-Dense(mf, nf).response(.05)).max())
            mf = radical()
        else:
            mf = reference(name)
        for fit in (None, 'def2-svp-ri'):
            q = CC2(mf, frozen=nf, device=device, auxbasis=fit, tol=1.e-10)
            d = Dense(mf, nf, auxbasis=fit)
            p = q.polarizability(FREQ)['alpha']
            error = abs(p-np.array([d.response(w) for w in FREQ])).max()
            dm = abs(q.dipole-d.dipole).max()
            print(name, fit, 'SCF', defect(mf), 'E', abs(q.e_tot-d.e_tot),
                  'mu', dm, 'alpha', error, flush=True)
            if not (abs(q.e_tot-d.e_tot) < 1.e-9 and dm < 1.e-8 and error < 2.e-8):
                raise AssertionError(name)
            if field and name != 'h6_plus':
                print(' field', finite(q, d), flush=True)


def pole(device='cpu'):
    """Extrapolate the lowest dipole-allowed singlet pole on a distorted H4."""
    mf = reference('h4')
    root = IterativeCC(mf, 'cc2').run().excitation_energies(1, conv_tol=1.e-11)[0][0]
    calc = CC2(mf, device=device, tol=1.e-9)
    print('singlet Jacobian root', root)
    for h in (1.e-3, 1.e-4, 1.e-5):
        left, right = calc.polarizability([root-h, root+h])['isotropic']
        w = root + h*(left+right)/(left-right)
        print(' step', h, 'inverse-alpha root', w, 'error', w-root,
              'residue', h*(left-right)/2)


def molecule(name, basis, gpu=False):
    atom, spin = {
        'water': ('O 0 0 0; H 0 .76 .56; H 0 -.71 .6', 0),
        'nh2': ('N 0 0 0; H 0 .82 .6; H .14 -.8 .6', 1),
    }[name]
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol)
    if gpu:
        mf = mf.to_gpu()
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
    if not mf.converged:
        raise RuntimeError('SCF failed')
    return mf


def compare(basis, gpu, fit):
    for name in ('water', 'nh2'):
        mf = molecule(name, basis)
        ref = None
        for dev, solver, fresh in [
                ('cpu', 'direct', False), ('cpu', 'krylov', False),
                ('gpu', 'direct', False), ('gpu', 'krylov', False), ('gpu', 'direct', True)]:
            if not gpu and dev == 'gpu':
                continue
            start = molecule(name, basis, gpu=True) if fresh else mf
            t = perf_counter()
            calc = CC2(start, frozen=1, auxbasis=fit, device=dev, solver=solver)
            build = perf_counter()-t
            p = calc.polarizability(FREQ)
            if ref is None:
                ref = p['alpha']
            err = abs(p['alpha']-ref).max()
            print(name, basis, fit, dev, solver, 'fresh', fresh, 'setup', round(build, 3),
                  'total', round(perf_counter()-t, 3), 'error', err,
                  'residual', p['residual'], 'iso', p['isotropic'], flush=True)
            if not err < (2.e-5 if fresh else 1.e-6):
                raise AssertionError(name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('gpu', 'compare', 'dense', 'finite', 'poles'):
        parser.add_argument('--'+arg, action='store_true')
    parser.add_argument('--basis', default='def2-svp')
    parser.add_argument('--auxbasis')
    args = parser.parse_args()
    dev = 'gpu' if args.gpu else 'cpu'
    if args.poles:
        pole(dev)
    if args.compare:
        compare(args.basis, args.gpu, args.auxbasis)
    if args.dense or args.finite or not (args.compare or args.poles):
        controls(dev, args.finite)
