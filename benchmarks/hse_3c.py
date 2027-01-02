"""Molecular HSE-3c checks against PCCP 18, 15519 (2016), SI Tables S1/S2.

    python -m benchmarks.hse_3c --benzene 3 4 5
    python -m benchmarks.hse_3c --gpu --benzene 3 4 5 --gradient
    python -m benchmarks.hse_3c --gcp /path/to/gcp-2.3.2-binary

Each output record is JSON. Energies are in Eh, gradients in Eh/bohr.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pyscf import dft, gto
from scipy.special import xlogy

from electrolites import composite_3c as c


S2 = dict(scf=-231.7435401518, d3=-.0068628129, gcp=.0148400663,
          srb=0., total=-231.7355628984)
SMALL = {
    'water': ('O 0 0 0; H .3 .8 .4; H -.2 -.7 .6', 0),
    'amidogen': ('N 0 0 0; H .3 .8 .4; H -.2 -.7 .6', 1),
}


def benzene():
    """Gas phase asymmetric unit on SI p. S5, expanded with C6."""
    return [(symbol, [x*np.cos(t)-y*np.sin(t), x*np.sin(t)+y*np.cos(t), 0.])
            for symbol, x, y in [('C', 1.201622903718, .693757306926),
                                 ('H', 2.138625514345, 1.234736016402)]
            for t in np.arange(6)*(np.pi/3)]


def molecule(atom, spin=0):
    return gto.M(atom=atom, spin=spin, basis={'default': [[0, [1., 1.]]]}, verbose=0)


def solve(mol, level, gpu, dm=None, basis=None):
    mf = c.composite(mol, 'HSE-3c', gpu=gpu, basis=basis)
    # The GPU direct builder can fluctuate above 5e-12 Eh on benzene.
    # Keep the orbital convergence criterion identical on both backends.
    mf.conv_tol = 5e-10 if gpu else 5e-12
    mf.conv_tol_grad, mf.max_cycle = 1e-7, 120
    mf.grids.level = level
    mf.kernel(dm0=dm)
    if not mf.converged:
        raise RuntimeError('HSE-3c did not converge')
    return mf


def _orca_basis(path):
    """Read the C and H PrintBasis blocks of a def2-mSVP control."""
    text = path.read_text()
    result = {}
    for symbol in ('H', 'C'):
        section = text.split('NewGTO '+symbol)[1].split('end;')[0]
        lines, blocks = iter(section.strip().splitlines()), []
        for row in lines:
            angular, n = row.split()
            prim = [list(map(float, next(lines).split()[1:])) for _ in range(int(n))]
            blocks.append(['SPD'.index(angular), *prim])
        result[symbol] = blocks
    return result


def example(levels, gpu, printed_basis=None):
    mol = molecule(benzene())
    basis = _orca_basis(printed_basis) if printed_basis else None
    dm = None
    for level in levels:
        mf = solve(mol, level, gpu, dm, basis)
        dm = mf.make_rdm1()
        residual = mf.get_grad(mf.mo_coeff, mf.mo_occ, mf.get_fock(dm=dm))
        parts = mf.components_3c()
        yield dict(case='benzene', level=level, gpu=gpu, nao=mf.mol.nao,
                   basis='PrintBasis' if basis else 'stored',
                   orbital_residual=float(abs(residual).max()),
                   ngrid=mf.grids.weights.size, parts=parts,
                   minus_S2={key: parts[key]-S2[key] for key in S2},
                   library_hse3c_gcp=float(c._gcp(mol, 'hse3c', None, False)['energy']),
                   d3_without_atm=float(c._d3(mol, (1., 0., 0., .44110, 4.51820),
                                             False)['energy']))


def _host(x):
    return x.get() if hasattr(x, 'get') else x


HJS_LDA = (.757211, -.106364, -.118649, .609650)


def _zeta(s, coeffs, denominator=1.):
    """s² H(s) from Table S1, prior to a numerical lower bound."""
    num = np.polynomial.polynomial.polyval(s, coeffs[:6])
    den = np.polynomial.polynomial.polyval(s, [denominator, *coeffs[6:]])
    # In the no-unit-term probe the limit at zero is also zero.
    return np.divide(s**4*num, den, out=np.zeros_like(s, dtype=np.result_type(s, float)),
                     where=den != 0.)


def _enhancement(s, nu, coeffs, floor, *, lda=HJS_LDA, denominator=1.):
    """HJS Eqs. 36–44. No Libxc exchange code is evaluated here."""
    a, b, c0, d = lda
    z = np.maximum(_zeta(s, coeffs, denominator), floor)
    lmb, eta = d+z, a+z
    cf = c0 - s*s/(27*(1+s*s/4)) - z/2
    eg = (-2/5*cf*lmb - 4/15*b*lmb**2 - 6/5*a*lmb**3
          - 4/5*lmb**3.5*(np.sqrt(np.pi)+3*(np.sqrt(z)-np.sqrt(eta))))
    rz, re, rl = np.sqrt(z+nu**2), np.sqrt(eta+nu**2), np.sqrt(lmb+nu**2)
    u = nu/rl
    return (a - 4/9*b/lmb*(1-u) - 4/9*cf/lmb**2*(1-1.5*u+.5*u**3)
            - 8/9*eg/lmb**3*(1-15/8*u+5/4*u**3-3/8*u**5)
            + 2*nu*(rz-re) + 2*xlogy(z, (nu+rz)/(nu+rl))
            - 2*xlogy(eta, (nu+re)/(nu+rl)))


def _pbe(n, k, s, reference):
    gamma = (1-np.log(2))/np.pi**2
    t2 = (s*k)**2*np.pi/(4*k)
    u = dft.libxc.eval_xc(','+reference, n, deriv=0)[0]
    q = .03/gamma*t2/np.expm1(-u/gamma)
    return u + gamma*np.log1p(.03/gamma*t2*(1+q)/(1+q+q*q))


def exchange(level):
    """Changes of the semilocal energy at the same gas benzene RKS density."""
    mf = solve(molecule(benzene()), level, False)
    dm = mf.make_rdm1()
    ni, grids, mol = mf._numint, mf.grids, mf.mol
    densities = []
    for ao, mask, weight, coords in ni.block_loop(mol, grids, mol.nao, deriv=1):
        densities.append(ni.eval_rho(mol, ao, dm, xctype='GGA', hermi=1))
    rho = np.hstack(densities)
    keep = rho[0] > 5e-12
    rho = rho[:, keep]
    n = rho[0]
    k = (3*np.pi**2*n)**(1/3)
    s = np.linalg.norm(rho[1:], axis=0)/(2*n*k)
    w = grids.weights[keep]*n
    we = w*(-3*k/(4*np.pi))
    coeffs = np.array(c._HJS)
    full = _enhancement(s, 0., coeffs, 1e-10)
    sr = _enhancement(s, .11/k, coeffs, 1e-10)
    base = full-.42*sr

    def delta(params=coeffs, floor=1e-10):
        value = _enhancement(s, 0., params, floor) - .42*_enhancement(s, .11/k, params, floor)
        return np.sum(we*(value-base))

    # A sensitivity estimate for the last decimal of the fitted coefficients.
    response = sum(abs(delta(coeffs+p)-delta(coeffs-p))/2 for p in 5e-11*np.eye(15))
    px = 1 + 1.0245 - 1.0245/(1 + 10/81*s*s/1.0245)

    ec = _pbe(n, k, s, 'PW_MOD')
    libxc = dft.libxc.eval_xc(mf.xc, rho, deriv=0)[0]
    return dict(case='frozen_density', level=level,
                analytic_minus_libxc=np.sum(we*base+w*(ec-libxc)),
                no_zeta_floor=delta(floor=0.), hjs_half_last_digit=response,
                full_modified_pbe=np.sum(we*(px-full)),
                pw_instead_of_pwmod=np.sum(w*(_pbe(n, k, s, 'PW')-ec)))


def gradient(name, level, gpu):
    """Rebuild *and* independently converge every displaced SCF."""
    mol = molecule(*SMALL[name])
    mf = solve(mol, level, gpu)
    x = mol.atom_coords()
    v = np.random.default_rng(3).normal(size=x.shape)
    v /= np.linalg.norm(v)
    g = _host(mf.nuc_grad_method().kernel())
    grad = {key: val[1] for key, val in c.corrections(mol, 'HSE-3c', grad=True).items()}
    grad['scf'] = g - sum(grad.values())
    grad['total'] = g
    errors = {}
    for h in (2e-3, 1e-3, 5e-4):
        rows = []
        for t in (1, -1):
            other = mol.set_geom_(x+t*h*v, unit='Bohr', inplace=False)
            rows.append(solve(other, level, gpu).components_3c())
        errors[h] = {k: (rows[0][k]-rows[1][k])/(2*h) - np.sum(val*v)
                     for k, val in grad.items()}
    return dict(case=name, gpu=gpu, level=level, parts=mf.components_3c(),
                gradient=g.tolist(), translation=max(abs(g.sum(axis=0))), fd_minus_gradient=errors)


def _standalone(binary, mol):
    """Use the standalone program's own atomic table, changing only the SI parameters."""
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        x = mol.atom_coords(unit='Angstrom')
        geom = [f'{mol.atom_pure_symbol(i)} {a:.13f} {b:.13f} {d:.13f}'
                for i, (a, b, d) in enumerate(x)]
        (folder/'m.xyz').write_text(f'{len(x)}\n\n' + '\n'.join(geom)+'\n')

        def run(level, *args):
            job = subprocess.run([binary, 'm.xyz', '-l', level, '-grad', '-v', *args],
                                 text=True, capture_output=True, cwd=folder,
                                 env=dict(os.environ, HOME='.', HOSTNAME='reference'))
            # The old/main.f90 driver of v2.3.2 can return 1 on a successful run.
            text = job.stdout
            if ('normal termination of gCP' not in text or
                    (level == 'file' and 'found extended param file v2!' not in text)):
                raise RuntimeError(f'gCP failed\n{text}\n{job.stderr}')
            energy = float(re.search(r'\bEgcp:\s+(\S+)', text).group(1))
            rows = text.split('gradient: Ggcp')[1].strip().splitlines()[:len(x)]
            return energy, np.array([line.split() for line in rows], dtype=float)

        raw, _ = run('hse3c', '-parfile')
        # The command above emits 5 header records then 36 atomic records.
        rows = (folder/'gcp.param').read_text().splitlines()
        if len(rows) != 41:
            raise RuntimeError('unexpected gCP parameter layout')
        header = '## 1.00000 1.40858 0.29083 1.95260 4.00000 6.00000'
        (folder/'.gcppar.reference').write_text('\n'.join([header]+rows[5:])+'\n')
        target, gradient = run('file')
        return raw, target, gradient


def standalone(binary):
    cases = {
        'benzene': (benzene(), 0), **SMALL,
        'Si-C': ('Si 0 0 0; C 0 0 1.85', 0),
        'K-F': ('K 0 0 0; F 0 0 2.17', 0),
        'TiF4': ('Ti 0 0 0; F 1.01 1.01 1.01; F -1.01 -1.01 1.01; '
                 'F 1.01 -1.01 -1.01; F -1.01 1.01 -1.01', 0),
        'CH3Br': ('C 0 0 0; Br 0 0 1.94; H 1.03 0 -.33; H -.515 .892 -.33; '
                  'H -.515 -.892 -.33', 0),
    }
    for name, (geom, spin) in cases.items():
        mol = molecule(geom, spin)
        raw, target, grad = _standalone(binary.resolve(), mol)
        value, g = c.corrections(mol, 'HSE-3c', grad=True)['gcp']
        row = dict(case=name, standalone_preset=raw, standalone_S1=target,
                   gcp=value, delta=value-target, max_gradient_delta=abs(g-grad).max())
        if name == 'Si-C':
            x = mol.atom_coords()
            row.update(standalone_dz=grad[1, 2], dz=g[1, 2])
            for h in (2e-2, 1e-2):
                eg = []
                for k in (1, -1, 2, -2):
                    moved = x.copy()
                    moved[1, 2] += k*h
                    tmp = mol.set_geom_(moved, unit='Bohr', inplace=False)
                    eg.append([_standalone(binary.resolve(), tmp)[1],
                               c.corrections(tmp, 'HSE-3c')['gcp']])
                fd = np.dot([8., -8., -1., 1.], eg)/(12*h)
                row[f'fd_{h}'] = dict(standalone=fd[0], here=fd[1])
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benzene', nargs='+', type=int, metavar='LEVEL')
    parser.add_argument('--printed-basis', type=Path, metavar='ORCA_PRINTBASIS_OUTPUT')
    parser.add_argument('--exchange', type=int, metavar='CPU_LEVEL')
    parser.add_argument('--gradient', action='store_true')
    parser.add_argument('--gradient-level', type=int, default=3)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--gcp', type=Path, metavar='BINARY')
    args = parser.parse_args()

    def show(row):
        print(json.dumps(row, allow_nan=False), flush=True)

    if args.gcp is not None:
        for row in standalone(args.gcp):
            show(row)
    if args.exchange is not None:
        show(exchange(args.exchange))
    if args.gradient:
        for name in SMALL:
            show(gradient(name, args.gradient_level, args.gpu))
    if args.benzene or not (args.gradient or args.gcp or args.exchange is not None):
        for row in example(args.benzene or [3], args.gpu, args.printed_basis):
            show(row)


if __name__ == '__main__':
    main()
