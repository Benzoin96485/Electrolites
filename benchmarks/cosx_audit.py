"""Independent molecular COSX checks, documented in docs/M6_COSX_AUDIT.md.

    python -m benchmarks.cosx_audit placements --gpu
    python -m benchmarks.cosx_audit increments --gpu
    python -m benchmarks.cosx_audit replay --orca /path/to/orca
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from pyscf import gto
from pyscf.sgx import sgx, sgx_jk

from electrolites.cosx import Exchange, HostExchange, cosx


def water():
    return gto.M(atom='O .01 .02 .03; H .8 0 .6; H -.7 .01 .6',
                 basis='def2-svp', verbose=0)


def placements(gpu):
    """Compare the published one-sided K, PySCF's adjoint and their mean."""
    mol = water()
    mf = mol.RHF().run()
    d = mf.make_rdm1()
    kref = mf.get_k()
    for level in range(4):
        sg = sgx.SGX(mol)
        sg.sgx_tol_energy = sg.sgx_tol_potential = None
        sg._symm_ovlp_fit = False
        sg.build(level=level)
        ki = sgx_jk.get_k_only(sg, d, 1, 1e-15)
        outer = HostExchange(mol, level, 'one-sided')
        ko = outer.get_k(d)
        ks = HostExchange(mol, level, 'symmetric').get_k(d)
        kv = HostExchange(mol, level, 'variational').get_k(d)
        print(json.dumps(dict(
            level=level, ngrid=outer.npts, overlap=outer.fit_error(),
            inner_outer_k=abs(ko - ki).max(),
            inner_outer_trace=np.sum(d * (ko - ki)),
            mean_residual=abs(kv - .5 * (ki + ko)).max(),
            dE_symmetric_variational=-.25 * np.sum(d * (ks - kv)),
            dE_variational_exact=-.25 * np.sum(d * (kv - kref)))))
    x = mol.atom_coords()
    direction = np.random.default_rng(501).normal(size=x.shape)
    direction /= np.linalg.norm(direction)
    for mode in ('variational', 'one-sided', 'symmetric', 'none'):
        ref = HostExchange(mol, 0, mode)
        g = ref.grad(d)
        row = dict(mode=mode, trace=np.sum(d * ref.get_k(d)), fd={})
        for h in (1e-3, 5e-4, 2.5e-4):
            slope = 0.
            for sign in (1, -1):
                m = mol.set_geom_(x + sign * h * direction, 'Bohr', inplace=False)
                slope += sign * np.sum(d * HostExchange(m, 0, mode).get_k(d)) / (2 * h)
            row['fd'][h] = slope - np.sum(g * direction)
        if gpu:
            dev = Exchange(mol, 0, tol=1e-15, fit_ovlp=mode)
            for omega in (0., .3, -.3):
                k = dev.get_k(d, omega=omega).get()
                gd = dev.grad(d, omega)
                row[f'gpu {omega}'] = dict(
                    k=abs(k - ref.get_k(d, omega=omega)).max(),
                    grad=abs(gd - ref.grad(d, omega)).max())
        print(json.dumps(row))


def increments(gpu):
    """Compare errors after dividing out the norm of the density update."""
    mol = water()
    d = mol.RHF().run().make_rdm1()
    d /= np.max(abs(d))
    for mode in ('variational', 'symmetric'):
        ref = HostExchange(mol, 0, mode).get_k(d)
        for relative in (True, False):
            mf = cosx(mol.RHF(), level=0, final_level=0, fit_ovlp=mode,
                      relative_tol=relative)
            mf.direct_scf_tol = 1e-10
            mf.build()
            if gpu:
                dev = Exchange(mol, 0, tol=1e-10, fit_ovlp=mode, relative_tol=relative)
            for scale in (1., 1e-6, 1e-10, 1e-14):
                kh = mf.get_k(dm=d * scale) / scale
                row = dict(mode=mode, relative=relative, scale=scale,
                           cpu=abs(kh - ref).max())
                if gpu:
                    row['gpu'] = abs(dev.get_k(d * scale).get() / scale - ref).max()
                print(json.dumps(row))


def replay(exe):
    """Repeat seven water controls with a user-provided ORCA executable."""
    path = Path(__file__).with_name('data') / 'cosx_orca7.json'
    data = json.loads(path.read_text())
    exe = Path(exe).resolve(strict=True)
    charge, mult, atom = data['geometry']['h2o']
    for job in data['runs']:
        if (job['mol'] != 'h2o' or job['basis'].lower() != 'def2-svp'
                or job['method'] not in ('HF', 'RI-MP2')):
            continue
        with tempfile.TemporaryDirectory(prefix='cosx-') as root:
            root = Path(root)
            text = (job['input'] + f'\n* xyz {charge} {mult}\n'
                    + atom.replace(';', '\n') + '\n*\n')
            (root / 'job.inp').write_text(text)
            with (root / 'job.out').open('w') as f:
                subprocess.run([str(exe), 'job.inp'], cwd=root, stdout=f,
                               stderr=subprocess.STDOUT, check=True)
            out = (root / 'job.out').read_text()
            if 'ORCA TERMINATED NORMALLY' not in out:
                raise RuntimeError(out[-2000:])
            lines = (root / 'job.engrad').read_text().splitlines()
            vals = [float(line) for line in lines
                    if '#' not in line and len(line.split()) == 1]
            if int(vals[0]) != 3 or len(vals) != 11:
                raise ValueError('unexpected .engrad format')
            print(json.dumps(dict(method=job['method'], ri=job['ri'],
                                  legacy='legacy implementation' in out,
                                  energy=vals[1], dE=vals[1] - job['e'],
                                  dG=max(abs(np.array(vals[2:]) - job['grad'])))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('mode', choices=('placements', 'increments', 'replay'))
    ap.add_argument('--gpu', action='store_true')
    ap.add_argument('--orca')
    args = ap.parse_args()
    if args.mode == 'replay':
        if not args.orca:
            ap.error('replay needs --orca /path/to/orca')
        replay(args.orca)
    elif args.mode == 'placements':
        placements(args.gpu)
    else:
        increments(args.gpu)
