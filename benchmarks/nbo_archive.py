"""Independent FILE47 emitters and matrix, population and bond checks.

See docs/M3_NBO_ARCHIVE.md for versions and how to obtain the Molden files.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from benchmarks.frontier_orca import cases, metal_cases, orbitals
from electrolites import nbo


PSI = dict(wat='def2-svp', oh='cc-pvdz', watc='6-31g*', wmin='3-21g',
           wq='cc-pvqz', wtz='def2-tzvp', wtc='cc-pvtz')
M2A = """molden=-1
wfn=-1
wfx=-1
wfncheck=-1
wfxcheck=-1
nbo=1
nbocheck=1
wbo=-1
program=1
allmo=1
carsph=1
nbopro=1
nosupp=1
title=0
ansi=0
clear=1

"""


def _max(a, b):
    if a.shape != b.shape:
        raise ValueError(f'inconsistent shapes {a.shape} and {b.shape}')
    return float(abs(a-b).max())


def convert(exe, source, work):
    """Use a fresh directory and fixed inputs, independently of any archive contents."""
    work.mkdir(parents=True)
    (work/'m2a.ini').write_text(M2A)
    shutil.copyfile(source/'calc.molden.input', work/'in.molden')
    with (work/'m2a.log').open('w') as log:
        subprocess.run([exe], cwd=work, stdout=log, stderr=subprocess.STDOUT,
                       input='in.molden\n2\n\n\n\n\n\n', text=True, timeout=120, check=True)


def molden(root, folder, exe=None):
    for group, controls in [('native', cases), ('metal', metal_cases)]:
        for tag, name, *_ in controls():
            source = root/group/tag
            work = folder/tag
            if exe:
                convert(exe, source, work)
            m, c, occ, e, _ = orbitals(source, name)
            a = nbo.read_47(work/'in.47', m)
            d = (c*occ[..., None, :]) @ c.swapaxes(-1, -2)
            if m.spin and d.ndim == 2:
                # ROHF is exported with only the total density. Split
                # occupations only on the independent Molden side.
                split = np.stack([np.minimum(occ, 1.), np.maximum(occ-1., 0.)])
                ref = nbo.npa(m, (c*split[:, None, :]) @ c.T)
            else:
                ref = nbo.npa(m, d)
            p = a.npa()
            diff = dict(density=_max(a.density, d), coeff=_max(a.mo_coeff, c),
                        charge=_max(p.charges, ref.charges))
            if not (m.spin and d.ndim == 2):
                diff.update(wiberg=_max(p.wiberg, ref.wiberg), spin=_max(p.spin, ref.spin))
            if a.fock is not None:
                # The converter reconstructs an effective Fock operator
                # from the exported spectrum. It is not an ORCA AO dump.
                sc = m.intor_symmetric('int1e_ovlp') @ c
                fock = (sc*e[..., None, :]) @ sc.swapaxes(-1, -2)
                if c.ndim == 2:
                    diff['fock'] = _max(a.fock, fock)
                else:
                    diff['fock_alpha'] = _max(a.fock[0], fock[0])
                    diff['fock_beta'] = _max(a.fock[1], fock[1])
                    # Control for the energy index in DrvFck, upstream
                    # revision 8696b84. Never overwrite an imported block.
                    reused = (sc[1]*e[0]) @ sc[1].T
                    diff['beta_with_alpha_eps'] = _max(a.fock[1], reused)
            yield dict(name=tag, source='Molden2AIM', **diff, **a.errors)


def psi_geometry(tag):
    if tag == 'oh':
        return 'O 0 0 0; H 0 0 .97', 1
    return 'O 0 0 .1173; H 0 .7572 -.4692; H 0 -.7572 -.4692', 0


def generate_psi(folder, tag):
    """Generate one archive per process to avoid sharing Psi4 state."""
    work = folder/tag
    work.mkdir(parents=True)
    geom, spin = psi_geometry(tag)
    previous = Path.cwd()
    try:
        os.chdir(work)
        os.environ['PSI_SCRATCH'] = str(work)
        import psi4
        psi4.set_num_threads(1)
        psi4.set_memory('1300 MB')
        psi4.core.set_output_file(str(work/'psi4.out'), False)
        m = psi4.geometry(f'0 {spin+1}\n'+geom.replace('; ', '\n')
                          +'\nsymmetry c1\nno_com\nno_reorient\nunits angstrom')
        psi4.set_options(dict(reference='UHF' if spin else 'RHF', scf_type='PK',
                              puream=not tag.endswith('c'), e_convergence=1.e-11,
                              d_convergence=1.e-10, maxiter=120))
        _, w = psi4.energy('scf/'+PSI[tag], molecule=m, return_wfn=True)
        w.write_nbo('w.47')
    finally:
        os.chdir(previous)


def align_pi(mol, a, d, f):
    """Rotate around the OH axis from the transverse spin density alone."""
    from pyscf import gto
    start = next(i for i in range(mol.nbas) if mol.bas_angular(i) == 1)
    i = mol.ao_loc_nr()[start]

    def axis(dm):
        x, y = (dm[0]-dm[1])[i:i+2, i:i+2]
        return .5*np.arctan2(2*x[1], x[0]-y[1])

    angle = axis(d)-axis(a.density)
    c, s = np.cos(angle), np.sin(angle)
    u = gto.mole.ao_rotation_matrix(mol, np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]))
    return dict(aligned_density=_max(u @ d @ u.T, a.density),
                aligned_fock=_max(u @ f @ u.T, a.fock))


def psi(folder, gpu=False):
    from pyscf import gto, scf
    from scipy.linalg import eigvalsh
    from electrolites._population import host
    for tag, basis in PSI.items():
        geom, spin = psi_geometry(tag)
        m = gto.M(atom=geom, spin=spin, basis=basis, cart=tag.endswith('c'), verbose=0,
                  parse_arg=False)
        path = folder/tag/'w.47'
        a = nbo.read_47(path, m)
        b = nbo.read_47(path)
        mf = (scf.UHF if spin else scf.RHF)(m)
        if gpu:
            mf = mf.to_gpu()
        mf.direct_scf_tol = 1.e-15
        mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-9
        mf.kernel()
        if not mf.converged:
            raise RuntimeError('independent SCF failed')
        p, q = a.npa(), nbo.npa(mf)
        bonds, ref = a.nbo(), nbo.nbo(mf)
        bd = max(_max(np.sort(x.occupancy[:x.nlewis]), np.sort(y.occupancy[:y.nlewis]))
                 for x, y in zip(bonds.orbitals, ref.orbitals, strict=True))
        s = m.intor_symmetric('int1e_ovlp')

        def spectra(f):
            return np.stack([eigvalsh(y, s) for y in f.reshape(-1, m.nao, m.nao)])

        d, f = host(mf.make_rdm1()), host(mf.get_fock())
        aligned = align_pi(m, a, d, f) if tag == 'oh' else {}
        yield dict(name=tag, source='Psi4', **aligned,
                   spectrum=_max(spectra(a.fock), spectra(f)),
                   density=_max(a.density, d), fock=_max(a.fock, f),
                   charge=_max(p.charges, q.charges), spin=_max(p.spin, q.spin),
                   wiberg=_max(p.wiberg, q.wiberg), lewis=bd,
                   reconstructed=_max(b.npa().charges, q.charges), **a.errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, help='directory with one subdirectory per case')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--generate-psi', choices=list(PSI))
    mode.add_argument('--molden', type=Path, help='directory containing native and metal exports')
    p.add_argument('--exe', type=Path, help='generate new archives with the given Molden2AIM binary')
    p.add_argument('--gpu', action='store_true', help='run independent PySCF references on CUDA')
    args = p.parse_args()
    folder = args.folder.resolve()
    if args.exe and not args.molden:
        p.error('--exe requires --molden')
    if args.gpu and (args.molden or args.generate_psi):
        p.error('--gpu applies to independent SCF references only')
    if args.generate_psi:
        return generate_psi(folder, args.generate_psi)
    if args.molden:
        rows = molden(args.molden, folder, args.exe.resolve() if args.exe else None)
    else:
        rows = psi(folder, args.gpu)
    for row in rows:
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
