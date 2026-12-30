"""Point-group CAS / C-PCM checks. See docs/M3_CAS_CPCM_SYMMETRY.md."""
import argparse
import json
from pathlib import Path
import re
import subprocess
from time import perf_counter

import numpy as np
from pyscf import gto, mcscf, scf, symm
from pyscf.solvent.pcm import PCM
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from electrolites import cas_pcm, symmetry
from electrolites._petite import _operations

XYZ = 'C 0 0 0; O 0 0 1.205; H 0 .943 -.587; H 0 -.943 -.587'


def molecule(rotated, basis='6-31g', cart=False):
    mol = gto.M(atom=XYZ, basis=basis, cart=cart, verbose=0)
    if rotated:
        rot = Rotation.from_rotvec([.34, -.66, .89]).as_matrix()
        mol.set_geom_(mol.atom_coords() @ rot.T+[3., 4., -5.], unit='Bohr', symmetry=False)
    return symmetry.symmetrize(mol, orient=False).mol


def cavity(m, scheme='ISWIG', order=17):
    return PCM(m).set(method='C-PCM', eps=78.3553, surface_discretization_method=scheme,
                      lebedev_order=order)


def mesh_check(mf, scheme):
    """Compare two cavity orientations with the exact same RHF density."""
    m = mf.mol
    dm = mf.make_rdm1()
    sol = cavity(m, scheme)
    lab = cas_pcm.ReactionField(m, sol)
    aligned = cas_pcm.SolvatedCAS(mcscf.CASCI(mf, 3, 4), sol).field
    r = _operations(m)[1]
    result = {}
    for name, field in [('lab', lab), ('aligned', aligned)]:
        phi = field.potential(dm)
        v = field.operator(field.charges(phi))
        pts = field.static.surface['grid_coords']
        if field is lab:
            pts = (pts-m._symm_orig) @ m._symm_axes.T
        tree = cKDTree(pts)
        distance = max(tree.query(pts @ symmetry._OPS[k])[0].max()
                       for k in symm.param.OPERATOR_TABLE[m.groupname])
        result[name] = dict(points=len(phi), closure=distance, g=field.energy(phi),
                            operator=np.max(abs(r.transpose(0, 2, 1) @ v @ r-v)))
    return result


def orbitals(mf, mc):
    return mc.sort_mo_by_irrep({'B1': 2, 'B2': 1}, {'A1': 5, 'B2': 1}, mf.mo_coeff)


def pair(mf, scheme, order, gpu=False):
    """A1+A2 against the first two singlets of the unrestricted spatial problem."""
    m = mf.mol
    # With ndarray coordinates PySCF 2.13 retains the original C2v flag.
    unconstrained = m.set_geom_(m._atom, unit='Bohr', symmetry=False, inplace=False)
    if unconstrained.symmetry:
        raise RuntimeError('point-group constraint still active in reference')
    other = scf.RHF(unconstrained).run(conv_tol=1.e-12)
    ref = mcscf.CASSCF(other, 3, 4).fix_spin_(ss=0.).state_average_([.5, .5])
    if gpu:
        from electrolites import casscf_gpu
        mc = casscf_gpu.CASSCF(mf, 3, 4, density_fit=False)
    else:
        mc = mcscf.CASSCF(mf, 3, 4)
    start = orbitals(mf, mc)
    mc = symmetry.set_roots(mc, [(1, 'A1', 1), (1, 'A2', 1)], mo_coeff=start)
    mc.conv_tol, mc.conv_tol_grad = 1.e-11, 1.e-6
    mc.kernel(start)
    if not mc.converged:
        raise RuntimeError('vacuum SA did not converge')
    vacuum = np.array(mc.e_states)
    values, times = [], []
    for driver in (mc, ref):
        begin = perf_counter()
        s = cas_pcm.SolvatedCAS(driver, cavity(driver.mol, scheme, order))
        s.conv_tol, s.conv_tol_grad, s.conv_tol_charge = 1.e-11, 1.e-6, 1.e-7
        s.run(np.array(mc.mo_coeff))
        if not s.converged:
            raise RuntimeError('solvated SA did not converge')
        values.append(s)
        times.append(perf_counter()-begin)
    a, b = values
    return dict(scheme=scheme, order=order, points=len(a.charges), vacuum=vacuum.tolist(),
                roots=a.e_states.tolist(), shift_mEh=(1.e3*(a.e_states-vacuum)).tolist(),
                energy=a.e_tot, polarization=a.e_pol, seconds=times,
                symmetry_errors=a.field.errors, delta_density=np.max(abs(a.dm-b.dm)),
                delta_energy=a.e_tot-b.e_tot, delta_roots=(a.e_states-b.e_states).tolist())


def davidson_check():
    """An exact initial eigenvector leaves no second energy for a change test."""
    import cupy as cp
    from pyscf import lib
    from electrolites import fci_gpu
    diagonal = cp.array([-1., 2.])
    initial = [np.array([1., 0.])]
    conv, e, v = fci_gpu._davidson(lambda x: diagonal*x, initial, diagonal,
                                   1.e-3, 1, 1.e-12, 1.e-8, 1.e-20, 30, 12,
                                   lib.logger.new_logger(None, 0))
    res = np.linalg.norm((diagonal.get()-e[0])*v[0])
    print(json.dumps(dict(davidson_flag=bool(conv[0]), eigenvalue=e[0], residual=res)), flush=True)


def orca_input(use_sym, wet):
    keywords = (' UseSym' if use_sym else '')+(' CPCM' if wet else '')
    deck = '! def2-SVP VeryTightSCF NoRI NoCOSX NoFrozenCore NoAutoStart'+keywords
    deck += '\n%scf\n TolE 1e-11\n TolG 1e-7\n Thresh 1e-13\n TCut 1e-14\nend\n'
    if wet:
        deck += '%cpcm\n epsilon 78.3553\n refrac 1.33416641\nend\n'
    deck += '%casscf\n NEl 4\n NOrb 3\n'
    deck += ' Mult 1,1\n Irrep 0,1\n NRoots 1,1\n' if use_sym else ' Mult 1\n NRoots 2\n'
    deck += ' ETol 1e-11\n GTol 1e-7\n MaxIter 150\nend\n* xyz 0 1\n'
    return deck+XYZ.replace('; ', '\n')+'\n*\n'


def orca_runs(root, exe):
    for use_sym, wet in [(1, 1), (1, 0), (0, 1)]:
        d = root/f'orca-{use_sym}-{wet}'
        if exe:
            d.mkdir(parents=True, exist_ok=False)
            (d/'run.inp').write_text(orca_input(use_sym, wet))
            with (d/'run.out').open('w') as log:
                subprocess.run([str(exe.resolve()), 'run.inp'], cwd=d, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
        text = (d/'run.out').read_text()
        if 'ORCA TERMINATED NORMALLY' not in text or (use_sym and not re.search(
                r'Used point group\s+\.+ C2v', text)):
            raise RuntimeError(d)
        states = re.findall(r'^STATE\s+\d+ MULT\s+1: E=\s+(\S+)', text, re.M)[-2:]
        print(json.dumps(dict(orca=d.name, states=[float(v) for v in states],
                              points=int(re.search(r'Cavity surface points\s+\.+\s+(\d+)',
                                                   text)[1]) if wet else 0,
                              energy=float(re.findall(r'FINAL SINGLE POINT ENERGY\s+(\S+)',
                                                      text)[-1]))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--orca', type=Path, help='ORCA executable to generate new calculations')
    parser.add_argument('--scratch', type=Path, help='generate or read the three ORCA folders')
    parser.add_argument('--orders', nargs='+', type=int, default=[17, 29])
    args = parser.parse_args()
    if args.orca and not args.scratch:
        parser.error('--orca needs --scratch')
    if args.scratch:
        orca_runs(args.scratch, args.orca)
    if args.gpu:
        davidson_check()
    for rotated in (False, True):
        mf = scf.RHF(molecule(rotated)).run(conv_tol=1.e-11)
        for surface in ('SWIG', 'ISWIG'):
            print(json.dumps(dict(rotated=rotated, scheme=surface, **mesh_check(mf, surface))),
                  flush=True)
    mf = scf.RHF(molecule(False, 'def2-svp')).run(conv_tol=1.e-12)
    # Record whether ndarray geometry replacement actually cleared symmetry.
    probe = mf.mol.set_geom_(mf.mol.atom_coords(), unit='Bohr', symmetry=False, inplace=False)
    print(json.dumps(dict(ndarray_symmetry_after_false=probe.symmetry)), flush=True)
    for order in args.orders:
        print(json.dumps(pair(mf, 'ISWIG', order, args.gpu)), flush=True)
