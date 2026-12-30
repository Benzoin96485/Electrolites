"""Positive-space determinant checks for Kramers-paired spinor NOCI."""
import argparse
from itertools import combinations
import json
from math import comb
import time

import numpy as np
import scipy.linalg as la

from electrolites import spinor_noci as ci, x2c_spinor as sp
from electrolites._population import host
from . import spinor_london
from .spinor_doublet import maximum


def _annihilate(amplitudes, m, n):
    """Apply every annihilation operator to CI columns, including fermion signs."""
    rows = {c: i for i, c in enumerate(combinations(range(m), n-1))}
    out = np.zeros((len(rows), m, *amplitudes.shape[1:]), dtype=complex)
    for j, occ in enumerate(combinations(range(m), n)):
        for i, q in enumerate(occ):
            out[rows[occ[:i]+occ[i+1:]], q] = (-1)**i*amplitudes[j]
    return out


def _operator(a, h):
    return np.einsum('ipa,...pq,iqb->...ab', a.conj(), h, a, optimize=True)


def _hamiltonian(m, n, h, g, v, nuclear):
    a = _annihilate(v, m, n)
    value = _operator(a, h)
    if n >= 2:
        b = _annihilate(a, m, n-1)
        value += .5*np.einsum('irpa,pqrs,isqb->ab', b.conj(), g, b, optimize=True)
    s = v.conj().T@v
    return value+nuclear*s, s, a


def _integrals(result):
    """Full complex spherical spinor tensors in the chosen electronic space."""
    sys = result._system
    m, c = sys.mol, sys.c
    t = np.vstack(m.sph2spinor_coeff())
    u = la.block_diag(t, t).conj().T
    p = u@host(result.embedding)
    a = np.average(m.atom_coords(), axis=0, weights=m.atom_charges())
    with m.with_common_orig(a):
        s, h, _, z = spinor_london._one(m, c, False, False)
        g, _ = spinor_london._eri(m, False, False)
    if maximum(p.conj().T@s@p-np.eye(sys.m)) > 2.e-11:
        raise ArithmeticError('projector lost orthonormality')
    occ = p.conj().T@s@u@host(result.generators)
    eri = np.einsum('ijkl,ip,jq,kr,ls->pqrs', g, p.conj(), p, p.conj(), p, optimize=True)
    return occ, p.conj().T@h@p, eri, 2.*p.conj().T@z@p, p


def determinants(result):
    """Expand every generator in the orthonormal positive-energy Fock space."""
    sys = result._system
    m, n = sys.m, sys.nelec
    size = comb(m, n)
    if size > 4000 or m > 16:
        raise ValueError('small determinant check only')
    occ, h, g, z, p = _integrals(result)
    rows = np.asarray(list(combinations(range(m), n)))
    v = np.linalg.det(occ[:, rows]).T
    ham, overlap, a = _hamiltonian(m, n, h, g, v, sys.nuclear)
    u = result.coefficients
    q = _operator(a, z)
    projected = u.conj().T@q@u
    energy = u.conj().T@ham@u
    y = result.doublet(frame='pair')
    hfc = []
    for rec in y.hyperfine:
        with sys.mol.with_rinv_origin(sys.mol.atom_coord(rec.atom)), sys.mol.with_rinv_zeta(rec.zeta):
            x = sys.c*sys.mol.intor('int1e_sa01sp_spinor')
            empty = np.zeros_like(x)
            op = np.block([[empty, x], [x.conj().swapaxes(1, 2), empty]])
            probe = _operator(a, p.conj().T@op@p)
            hfc.append(maximum(u[:, :2].conj().T@probe@u[:, :2]-rec.operator))
    out = dict(count=size, rank=result.rank, energy=maximum(energy-np.diag(result.energies)),
               overlap=maximum(overlap-result.overlap), hamiltonian=maximum(ham-result.hamiltonian),
               zeeman=maximum(projected-result.zeeman()), doublet=maximum(projected[:, :2, :2]-y.zeeman),
               hyperfine=max(hfc), total=float(result.energies[0]))
    if size <= 200:
        full, _, _ = _hamiltonian(m, n, h, g, np.eye(size), sys.nuclear)
        out['fci'] = float(la.eigvalsh(full)[0])
        out['variational_gap'] = out['total']-out['fci']
    return out


def full(state, projector='mean_field'):
    """One determinant per time-reversed occupation pair spans the full CI."""
    sys = state._system
    if comb(sys.m, sys.nelec) > 100:
        raise ValueError('small FCI check only')
    u, levels = ci._space(state, projector)
    configs = []
    for occ in combinations(range(sys.m), sys.nelec):
        partner = tuple(sorted((i+sys.n) % sys.m for i in occ))
        if occ < partner:
            configs.append(np.eye(sys.m, dtype=complex)[:, occ])
    occ = sys.xp.asarray(configs)
    return ci._assemble(sys, u, levels, projector, occ, None, 1.e-10, 8)


def check(label='h3', *, gpu=False, projector='mean_field', light_speed=12., exact=False):
    m = spinor_london.system(label)
    state = sp.solve(m, light_speed=light_speed, gpu=gpu)
    t = time.perf_counter()
    if exact:
        y = full(state, projector)
    else:
        y = ci.solve(state, projector=projector,
                     rotations=[[0., np.pi/2., 0.], [-np.pi/2., 0., 0.]])
    seconds = time.perf_counter()-t
    return dict(label=label, gpu=gpu, seconds=seconds, projector=projector, exact=exact,
                orth=y.orthogonality_error, residual=y.projected_residual, **determinants(y))


def _radical(label, basis):
    from pyscf import gto

    if label == 'water':
        a = np.deg2rad(109.62/2)
        y, z = 1.1056*np.array([np.sin(a), np.cos(a)])
        return gto.M(atom=[('O', (0., 0., 0.)), ('H', (0., y, z)), ('H', (0., -y, z))],
                     spin=1, charge=1, basis=basis, verbose=0)
    if label == 'nh2':
        return gto.M(atom='N 0 0 .1; H 0 .82 -.52; H 0 -.82 -.52',
                     spin=1, basis=basis, verbose=0)
    if label == 'h3':
        return spinor_london.system(label)
    raise ValueError(label)


def scan(label='water', *, gpu=False, projector='mean_field', basis='cc-pvdz',
         light_speed=None, cutoff=1.e-8):
    """Compare free stationary axes and rotations of a single determinant."""
    m = _radical(label, basis)
    t = time.perf_counter()
    opt = sp.scan_axes(m, gpu=gpu, light_speed=light_speed, conv_tol=1.e-13,
                       conv_tol_grad=1.e-10)
    scf_time = time.perf_counter()-t
    seed = opt['lowest']
    rest = [q for q in opt['states'] if q is not seed]
    axis = np.pi/2.
    rotations = [[0., axis, 0.], [-axis, 0., 0.]]
    rows = []
    for tag, inputs, rot in (('single', [], []), ('axes', rest, []),
                             ('rotated', [], rotations), ('both', rest, rotations)):
        t = time.perf_counter()
        result = ci.solve(seed, inputs, projector=projector, rotations=rot, cutoff=cutoff)
        pair = result.doublet(frame='pair')
        rows.append(dict(mode=tag, rank=result.rank, energy=pair.energy,
                         seconds=time.perf_counter()-t, max_metric=result.orthogonality_error,
                         min_kept=float(result.overlap_eigenvalues[-result.rank]),
                         residual=result.projected_residual, discarded=result.full_residual,
                         projection=float(result.projection_singular_values.min()),
                         g=pair.principal_magnitudes.tolist(),
                         shift_ppm=((pair.principal_magnitudes-2.)*1.e6).tolist(),
                         h=[x.principal_magnitudes.tolist() for x in pair.hyperfine]))
    sweep = []
    for threshold in (1.e-4, 1.e-6, 1.e-8, 1.e-10):
        try:
            model = result.rediagonalize(threshold)
            pair = model.doublet(atoms=[], frame='pair')
        except (ArithmeticError, ValueError) as exc:
            sweep.append(dict(cutoff=threshold, error=str(exc)))
            continue
        sweep.append(dict(cutoff=threshold, rank=model.rank, energy=pair.energy,
                          g=pair.principal_magnitudes.tolist(), residual=model.projected_residual,
                          full=model.full_residual))
    return dict(molecule=label, basis='sto-3g' if label == 'h3' else basis, nao=m.nao,
                gpu=gpu, projector=projector, sweep=sweep,
                scf_seconds=scf_time, energies=opt['energies'].tolist(), results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', choices=['h3', 'p', 'li', 'b'], default='h3')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--exact', action='store_true')
    parser.add_argument('--projector', choices=['mean_field', 'core'], default='mean_field')
    parser.add_argument('--light-speed', type=float)
    parser.add_argument('--scan', choices=['h3', 'water', 'nh2'])
    parser.add_argument('--basis', default='cc-pvdz')
    parser.add_argument('--cutoff', type=float, default=1.e-8)
    args = parser.parse_args()
    if args.scan:
        result = scan(args.scan, gpu=args.gpu, projector=args.projector, basis=args.basis,
                      light_speed=args.light_speed, cutoff=args.cutoff)
    else:
        result = check(args.label, gpu=args.gpu, projector=args.projector,
                       light_speed=12. if args.light_speed is None else args.light_speed,
                       exact=args.exact)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
