"""Small open-shell locality and single-GPU probe for iterative (T).

Use with python -m benchmarks.dlpno_open_local. Timings are for one
gradient after its energy. The optional finite difference rebuilds the
reference, screening and amplitudes at each displacement.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from pyscf import gto, scf
from scipy.linalg import block_diag

from benchmarks.dlpno_open_gradient_check import CUTS, GEOMETRY, TIGHT, native
from electrolites.dlpno.reference_cpu import CPUUDLPNO


def _polish(mf):
    """Finish nearly converged ROHF on the tiny separated fragments only."""
    from pyscf.soscf.newton_ah import gen_g_hop_rohf
    solver = mf.newton()
    coeff, occ = mf.mo_coeff, mf.mo_occ
    for _ in range(12):
        g, hop, _ = gen_g_hop_rohf(mf, coeff, occ)
        if np.max(abs(g)) < 1e-11:
            break
        if g.size > 256 or np.max(abs(g)) > 1e-4:
            raise RuntimeError('ROHF outside the small-system Newton refinement range')
        h = np.stack([hop(x) for x in np.eye(g.size)], axis=1)
        coeff = coeff @ solver.update_rotate_matrix(np.linalg.solve(h, -g), occ)
    return solver.run(mo_coeff=coeff, mo_occ=occ, conv_tol=1e-13,
                      conv_tol_grad=1e-10, max_cycle=35).undo_newton()


def reference(dimers, spacing, dz=0.):
    """DF-UHF CH2+ for zero dimers, ROHF CH2+ with H2 spectators otherwise."""
    atom = GEOMETRY
    for i in range(1, dimers+1):
        x = spacing*i
        atom += f'; H {x} .015 -.31; H {x+.1} {0.14+.002*i} {0.409+.004*i}'
    mol = gto.M(atom=atom, charge=1, spin=1, basis='sto-3g' if dimers else '6-31g',
                verbose=0)
    if dz:
        coords = mol.atom_coords()
        coords[-1 if dimers else 1, 2] += dz
        mol.set_geom_(coords, unit='Bohr')
    opts = dict(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160)
    if not dimers:
        mf = scf.UHF(mol).density_fit().run(**opts)
    else:
        blocks = []
        for i in range(dimers+1):
            atoms = range(3) if not i else range(2*i+1, 2*i+3)
            spin = int(i == 0)
            frag = gto.M(atom=[(mol.atom_symbol(a), mol.atom_coord(a)) for a in atoms],
                         unit='Bohr', basis='sto-3g', spin=spin, charge=spin, verbose=0)
            dm = np.asarray(scf.RHF(frag).run(**opts).make_rdm1())
            blocks.append(dm if spin else (dm/2, dm/2))
        dm0 = np.array([block_diag(*channel) for channel in zip(*blocks)])
        mf = scf.ROHF(mol).run(dm0=dm0, **opts)
        if not mf.converged:
            mf = _polish(mf)
    if not mf.converged:
        raise RuntimeError('SCF did not converge')
    return mf


def driver(dimers=0, spacing=9., dz=0., cut=1e-5, ri_backend='cpu'):
    mf = reference(dimers, spacing, dz)
    return CPUUDLPNO(mf, reference='rohf' if dimers else 'qro', triples='t1',
                      integral_backend='local', ri_backend=ri_backend,
                      local_screening_options={}, lmo_cut=cut, pao_cut=cut,
                      dipole_tail_options=dict(order=6, theta=.25, leaf_width=4.),
                      verbose=0, **TIGHT, **({} if dimers else CUTS))


def signature(d):
    def rows(xs):
        return tuple(tuple(x) for x in xs)
    return (rows(d.pl.pairs), tuple(d.strong), rows(d.pao), rows(d.ribfs),
            tuple(x.shape[1] for x in d.Xpno), rows(d.trip), tuple(d.tno_scale),
            rows(d.local_integrals.maps.atoms['lmo']), rows(d.local_integrals.maps.atoms['pao']),
            d._dipole_tail_tree.signature)


def probe(dimers, spacing, cut, backend, ri_backend, fd=False):
    def solve(dz):
        d = driver(dimers, spacing, dz, cut, ri_backend)
        d.kernel()
        return d

    d = solve(0.)
    t = time.perf_counter()
    method = d.nuc_grad_method(backend=backend)
    g = method.kernel()
    elapsed = time.perf_counter()-t
    ri = method.profile['ri']
    result = dict(dimers=dimers, spacing_angstrom=spacing, cut=cut, backend=backend,
                  ri_backend=ri_backend, energy=d.e['tot'], atoms=d.mol.natm,
                  nao=d.mol.nao, gradient=g, gradient_seconds=elapsed,
                  translation_max=np.max(abs(g.sum(axis=0))), pairs=len(d.pl),
                  spin_pairs=len(d.sop), spin_triples=len(d.sot),
                  far_cell_pairs=d.dipole_tail_diagnostics['far_cell_pairs'],
                  envelopes=ri['ao_envelopes'],
                  largest_integral_bytes=ri['integral_blocks']['largest_integral_bytes'],
                  derivative_elements=ri['integral_blocks']['derivative_elements'],
                  ri_elements=sum(v['elements'] for v in ri['blocks'].values()),
                  diagnostics=method.diagnostics, timings=method.profile['timings'])
    if fd:
        h = 1e-4
        plus, minus = solve(h), solve(-h)
        if not signature(plus) == signature(d) == signature(minus):
            raise RuntimeError('Discrete selections changed at a displacement')
        value = (plus.e['tot']-minus.e['tot'])/(2*h)
        atom = d.mol.natm-1 if dimers else 1
        result.update(fd_atom=atom, fd_axis=2, step_bohr=h, finite_difference=value,
                      fd_error=g[atom, 2]-value)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dimers', type=int, nargs='+', default=[0], choices=range(5))
    parser.add_argument('--spacing', type=float, default=9.)
    parser.add_argument('--cut', type=float, default=1e-5)
    parser.add_argument('--backend', choices=['numpy', 'cupy'], default='numpy')
    parser.add_argument('--ri-backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--fd', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = []
    for n in args.dimers:
        data = probe(n, args.spacing, args.cut, args.backend, args.ri_backend, args.fd)
        print(json.dumps(data, default=native), flush=True)
        results.append(data)
        if args.output:
            args.output.write_text(json.dumps(results, indent=2, default=native)+'\n')


if __name__ == '__main__':
    main()
