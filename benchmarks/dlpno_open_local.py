"""Small open-shell locality and single-GPU probe for iterative (T).

Use with python -m benchmarks.dlpno_open_local. Timings are for one
gradient after its energy. The optional finite difference rebuilds the
reference, screening and amplitudes at each displacement.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from pyscf import gto, scf
from scipy.linalg import block_diag

from benchmarks.dlpno_open_gradient_check import CUTS, GEOMETRY, TIGHT, native
from electrolites.dlpno.reference_cpu import CPUUDLPNO
from electrolites.dlpno.setup import orthogonalization_trace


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


def _hydrogen_chain(count, dx):
    """Alternating 1.30/0.80 Å links. Displace the last H along the chain."""
    xyz = [[2.1*(i//2)+1.30*(i%2), .05*np.sin(i), .11*np.cos(i)] for i in range(count)]
    mol = gto.M(atom=[('H', r) for r in xyz], spin=1, basis='sto-3g', verbose=0)
    if dx:
        coords = mol.atom_coords()
        coords[-1, 0] += dx
        mol.set_geom_(coords, unit='Bohr')
    mf = scf.ROHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=160)
    if not mf.converged:
        raise RuntimeError('Chain SCF did not converge')
    return mf


def driver(dimers=0, spacing=9., dz=0., cut=1e-5, ri_backend='cpu', ri_pair_cut=0., *,
           chain=None, somo_hops=None):
    mf = _hydrogen_chain(chain, dz) if chain else reference(dimers, spacing, dz)
    rohf = bool(dimers or chain)
    return CPUUDLPNO(mf, reference='rohf' if rohf else 'qro', triples='t1',
                      integral_backend='local', ri_backend=ri_backend, somo_hops=somo_hops,
                      local_screening_options={}, lmo_cut=cut, pao_cut=cut, ri_pair_cut=ri_pair_cut,
                      dipole_tail_options=dict(order=6, theta=.25, leaf_width=4.),
                      verbose=0, **TIGHT, **({} if rohf else CUTS))


def _solve_with_pivots(d):
    """Track PAO column sets, including crude pairs discarded after screening."""
    digest = hashlib.sha256()
    outer = orthogonalization_trace.get()

    class PivotTrace:
        def append(self, row):
            # The trace supplies sorted local indices. Only membership matters.
            size, columns, rank = row
            digest.update(np.asarray([size, rank, *columns], dtype='<i8').tobytes())
            if outer is not None:
                outer.append(row)

    token = orthogonalization_trace.set(PivotTrace())
    try:
        d.kernel()
    finally:
        orthogonalization_trace.reset(token)
    d._benchmark_pivots = digest.hexdigest()


def signature(d):
    def rows(xs):
        return tuple(tuple(x) for x in xs)
    return (rows(d.pl.pairs), tuple(d.strong), rows(d.pao), rows(d.ribfs),
            tuple(x.shape[1] for x in d.Xpno), rows(d.trip), tuple(d.tno_scale),
            rows(d.local_integrals.maps.atoms['lmo']), rows(d.local_integrals.maps.atoms['pao']),
            rows(d.somo_domains) if d.somo_domains is not None else None,
            d.local_integrals.ao_neighbors, d._benchmark_pivots, d._dipole_tail_tree.signature)


def probe(dimers, spacing, cut, backend, ri_backend, fd=False, ri_tile_ao=64, ri_pair_cut=0.,
          *, chain=None, somo_hops=None):
    def solve(dz):
        d = driver(dimers, spacing, dz, cut, ri_backend, ri_pair_cut,
                   chain=chain, somo_hops=somo_hops)
        _solve_with_pivots(d)
        return d

    d = solve(0.)
    t = time.perf_counter()
    method = d.nuc_grad_method(backend=backend, ri_tile_ao=ri_tile_ao)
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
                  somo=method.profile['somo'],
                  largest_integral_bytes=ri['integral_blocks']['largest_integral_bytes'],
                  ri_tile_ao=ri_tile_ao,
                  ri_pair_cut=ri_pair_cut,
                  integral_elements=ri['integral_blocks']['integral_elements'],
                  screened_elements=ri['integral_blocks'].get('screened_integral_elements', 0),
                  derivative_elements=ri['integral_blocks'].get('derivative_elements', 0),
                  largest_derivative_bytes=ri['integral_blocks'].get('largest_derivative_bytes', 0),
                  ri_elements=sum(v['elements'] for v in ri['blocks'].values()),
                  diagnostics=method.diagnostics, timings=method.profile['timings'])
    if chain:
        result.update(hydrogen_chain=chain, dimers=None, spacing_angstrom=None)
    if fd:
        h = 1e-4
        plus, minus = solve(h), solve(-h)
        if not signature(plus) == signature(d) == signature(minus):
            raise RuntimeError('Discrete selections changed at a displacement')
        value = (plus.e['tot']-minus.e['tot'])/(2*h)
        atom = d.mol.natm-1 if dimers or chain else 1
        axis = 0 if chain else 2
        result.update(fd_atom=atom, fd_axis=axis, step_bohr=h, finite_difference=value,
                      fd_error=g[atom, axis]-value)
    return result


def compare(dimers, spacing, cut, repeat, *, forward=False, sources=False):
    """Same CPU energy, alternating CPU/GPU gradients, including plan setup."""
    import cupy as cp
    d = driver(dimers, spacing, cut=cut)
    d.kernel()
    rows = []
    ref = None
    if sources:
        modes = ('original_gpu', 'gpu')
        order = ['warm_gpu']
        for i in range(repeat):
            order.extend(modes[::-1] if i % 2 == 0 else modes)
    elif forward:
        # Compare the previous tiled, warm-started, batched code to the
        # current defaults. Include setup in every run after warming CUDA.
        modes = ('previous_gpu', 'gpu', 'cpu')
        order = ['warm_gpu']
        for i in range(repeat):
            order.extend(modes[i % 3:] + modes[:i % 3])
    else:
        modes = ('cpu', 'gpu')
        order = ['legacy_cpu', 'legacy_gpu']
        for i in range(repeat):
            order.extend(('gpu', 'cpu') if i % 2 == 0 else ('cpu', 'gpu'))
    for mode in order:
        device = mode.endswith('gpu')
        legacy = mode.startswith('legacy')
        op = '0' if legacy else '1'
        newer = '0' if legacy or mode.startswith('previous') else '1'
        with patch.dict(os.environ, DLPNO_OPEN_CCSD_BATCH=op, DLPNO_OPEN_CCSD_WARM_START=op,
                        DLPNO_OPEN_CCSD_SHARE=newer, DLPNO_OPEN_GROUP_SPIN=newer,
                        DLPNO_OPEN_CCSD_SOURCES=str(int(sources and mode != 'original_gpu')),
                        DLPNO_OPEN_CCSD_POLAR='0',
                        DLPNO_OPEN_TRIPLES_SOURCES='0',
                        DLPNO_OPEN_TRIPLES_BATCH=newer,
                        DLPNO_ADJOINT_CUDA_GRAPH='1'):
            cp.cuda.get_current_stream().synchronize()
            start = time.perf_counter()
            method = d.nuc_grad_method(backend='cupy' if device else 'numpy',
                                       ri_backend='gpu' if device else 'cpu',
                                       ri_tile_ao=0 if legacy else 64)
            g = method.kernel()
            cp.cuda.get_current_stream().synchronize()
            seconds = time.perf_counter()-start
        if ref is None:
            ref = g
        error = np.max(abs(g-ref))
        if error > 2e-9:
            raise RuntimeError(f'{mode} gradient error {error:.3e} Eh/bohr')
        info = method.diagnostics['ccsd']
        integral = method.profile['ri']['integral_blocks']
        rows.append(dict(mode=mode, seconds=seconds, error=error,
                         shared_reads=sum(integral.get('shared_'+name+'_reads', 0)
                                          for name in ('qia', 'qij', 'qab')),
                         root_check=info['root_check'], reused_root=info['reused_root'],
                         triplet_ri=method.diagnostics.get('triplet_ri'),
                         triples_forward=method.diagnostics['triples'].get('forward'),
                         triples_seconds=sum(method.profile['timings'][name]
                                             for name in ('t0_prescreen', 'triples')),
                         primal_iterations=info['primal_iterations'],
                         ccsd_sources=method.diagnostics.get('ccsd_sources'),
                         correlation_reverse_seconds=method.profile['timings']['correlation_reverse'],
                         ccsd_seconds=method.profile['timings']['lccsd'],
                         setup_seconds=info['operator_setup_seconds'],
                         krylov_seconds=info['krylov_seconds'],
                         adjoint_residual=info['adjoint_residual'],
                         operator=info.get('operator')))
    return dict(dimers=dimers, spacing_angstrom=spacing, cut=cut,
                gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)['name'].decode(),
                reference_gradient=ref, rows=rows,
                median_seconds={m: np.median([r['seconds'] for r in rows if r['mode'] == m])
                                for m in modes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    systems = parser.add_mutually_exclusive_group()
    systems.add_argument('--dimers', type=int, nargs='+', default=[0], choices=range(5))
    systems.add_argument('--chain', type=int, nargs='+', choices=[5, 7, 9],
                         help='ROHF H chains with fixed alternating x spacings, FD along x')
    parser.add_argument('--spacing', type=float, default=9.)
    parser.add_argument('--cut', type=float, default=1e-5)
    parser.add_argument('--ri-pair-cut', type=float, default=0.)
    parser.add_argument('--somo-hops', type=int, help='Restrict beta SOMOs by occupied pair graph distance')
    parser.add_argument('--backend', choices=['numpy', 'cupy'], default='numpy')
    parser.add_argument('--ri-backend', choices=['cpu', 'gpu'], default='cpu')
    parser.add_argument('--ri-tile-ao', type=int, default=64, help='0 uses both explicit derivatives')
    parser.add_argument('--compare', type=int, metavar='REPEATS',
                        help='Run matched CPU and GPU gradients on a shared parent')
    changes = parser.add_mutually_exclusive_group()
    changes.add_argument('--forward', action='store_true',
                         help='With --compare, time the forward changes against the previous GPU code')
    changes.add_argument('--sources', action='store_true',
                         help='With --compare, toggle batching of the CCSD RI source terms')
    parser.add_argument('--fd', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if (args.forward or args.sources) and args.compare is None:
        parser.error('--forward and --sources require --compare')
    if args.compare is not None and (args.compare < 1 or args.fd or args.backend != 'numpy'
                                     or args.ri_backend != 'cpu' or args.ri_tile_ao != 64
                                     or args.ri_pair_cut or args.chain or args.somo_hops is not None):
        parser.error('--compare needs positive repeats and chooses its own backends and tile sizes')
    results = []
    for n in args.chain or args.dimers:
        if args.compare:
            data = compare(n, args.spacing, args.cut, args.compare, forward=args.forward,
                           sources=args.sources)
        else:
            data = probe(0 if args.chain else n, args.spacing, args.cut,
                         args.backend, args.ri_backend, args.fd, args.ri_tile_ao,
                         args.ri_pair_cut, chain=n if args.chain else None, somo_hops=args.somo_hops)
        print(json.dumps(data, default=native), flush=True)
        results.append(data)
        if args.output:
            args.output.write_text(json.dumps(results, indent=2, default=native)+'\n')


if __name__ == '__main__':
    main()
