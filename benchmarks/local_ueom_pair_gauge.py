"""Separate Boys-frame sensitivity from spin-EOM CPU/GPU arithmetic."""
import argparse
import json

import numpy as np
import pyscf
from pyscf import gto, scf

from electrolites import local_ueom_pair as pair
from electrolites.dlpno.reference_cpu import CPUUDLPNO, boys_curvature
from .local_ueom import ATOM, AUX
from .local_ueom_pair import DATA, SECTORS, SPINS, _roots


OUT = DATA.with_name('local_ueom_pair_gauge.json')
OPTIONS = dict(reference='qro', auxbasis=AUX, triples=None, E_CONVERGENCE=1e-10,
               R_CONVERGENCE=1e-9, T_CUT_PAIRS=.005, T_CUT_PNO=1e-4)


def localization(mol, c):
    """Boys centers of the three active DOMOs, with a finite rotation test."""
    c = c[:, :3]
    r = c.T @ mol.intor_symmetric('int1e_r', comp=3) @ c
    centers = np.diagonal(r, axis1=1, axis2=2)
    score = float(np.sum(centers**2))
    gains = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        x = np.array([.5*(centers[:, i]-centers[:, j]), r[:, i, j]])
        w, v = np.linalg.eigh(x@x.T)
        angle = .5*np.arctan2(v[1, 1], v[0, 1])
        co, si = np.cos(angle), np.sin(angle)
        rotation = np.eye(3)
        rotation[np.ix_([i, j], [i, j])] = [[co, -si], [si, co]]
        changed = np.diagonal(rotation.T@r@rotation, axis1=1, axis2=2)
        gain = float(np.sum(changed**2)-score)
        if abs(gain-2*(w[1]-x[0]@x[0])) > 1e-12:
            raise RuntimeError('inconsistent two-orbital rotation')
        gains.append(gain)
    h, _ = boys_curvature(mol, c)
    return dict(score=score, plane_gains=gains, **h)


def case(mf, device, c_lmo=None, checked=False):
    if device:
        from electrolites.dlpno.uhf import UDLPNO
        d = UDLPNO(mf.to_gpu(), c_lmo=c_lmo, **OPTIONS)
    else:
        d = CPUUDLPNO(mf, c_lmo=c_lmo, ensure_minimum=checked, **OPTIONS)
    energies = {}
    original = d.lmp2_iterations

    def capture():
        values = original()
        energies.update({f'{i}{j}': float(values[k])
                         for k, (i, j) in enumerate(d.pl.pairs) if i < j})
        return values

    d.lmp2_iterations = capture
    d.kernel()
    del d.lmp2_iterations
    ref = pair.from_dlpno(d, missing='mp2')
    c = d.orb.C_lmo
    row = dict(boys=localization(mf.mol, c), pairs=energies, strong=int(ref.strong.sum()),
               reference=ref.e_reference, lmp2=float(d.e['lmp2']))
    for sector in SECTORS:
        p = pair.Problem(ref, sector, mode='projected')
        for spin in SPINS:
            space = ref.local_space(spin, sector=sector)
            roots = _roots(p, space)
            row[sector+'_'+spin] = dict(size=space.size, energy=roots.energies.tolist(),
                                        full_residual=roots.full_residual.tolist())
    print(device, checked, row, flush=True)
    return c, row


def run():
    import cupy
    import electrolites
    electrolites.patch('fastccsd')
    mf = scf.UHF(gto.M(atom=ATOM, basis='6-31g', spin=1, verbose=0)).run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError('unconverged UHF')
    frame, rows = {}, {}
    for name, device, source in [('cpu', False, None), ('gpu', True, None),
                                 ('gpu_fixed', True, 'cpu'), ('cpu_fixed', False, 'gpu'),
                                 ('cpu_min', False, None)]:
        frame[name], rows[name] = case(mf, device, frame.get(source), name == 'cpu_min')
    overlap = {k: np.abs(c.T@mf.get_ovlp()@frame['gpu']).round(10).tolist()
               for k, c in frame.items() if k in ('cpu', 'cpu_min')}
    return dict(pyscf=pyscf.__version__, cupy=cupy.__version__, atom=ATOM,
                basis='6-31g', options=OPTIONS, overlaps_gpu=overlap, rows=rows)


def validate(data):
    """Check shared-frame agreement in either direction and after minimization."""
    rows = data['rows']
    for host, device in [('cpu', 'gpu_fixed'), ('cpu_fixed', 'gpu'), ('cpu_min', 'gpu')]:
        a, b = rows[host], rows[device]
        if a['strong'] != b['strong']:
            raise RuntimeError('inconsistent strong-pair count')
        # The minimum can have a different permutation of the three DOMOs.
        if host == 'cpu_min':
            overlap = np.array(data['overlaps_gpu'][host])
            np.testing.assert_allclose(overlap.max(axis=0), 1., atol=1e-8, rtol=0.)
        for field in ('reference', 'lmp2'):
            np.testing.assert_allclose(a[field], b[field], atol=1e-9, rtol=0.)
        x, y = [sorted(r['pairs'].values()) for r in (a, b)]
        np.testing.assert_allclose(x, y, atol=1e-9, rtol=0.)
        for sector in SECTORS:
            for spin in SPINS:
                key = sector+'_'+spin
                if a[key]['size'] != b[key]['size']:
                    raise RuntimeError('inconsistent reduced dimensions')
                for name in ('energy', 'full_residual'):
                    np.testing.assert_allclose(a[key][name], b[key][name], atol=1e-8, rtol=0.)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out')
    args = parser.parse_args()
    result = run()
    validate(result)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=2)
            f.write('\n')
