"""Compare UCIM to canonical PySCF, ORCA 7 archives, and optionally the GPU.

    python -m benchmarks.ucim --gpu --json /scratch/ucim.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import df, gto, mp, scf
from pyscf.mp.dfump2 import DFUMP2

from benchmarks.ucim_orca import DATA, SYSTEMS
from electrolites.ucim import UCIM

AUX = 'cc-pvdz-ri'
MODELS = dict(SYSTEMS, hehhe=(1, 'He 0 0 0; H 0 0 2.3; He 0 .1 4.6'))


def _reference(mf, core, exact):
    ref = mp.UMP2(mf, frozen=core) if exact else DFUMP2(mf, frozen=core)
    if not exact:
        ref.with_df = df.DF(mf.mol, AUX)
    ref.kernel()
    return dict(mp2=float(ref.e_corr), os=float(ref.e_corr_os), ss=float(ref.e_corr_ss))


def _domains(name):
    yield 'full', dict(doi_threshold=0.)
    if name == 'hehhe':
        yield 'distance', dict(distance=2.5)
        yield 'doi', dict(doi_threshold=.001, virtual_threshold=.01)
        yield 'local', dict(distance=2.5, virtual_threshold=.03)
    else:
        # Deliberately severe cutoffs probe the breakdown of a dipole
        # expansion for overlapping orbitals and the short-range protection.
        yield 'distance', dict(distance=.75)
        yield 'doi', dict(doi_threshold=.13, virtual_threshold=.03)
        yield 'protected', dict(doi_threshold=.13, virtual_threshold=.03, dipole_min_distance=2.)


def controls(name, gpu):
    spin, atom = MODELS[name]
    mf = scf.UHF(gto.M(atom=atom, basis='cc-pvdz', spin=spin, max_memory=8000, verbose=0))
    mf.run(conv_tol=1e-13)
    if not mf.converged:
        raise RuntimeError(f'{name} SCF failed')
    device = mf.to_gpu() if gpu else None
    native = [x for x in json.loads(DATA.read_text()) if x['name'] == name and not x['cim']]
    for exact in (False, True):
        opts = dict(integrals='exact') if exact else dict(auxbasis=AUX)
        ref = _reference(mf, 0 if name == 'hehhe' else 1, exact)
        for scheme, domain in _domains(name):
            x = UCIM(mf, **opts, **domain)
            r = x.kernel()
            row = dict(name=name, integrals=x.integrals, scheme=scheme, domain=domain,
                       hf=r.e_hf, corr=r.e_corr, parts=r.parts, spin=r.by_spin,
                       nclusters=len(x.clusters), natoms=[len(c.atoms) for c in x.clusters],
                       outside=len(r.outside_pairs), canonical=ref, error=r.e_corr-ref['mp2'])
            if scheme == 'full' and not exact and native:
                row['orca_off_error'] = r.e_corr-next(
                    y['corr'] for y in native if y['method'] == 'RI-MP2')
            if gpu:
                y = UCIM(device, c_lmo=[a.lmo for a in x.orb], **opts, **domain)
                g = y.kernel()
                if not y.gpu or not np.array_equal(y.near, x.near):
                    raise AssertionError('wrong backend or changed domains')
                row.update(gpu_corr=g.e_corr, gpu_pair_max=float(abs(g.pairs-r.pairs).max()),
                           gpu_error=g.e_corr-r.e_corr)
            yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--systems', nargs='+', choices=tuple(MODELS), default=list(MODELS))
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--json', type=Path)
    args = p.parse_args()
    rows = []
    for name in args.systems:
        for row in controls(name, args.gpu):
            print(json.dumps(row), flush=True)
            rows.append(row)
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2)+'\n')


if __name__ == '__main__':
    main()
