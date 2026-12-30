"""UCIM spin-pair projection closure and truncation controls.

    python -m benchmarks.ucim_pno --gpu --json /scratch/ucim-mp.json
"""
import argparse
import json
from pathlib import Path

from pyscf import gto, scf

from .ucim_orca import SYSTEMS
from .ucim_dlpno_orca import WATER
from electrolites.dlpno_ump2 import exact_options
from electrolites.ucim import UCIM

METHODS = {'dlpno-ump2': 'ump2', 'pno-uccsd': 'uccsd', 'pno-uccsd(t)': 'uccsd(t)'}
TIGHT = dict(E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-10, MAXITER=150)
CHAIN = 'He 0 .2 0; H 1.35 0 .1; He 3.04 -.3 0; He 4.55 0 .2'
QUARTET = 'H 0 0 0; H 0 0 1.3; H .5 0 2.3'


def cases():
    for name, (spin, atom) in SYSTEMS.items():
        yield name, spin, atom, 'cc-pvdz', dict(threshold=0.), {}
    yield 'quartet', 3, QUARTET, '6-31g', dict(threshold=0.), {}
    yield 'chain', 1, CHAIN, '6-31g', dict(distance=1.95), {}
    yield 'doi', 1, CHAIN, '6-31g', dict(doi_threshold=.005), {}
    yield 'tails', 1, CHAIN, '6-31g', dict(distance=1.95, distant='dipole'), \
        dict(T_CUT_DO_IJ=.1, T_CUT_PRE=.01)


def _run(mf, method, kw, pno=None):
    x = UCIM(mf, method, auxbasis='cc-pvdz-ri', dlpno_options=pno, **kw)
    x.conv_tol, x.conv_tol_normt, x.max_cycle = 1e-11, 1e-9, 100
    return x, x.kernel()


def _row(r):
    out = dict(corr=r.e_corr, spin=r.by_spin, parts=r.parts, clusters=len(r.clusters))
    if 't' in r.parts:
        out['triples'] = r.t_by_spin
    if r.local_clusters is not None:
        ledgers = r.local_clusters
        out.update(components={k: float(a.sum()) for k, a in r.pair_components.items()},
                   retained=sum(len(c.ranks) for c in ledgers),
                   distant=sum(len(c.distant) for c in ledgers),
                   mp2_residual=max(c.residual for c in ledgers),
                   elements=sum(int(a*b) for c in ledgers for a, b in c.ranks.values()),
                   gpu_pairs=sum(c.gpu_stats['pairs'] for c in ledgers))
        if 'ccsd' in r.parts:
            out.update(cc_iterations=max(c.cc_iterations for c in ledgers),
                       cc_residual=max(c.cc_residual for c in ledgers))
    return out


def water_scan(mf, kw):
    """Isolate coupling to semicanonical null PNOs in a 19-virtual spin space."""
    rows = []
    for f in (0., 1e4):
        for cut in (1e-8, 1e-9, 1e-10, 1e-12, 1e-16, 0.):
            _, r = _run(mf, 'dlpno-ump2', kw, dict(TIGHT, T_CUT_PNO=cut, F_CUT=f))
            ranks = r.local_clusters[0].ranks
            rows.append(dict(f_cut=f, pno=cut, corr=r.e_corr, spin=r.by_spin,
                             semicanonical=float(r.pair_components['pno_trunc'].sum()),
                             elements=sum(a*b for a, b in ranks.values()),
                             same_spin_ranks=sorted({v[0] for k, v in ranks.items() if k[0] == k[1]})))
    return rows


def run(method, gpu):
    for name, spin, atom, basis, kw, domain in cases():
        mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
        mf = scf.UHF(mol).run(conv_tol=1e-13)
        base, ref = _run(mf, METHODS[method], kw)
        kw = dict(kw, c_lmo=[o.lmo for o in base.orb])
        out = dict(name=name, hf=float(mf.e_tot), reference=_row(ref))
        settings = dict(full=exact_options(), normal={}, cut=dict(T_CUT_PNO=1e-5, **domain))
        if name == 'h2o' and method == 'dlpno-ump2':
            settings.update(nofit=dict(T_CUT_MKN=0.), nopao=dict(T_CUT_DO=0.), nopno=dict(T_CUT_PNO=0.),
                            mulliken=dict(FIT_POPULATION='mulliken'))
            assert WATER.keys() <= settings.keys()
            out['scan'] = water_scan(mf, kw)
        for key, opt in settings.items():
            opts = dict(opt, **TIGHT)
            _, r = _run(mf, method, kw, opts)
            row = out[key] = _row(r)
            row['max_pair_delta'] = float(abs(r.pairs-ref.pairs).max())
            if 't' in r.parts:
                row['max_triple_delta'] = float(abs(r.triples-ref.triples).max())
            if gpu:
                _, g = _run(mf.to_gpu(), method, kw, opts)
                row['gpu_corr'] = g.e_corr
                row['gpu_pairs'] = _row(g)['gpu_pairs']
                row['gpu_max_delta'] = float(max(
                    [abs(g.e_corr-r.e_corr), abs(g.triples-r.triples).max()] +
                    [abs(a-g.pair_components[k]).max() for k, a in r.pair_components.items()]))
        print(name, out['full']['max_pair_delta'], out['cut']['corr']-ref.e_corr,
              out['cut'].get('gpu_max_delta'), flush=True)
        yield out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=METHODS, default='dlpno-ump2')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--json', type=Path)
    args = p.parse_args()
    out = dict(method=args.method, cases=list(run(args.method, args.gpu)))
    text = json.dumps(out, indent=2, allow_nan=False)+'\n'
    if args.json:
        args.json.write_text(text)
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
