"""TeH2+ gradients, force constants and mixed derivatives against ORCA 7."""
import argparse
from functools import partial
import json
from pathlib import Path

from pyscf import gto, scf
from pyscf.gto.basis import parse_gaussian

from benchmarks import ump2_hessian_orca as native
from benchmarks.magnetizability_ecp import spec
from electrolites.dlpno_ump2 import tighten

DATA = Path(__file__).with_name('data')/'ump2_ecp_orca7.json'
METHODS = ('conv', 'ri', 'j', 'scs')


def specification(model):
    _, atoms, xyz = spec('teh2')
    return atoms, 1, xyz


def deck(model, k):
    return native.deck(model, k, spec=specification, basis='def2-SVP', charge=1,
                       core='NoFrozenCore')


def reference(model, k=0, *, aux):
    symbols, spin, xyz = specification(model)
    mol = gto.M(atom=list(zip(symbols, xyz+native.H*k*native.V)), charge=1, spin=spin,
                basis='def2-svp', ecp={'Te': 'def2-svp'}, unit='bohr', verbose=0)
    if mol.atom_nelec_core(0) != 28:
        raise ValueError('expected a 28-electron Te ECP')
    mf = scf.UHF(mol)
    if model in ('j', 'scs'):
        method = 'j' if model == 'j' else 'jk'
        mf = mf.density_fit('def2-universal-'+method+'fit', only_dfj=method == 'j')
    mf.direct_scf = False
    mf.run(conv_tol=1.e-12, max_cycle=200)
    tighten(mf, tol=1.e-12)
    fit = None if model == 'conv' else {s: parse_gaussian.load(aux, s) for s in set(symbols)}
    opts = dict(c_os=1.2, c_ss=1/3) if model == 'scs' else {}
    return mf, dict(auxbasis=fit, **opts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--orca', type=Path)
    parser.add_argument('--aux', type=Path, help='full def2-svp-ri.gbs from Psi4')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--backend', default='numpy', choices=('numpy', 'cupy'))
    parser.add_argument('--write', type=Path)
    parser.add_argument('--exchange-probe', action='store_true')
    args = parser.parse_args()
    if args.orca and not args.root:
        parser.error('--orca requires a fresh --root')
    if args.root:
        table = native.runs(args.root, args.orca, args.jobs, methods=METHODS, make_input=deck)
        if args.write:
            args.write.write_text(json.dumps(table, indent=2, allow_nan=False)+'\n')
    else:
        table = json.loads(DATA.read_text())
    build = partial(reference, aux=args.aux)
    for model in METHODS:
        if model != 'conv' and args.aux is None:
            print('Use --aux for RI-MP2 comparisons')
            break
        native.compare(model, table, args.backend, build=build)
    if args.exchange_probe and args.aux is not None:
        native.exchange_probe('scs', table, build=build)
