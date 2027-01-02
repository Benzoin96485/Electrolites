"""Resolve the London HF contribution in the native MP2 magnetizability controls."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from . import mp2_magnetizability_orca as base
from .mp2_ri_vcd import fitted, ri

DATA = Path(__file__).with_name('data')/'mp2_london_magnetizability_orca7.json'
LABELS = {'exact': 'hf', 'j': 'hfj', 'jk': 'hfjk'}
GEOMETRIES = {
    'water': base.WATER,
    'ammonia': """N  .11  .15 -.2
H 1.73 -.12  .51
H -.94 1.43  .63
H -.88 -1.5  .44""",
    'co': """C -.33  .51 -.55
O 1.21 -.47  .62""",
}


def inputs():
    decks = dict(base.inputs())
    for label, atoms in GEOMETRIES.items():
        if label == 'water':
            continue
        for key in LABELS.values():
            name = key+'-london'
            yield label+'-'+name, decks[name].replace(base.WATER, atoms)


def diagnostic(mf, method):
    """Change explicit second derivatives and overlap-weighted exchange separately."""
    from electrolites import magnetizability as hf

    mol = mf.mol
    exchange = (0., 1., 1., 'HF')
    extra = None
    if method != 'exact':
        # The independent HF routine forms exact bare dG/dB. Shift it to
        # the fitted value, keeping the actual RI reference response kernel.
        g = np.array([fitted(mol, mf.with_df.auxbasis, v).imag for v in np.eye(3)])
        exact = -mol.intor('int2e_ig1', comp=3)
        g -= exact+exact.transpose(0, 3, 4, 1, 2)
        dm = mf.make_rdm1()
        extra = np.einsum('xpqrs,sr->xpq', g, dm)
        if method == 'jk':
            extra -= .5*np.einsum('xpqrs,qr->xps', g, dm)
        extra = extra[None]
    a = hf._first_order(mf, np, exchange, 1.e-11, 80, f1_extra=extra)
    explicit = -hf._second_order(mf, a.co, a.energies, a.fac, exchange, a.centers)
    out = explicit-.5*(a.curvature+a.curvature.T)
    if method != 'jk':
        return out, out
    # Rebuild G(dP) from exact exchange only for the energy-weighted
    # density term. The fitted CP-HF orbitals stay unchanged.
    co = a.co[0]
    density = 2*a.c1[0] @ co.T
    density = density-density.swapaxes(-1, -2)
    induced = mf.undo_df().gen_response(hermi=2)(density)-mf.gen_response(hermi=2)(density)
    s = -co.T @ mol.intor('int1e_igovlp', comp=3) @ co
    w = co.T @ induced @ co
    correction = 2*np.einsum('aji,bji->ab', s, w)
    return out, out+.5*(correction+correction.T)


def compare(data, *, labels=GEOMETRIES, gpu=False, fields=False):
    from electrolites import mp2_magnetizability as mag

    original = json.loads(base.DATA.read_text())
    result = {}
    for label in labels:
        m = gto.M(atom=GEOMETRIES[label], basis='def2-svp', unit='Bohr', verbose=0)
        for method, ref in LABELS.items():
            name = ref+'-london'
            if label == 'water':
                rec = original[name]
                deck = dict(base.inputs())[name]
            else:
                rec = data[label+'-'+name]
                deck = dict(inputs())[label+'-'+name]
            if rec['input'] != deck or rec['method'] != 'SCF' or not rec['normal']:
                raise ValueError(f'invalid native control for {label} {method}')
            target = np.asarray(rec['tensor'])
            mf = ri.solve(m, method=method)
            x = mag.kernel(mf.to_gpu() if gpu else mf, gauge='london',
                           auxbasis=ri.PAIR, frozen=2 if label == 'co' else 1)
            partial, probe = diagnostic(mf, method)
            row = dict(energy=float(abs(mf.e_tot-rec['energy'])),
                       scf=ri.maximum(x['scf']-target), corr=ri.maximum(x['corr']),
                       exact_second=ri.maximum(partial-target), probe=ri.maximum(probe-target))
            if fields:
                from .mp2_london_magnetizability import differentiate, london
                finite = london(mf, ri.PAIR, x['frozen'])
                for step in (.006, .003):
                    _, v, y = differentiate(finite, step)
                    for key, obs in (('scf', y[0]), ('corr', y[1]+y[2])):
                        value = np.einsum('vi,ij,vj->v', v, x[key], v)
                        row[f'{key}_{step}'] = ri.maximum(value-obs)
            result[label+'-'+method] = row
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path)
    cli.add_argument('--folder', type=Path)
    cli.add_argument('--save', type=Path)
    cli.add_argument('--workers', type=int, default=1)
    cli.add_argument('--gpu', action='store_true')
    cli.add_argument('--fields', action='store_true')
    cli.add_argument('--labels', nargs='+', choices=GEOMETRIES, default=list(GEOMETRIES))
    args = cli.parse_args()
    if (args.run or args.save) and not args.folder:
        cli.error('--folder is required with --run or --save')
    if args.run:
        base.generate(args.folder, args.run, args.workers, cases=inputs)
    records = base.extract(args.folder, cases=inputs) if args.folder else json.loads(DATA.read_text())
    errors = compare(records, labels=args.labels, gpu=args.gpu, fields=args.fields)
    if args.save:
        args.save.write_text(json.dumps(records, separators=(',', ':'), allow_nan=False)
                             .replace('},', '},\n')+'\n')
    print(json.dumps(errors, indent=2, allow_nan=False))
