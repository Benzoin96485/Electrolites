"""Locate the NH2 grid dependence of the contracted Skala XC third derivative.

Run skala_mixed_check --device cpu first, and use the resulting scratch
directory as --cache.  Only the reference density and the three field
directions enter this diagnostic.
"""
import argparse
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from pyscf import gto

from benchmarks.skala_check import MOLECULES
from electrolites import _skala, skala


def _projections(mf, base, tangent, step, order):
    """Contract along a linear feature displacement, retaining the last point index."""
    import torch

    u = tuple((value+step*tangent[key]).detach().requires_grad_() for key, value in base.items()
              if key in tangent)
    keys = [k for k in base if k in tangent]
    v = tuple(tangent[key] for key in keys)
    inputs = {**base, **dict(zip(keys, u))}
    energy = mf._model.get_exc(inputs)
    g = torch.autograd.grad(energy, u, create_graph=True)
    projections = []
    for n in range(2, order+1):
        g = torch.autograd.grad(g, u, grad_outputs=v, create_graph=n < order)
        row = sum((a*b).reshape(-1, mf.grids.size).sum(0).detach() for a, b in zip(g, v))
        projections.append(row.cpu().numpy())
    return projections


def _scan(mf, base, tangent, index=None, freeze=()):
    """Compare the third contraction to central differences of the second."""
    direction = {name: x.clone() for name, x in tangent.items()}
    for name in freeze:
        direction[name][..., index] = 0.
    second, third = _projections(mf, base, direction, 0., 3)
    samples = []
    for h in ((.001,) if freeze else (.001, .00025, .0000625, .000015625, .00000390625)):
        pair = np.asarray([_projections(mf, base, direction, sign*h, 2)[0] for sign in (-1, 1)])
        if index is None:
            index = int(np.argmax(abs((pair[1]-pair[0])/(2*h)-third)))
        samples.append(dict(step=h, total=pair.sum(1).tolist(), point=pair[:, index].tolist()))
    return dict(frozen=list(freeze), index=index, hessian=float(second.sum()),
                third=float(third.sum()), third_point=float(third[index]), samples=samples)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    opts = parser.parse_args()
    name, atom, spin = next(case for case in MOLECULES if case[0] == 'amidogen')
    mol = gto.M(atom=atom, basis='def2-svp', spin=spin, verbose=0)
    mf = skala.ks(mol, opts.checkpoint, device='cpu', level=1)
    mf._check_grid()
    with np.load(opts.cache/f'{name}.npz', allow_pickle=False) as f:
        dm, dp = f['dm'], f['dp']
    if dm.shape != (2, mol.nao, mol.nao) or dp.shape != (2, 3, mol.nao, mol.nao):
        raise ValueError('the cached level 1 CPU response has the wrong number of orbitals')
    axis = np.array([2., -2., 1.])/3
    shift = np.einsum('sxij,x->sij', dp, axis)
    base = _skala._features(mol, mf.grids, torch.tensor(dm, device=mf.device), mf.device, mf.block_size)
    tangent = _skala._density_features(mol, mf.grids, torch.tensor(shift, device=mf.device), mf.device, mf.block_size)
    scan = _scan(mf, base, tangent)
    index = scan['index']
    data = dict(versions={k: version(k) for k in ('torch', 'pyscf')}, axis=axis.tolist(),
                level=1, ngrid=int(mf.grids.size), xyz_bohr=mf.grids.coords[index].tolist(),
                weight=float(mf.grids.weights[index]),
                base={k: base[k][..., index].tolist() for k in tangent},
                tangent={k: tangent[k][..., index].tolist() for k in tangent}, cases=[scan])
    for freeze in (('grad',), ('density', 'kin'), ('density', 'grad', 'kin')):
        data['cases'].append(_scan(mf, base, tangent, index, freeze))
    for row in data['cases']:
        print(row, flush=True)
    opts.out.write_text(json.dumps(data, allow_nan=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
