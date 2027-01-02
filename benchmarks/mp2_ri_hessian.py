"""Independent derivatives of MP2 energies and nuclear gradients."""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
from pyscf import mp
from pyscf.mp.dfmp2_native import SCSDFRMP2

from electrolites import mp2_hessian

from . import mp2_ri_gradient_orca as grad
from . import mp2_ri_raman_orca as raman
from .mp2_density_motion import _weights
from .mp2_ri_motion import PAIR, direction, maximum, molecule, solve


DATA = Path(__file__).with_name('data')/'mp2_ri_hessian_orca7.json'
wide_inputs = partial(grad.inputs, steps=(-16, -8, 8, 16), fields=(0,))


def check(model, label='water', frozen=1, *, step=.003, gpu=False):
    """Reoptimize the SCF at a set of displaced geometries.

    Compare the Hessian applied to an oblique direction with differences
    of gradients. Also take first and second differences of energies
    from a separate MP2 implementation without using gradient data.
    """
    method, auxbasis, os, ss = raman.MODELS[model]
    opts = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    m = molecule(label)
    v = direction(m)
    mf = solve(m, method=method)
    a = mp2_hessian.kernel(mf.to_gpu() if gpu else mf, **opts)
    energies, gradients = [], []
    for k in range(-2, 3):
        mol = m.set_geom_(m.atom_coords()+k*step*v, unit='Bohr', inplace=False)
        y = solve(mol, method=method, seed=mf.make_rdm1()) if k else mf
        if auxbasis is None:
            pt = mp.MP2(y, frozen=frozen).run()
            corr = os*pt.e_corr_os+ss*pt.e_corr_ss
        else:
            with SCSDFRMP2(y, ps=os, pt=ss, auxbasis=auxbasis, frozen=frozen) as pt:
                corr = pt.kernel()
        energies.append(y.e_tot+corr)
        gradients.append(mp2_hessian.gradient(y, **opts))

    shifted = np.array(energies)-energies[2]
    g = _weights(2, 1) @ shifted/step
    h = _weights(2, 2) @ shifted/step**2
    dg = np.einsum('k,kix->ix', _weights(2, 1), gradients)/step
    d = np.einsum('ijxy,jy->ix', a['hessian'], v)
    return dict(model=model, label=label, frozen=frozen, step=step, gpu=gpu,
                energy=float(abs(mf.e_tot+a['e_corr']-energies[2])),
                gradient=float(abs(g-np.sum(a['gradient']*v))),
                curvature=float(abs(h-np.sum(d*v))), derivative=maximum(d-dg),
                translation=maximum(a['hessian'].sum(axis=1)),
                asymmetry=a['hessian_asymmetry'], residual=a['response_residual'])


def _native(rows, a, v, step):
    en = np.array([x['energy'] for x in rows])
    g = np.array([x['gradient'] for x in rows])
    dg = _weights(2, 1) @ (g-g[2])/step
    curvature = _weights(2, 2) @ (en-en[2])/step**2
    hv = np.einsum('ijxy,jy->ix', a['hessian'], v)
    return dict(analytic=float(np.sum(hv*v)), numerical=float(curvature),
                energy=float(abs(curvature-np.sum(hv*v))),
                gradient=maximum(dg-hv.ravel()), step=step)


def motion(model, gpu=False):
    """Displacements in the 558-job field archive along a random direction."""
    method, auxbasis, os, ss = raman.MODELS[model]
    m, frozen, v = raman.study.system(raman.CASE)
    records = json.loads(raman.DATA.read_text())[model]
    expected = dict(raman.inputs(model))
    rows = []
    for k in (-4, -2, 0, 2, 4):
        name = f'motion{k}' if k else 'zero'
        if records[name]['input'] != expected[name]:
            raise ValueError('changed native input')
        rows.append(records[name])
    mf = solve(m, method=method)
    opts = dict(frozen=frozen, auxbasis=auxbasis, c_os=os, c_ss=ss)
    a = mp2_hessian.kernel(mf.to_gpu() if gpu else mf, **opts)
    item = _native(rows, a, v, 2*raman.study.H['motion'])
    return dict(model=model, gpu=gpu, **item)


def oxygen(model, gpu=False):
    """O z displacements with two step sizes from the backend comparison."""
    method, frozen, os, ss, _ = grad.MODELS[model]
    m, _, _ = grad.study.system('water_fc')
    v = np.zeros((m.natm, 3))
    v[0, 2] = 1.
    records = json.loads(grad.DATA.read_text())[model]
    records.update(json.loads(DATA.read_text())[model])
    expected = dict(grad.inputs(model))
    expected.update(wide_inputs(model))
    mf = solve(m, method=method)
    x = mf.to_gpu() if gpu else mf
    opts = dict(frozen=frozen, auxbasis=PAIR, c_os=os, c_ss=ss)
    a = mp2_hessian.kernel(x, **opts)
    # Compare with a finite derivative of the diagnostic gradient using
    # an exact bare K derivative on a fitted JK reference.
    def probe(i):
        mol = m.set_geom_(m.atom_coords()+i*grad.H*v, unit='Bohr', inplace=False)
        y = solve(mol, method=method, seed=mf.make_rdm1())
        return grad.gradient(y, np.zeros(3), frozen, os, ss, grad._BareExactK)

    result = []
    for scale in (1, 2, 4, 8):
        rows = []
        for k in range(-2, 3):
            name = f'f0-{k*scale}'
            if records[name]['input'] != expected[name]:
                raise ValueError('changed native input')
            rows.append(records[name])
        item = dict(model=model, gpu=gpu, **_native(rows, a, v, scale*grad.H))
        if method == 'jk' and model != 'dedicated' and scale == 2:
            diff = np.array([probe(k*scale)-rows[k+2]['gradient'] for k in range(-2, 3)])
            item['probe'] = maximum(_weights(2, 1) @ diff/(scale*grad.H))
        result.append(item)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=raman.MODELS, default='scs')
    p.add_argument('--label', default='water')
    p.add_argument('--frozen', type=int, default=1)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--native', action='store_true')
    p.add_argument('--folder', type=Path)
    p.add_argument('--run', type=Path)
    p.add_argument('--save', type=Path)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    if args.run or args.folder or args.save:
        if not args.folder or not args.save:
            p.error('specify a scratch --folder and --save for the additional displacements')
        data = grad.runs(args.folder, args.run, args.workers, generate=wide_inputs)
        args.save.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')
    elif args.native:
        for method in raman.MODELS:
            print(json.dumps(motion(method, args.gpu), allow_nan=False), flush=True)
        for method in grad.MODELS:
            for result in oxygen(method, args.gpu):
                print(json.dumps(result, allow_nan=False), flush=True)
    else:
        result = check(args.model, args.label, args.frozen, gpu=args.gpu)
        print(json.dumps(result, allow_nan=False))
