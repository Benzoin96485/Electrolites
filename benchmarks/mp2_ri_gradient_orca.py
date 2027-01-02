"""Exchange-derivative diagnostic for the RI-MP2 RIJK route in ORCA 7.0.0."""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from pyscf import scf

from electrolites._mp2_cubic import Cubic
from electrolites._mp2_raman import Static
from electrolites._mp2_ri_response import Interactions
from electrolites._nuclear_response import _origin

from . import mp2_density_motion_orca as study
from . import mp2_ri_motion_orca as ri
from . import mp2_scaled_motion_orca as scaled
from .mp2_density_motion import _weights
from .spinor_raman import maximum

DATA = Path(__file__).with_name('data')/'mp2_ri_gradient_orca7.json'
# Reference, frozen count, OS, SS, dedicated backend
MODELS = {
    'exact': ('exact', 1, 1., 1., False),
    'j': ('j', 1, 1., 1., False),
    'jk': ('jk', 1, 1., 1., False),
    'scs': ('jk', 1, 1.2, 1/3, False),
    'all': ('jk', 0, 1., 1., False),
    'dedicated': ('jk', 1, 1., 1., True),
}
H = .001
STEPS = (-4, -2, -1, 0, 1, 2, 4)


def inputs(model, *, steps=STEPS, fields=(0, 2)):
    method, frozen, os, ss, dedicated = MODELS[model]
    key = 'water_fc' if frozen else 'water'
    for k in fields:
        kind = 'field' if k else 'base'
        if (os, ss) == (1., 1.):
            m, deck = ri.geometry(key, kind, k, method=method, study=study)
        else:
            m, deck = scaled.geometry(key, kind, k, method=model, study=study)
        deck = deck.replace(' SP ', ' EnGrad ')
        if dedicated:
            deck = deck.replace('RI-MP2 RIJK', 'RIJK-MP2')
        def oxygen(z):
            return 'O '+' '.join(f'{x:.14f}' for x in m.atom_coord(0)+[0., 0., z])
        if deck.count(oxygen(0.)) != 1:
            raise ValueError('missing oxygen')
        for i in steps:
            yield f'f{k}-{i}', deck.replace(oxygen(0.), oxygen(i*H))


def runs(root, exe, workers, *, generate=inputs):
    def run(args):
        method, name, expected = args
        path = root/method/name
        inp = path/'calc.inp'
        out = path/'calc.out'
        if exe:
            path.mkdir(parents=True)
            inp.write_text(expected)
            with out.open('w') as stream:
                subprocess.run([str(exe.resolve()), inp.name], cwd=path, timeout=600,
                               check=True, stdout=stream, stderr=subprocess.STDOUT)
        text = out.read_text()
        if (inp.read_text() != expected or 'Program Version 7.0.0' not in text
                or 'ORCA TERMINATED NORMALLY' not in text):
            raise ValueError(f'incorrect ORCA run {path}')
        values = [float(x) for x in (path/'calc.engrad').read_text().splitlines()
                  if len(x.split()) == 1 and not x.startswith('#')]
        if len(values) != 11 or values[0] != 3 or not np.isfinite(values).all():
            raise ValueError(f'invalid gradient in {path}')
        return name, dict(input=expected, energy=values[1], gradient=values[2:])

    with ThreadPoolExecutor(workers) as pool:
        return {model: dict(pool.map(run, ((model, *item) for item in generate(model))))
                for model in MODELS}


class _BareExactK(Interactions):
    """For diagnosis only. Vary the explicit exchange derivative, holding JK fixed."""

    def __init__(self, mf, auxbasis, moving):
        super().__init__(mf, auxbasis, moving)
        if self.jk is None or self.exact:
            raise ValueError('exchange control requires a shared J/K fit')
        # Generate dK from the bare four-center integral. All other
        # occurrences of K, including the metric connection, remain fitted.
        self.exact = True
        self.channels = 3

    def build(self, c):
        g = super().build(c)
        g[1] = g[0]
        return g


def alternative(mf, **opts):
    """Field derivatives of the gradient with one deliberate inconsistency."""
    with _origin(mf.mol):
        fit = _BareExactK(mf, opts.pop('auxbasis'), True)
        a = Static(mf, hessian=False, nuclear=True, interactions=fit, **opts).kernel()
        b = Cubic(mf, hessian=False, nuclear=True, interactions=fit,
                  work_arrays=28, **opts).kernel()
    return a['derivative'], b['derivative']


def gradient(mf, field, frozen, os, ss, fit=Interactions, *, explicit=True):
    """Differentiate the energy including the explicit field on nuclei and AOs."""
    m = mf.mol
    with _origin(m):
        r = Static(mf, frozen, False, True, interactions=fit(mf, ri.PAIR, True), c_os=os, c_ss=ss)
        # The connection in dh already includes the field in get_hcore.
        # Add the bare derivative of the dipole integrals without doubling it.
        if explicit:
            f = np.einsum('x,xij->ij', field, r.dip)
            r.dh += np.einsum('x,rxij->rij', field, r.dv)+r.b.swapaxes(1, 2) @ f+f @ r.b
        g = -r._forces(r.full, r.gamma, [])+mf.nuc_grad_method().grad_nuc()
        if explicit:
            g -= m.atom_charges()[:, None]*field
    return g.ravel()


def compare(data, model):
    method, frozen, os, ss, dedicated = MODELS[model]
    decks = dict(inputs(model))
    if data.keys() != decks.keys():
        raise ValueError('unexpected scan')
    for name, row in data.items():
        if (row['input'] != decks[name] or np.shape(row['gradient']) != (9,)
                or not np.isfinite([row['energy'], *row['gradient']]).all()):
            raise ValueError('invalid record')
    m, _, _ = study.system('water_fc')
    results = []
    for k in (0, 2):
        field = k*study.H['field']*study.FIELD
        h = scf.hf.get_hcore(m)+np.einsum('x,xij->ij', field, m.intor('int1e_r', 3))
        mf = ri.solve(m, method=method, hcore=h)
        g = gradient(mf, field, frozen, os, ss)
        ref = data[f'f{k}-0']['gradient']
        row = dict(model=model, field=field.tolist(), analytic=g[2], native=ref[2],
                   difference=maximum(g-ref))
        if dedicated:
            probe = gradient(mf, field, frozen, os, ss, explicit=False)
            row.update(omit_explicit=probe[2], probe_difference=maximum(probe-ref))
        elif method == 'jk':
            probe = gradient(mf, field, frozen, os, ss, _BareExactK)
            row.update(bare_exact_k=probe[2], probe_difference=maximum(probe-ref))
        for step in (1, 2):
            values = [data[f'f{k}-{i*step}']['energy'] for i in range(-2, 3)]
            row[f'step{step}'] = _weights(2, 1) @ (np.asarray(values)-values[2])/(step*H)
        results.append(row)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path)
    p.add_argument('--run', type=Path)
    p.add_argument('--save', type=Path)
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    if (args.run or args.save) and not args.folder:
        p.error('specify a scratch --folder')
    if args.folder:
        records = runs(args.folder, args.run, args.workers)
        if args.save:
            args.save.write_text(json.dumps(records, indent=1, allow_nan=False)+'\n')
    else:
        records = json.loads(DATA.read_text())
    for model in MODELS:
        for entry in compare(records[model], model):
            print(json.dumps(entry, allow_nan=False), flush=True)
