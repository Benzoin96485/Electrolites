"""Diagnose finite-field EnGrad by holding *both* SCF densities fixed.

The subtraction here is a diagnostic. Use GFN.gradient() for forces.
"""
import argparse
import json

import numpy as np

from benchmarks import gfn_electric_orca as ref


def explicit(mf):
    """Explicit field derivative, including motion of both AO centres."""
    f = np.asarray(mf.field)
    basis = mf.basis
    d = mf.make_rdm1(spin_resolved=False)
    z = np.bincount(basis.atom, weights=basis.refs, minlength=len(mf.z))
    # The moment integrals use a local origin. Keep it fixed when taking
    # derivatives, and include the corresponding constant times dS.
    offset = f @ (basis.center - np.asarray(mf._field_options()[1]))
    ao = basis.pullback([offset*d, f[:, None, None]*d])
    return ao - z[:, None]*f


def omit_operator(mf):
    """Independent evaluation of the same stationary Lagrangian minus V(F)."""
    from electrolites.gfn import Model
    model = Model(mf.basis, mf.z, mf.xyz, mf.gfn, mf._parameters, mf.device,
                  spin_polarized=mf.spin_polarized, solvent=mf.solvent,
                  state=mf.state, model=mf.model, pressure=mf.with_pressure,
                  medium=mf.with_solvent, deriv=True)
    return model.gradient(mf._dm, mf._weighted)


def _branch_seed(mf, start):
    """A signed Newton predictor for CuH+. This follows stationary points.

    Do not apply the minimum-search curvature filter. One fine-grid point
    has two small *negative* directions. Verify the prediction afterwards
    by reconverging the original SCF equations at full tolerance.
    """
    from copy import copy
    from electrolites.gfn_stability import _Curvature
    trial = copy(mf)
    trial.conv_tol = 1.e-8
    trial.run(start)
    op = _Curvature(trial, 1.e-12)
    values, vectors = op.eigenpairs(op.n, 'dense', 1.e-9, 1)
    if min(abs(values)) <= 1.e-8:
        raise RuntimeError('singular branch predictor')
    m = trial._model
    delta = m.fock(m.populations(trial._dm))-trial._fock
    rhs = trial._numpy(op.pack_ao(delta))
    step = vectors.T@((vectors@rhs)/values)
    change = trial._numpy(op.to_ao(op.unpack(m.value(step))))
    if abs(change).max() >= .1:
        raise RuntimeError('large correction, reduce the field step')
    return trial.make_rdm1()-change


def evaluate(data, key, device='cpu', steps=None):
    """Compare full, zero-field, monopole-only and omitted-operator hypotheses."""
    from electrolites.gfn import GFN
    s = ref.SERIES[key]
    mol = ref.pv.molecule(s.geometry)
    opts = dict(device=device, field_origin=np.array(s.origin)/ref.gf.BOHR,
                **s.base.settings())
    mf = GFN(mol, s.base.gfn, **opts).run()
    zero = mf.gradient()
    soft = s.name == 'cuhp'
    if soft:
        response = mf.electric_response()
        opts['max_cycle'] = 1200
    if steps is None:
        steps = ref.STEPS+(['lab'] if s.geometry[0] else [])
    for step in steps:
        field = s.field(step)
        settings = dict(opts, field_origin=(0., 0., 0.)) if step == 'lab' else opts
        dm0 = None
        if soft:
            dm0 = mf.make_rdm1()+np.tensordot(field, response.d_density, axes=1)
        calc = GFN(mol, s.base.gfn, field=field, **settings)
        calc.run(_branch_seed(calc, dm0) if soft else dm0)
        name = key+'/'+step
        row = data['rows'][name]
        native = np.array(row['gradient'])
        full = calc.gradient()
        residual = full-explicit(calc)
        target = -mol.charge*field
        out = dict(name=name, charge=mol.charge, field=field.tolist(),
                   energy=calc.e_tot-row['energy'], residual=calc.residual,
                   max_full=abs(full-native).max(), max_zero=abs(zero-native).max(),
                   max_monopole=abs(full+calc.charges[:, None]*field-native).max(),
                   max_omit=abs(residual-native).max(),
                   crosscheck=abs(residual-omit_operator(calc)).max(),
                   sum_full=abs(full.sum(0)-target).max(),
                   sum_native=abs(native.sum(0)).max(),
                   sum_omit=abs(residual.sum(0)).max())
        if soft:
            modes = calc.stability(3, method='dense')
            out['curvature'] = modes.eigenvalues.tolist()
            if not modes.stable:
                # Verify the sign with finite, number-conserving orbital
                # changes. This is an energy decrease, not a new minimum.
                out['trial'] = min(modes.trial(sign*np.sqrt(calc._kt)/2**i).energy
                                   for sign in (-1, 1) for i in range(13))-calc.e_tot
        if step == 'y+1' and key in ref.SCANS:
            out.update(scan=ref.geometry_derivative(data, key),
                       full=full[0, 1], native=native[0, 1], omit=residual[0, 1])
        yield out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shard', type=int, nargs=2, default=(0, 1), metavar=('INDEX', 'COUNT'))
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    p.add_argument('--scans', action='store_true', help='only displaced-energy controls')
    args = p.parse_args()
    i, n = args.shard
    if not 0 <= i < n:
        p.error('expected 0 <= INDEX < COUNT')
    data = ref.read()
    keys = ref.SCANS if args.scans else list(ref.SERIES)
    for key in keys[i::n]:
        for row in evaluate(data, key, args.device, ['y+1'] if args.scans else None):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
