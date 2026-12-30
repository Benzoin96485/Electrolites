"""Tests of ORCA 7.0.0 double-hybrid conventions, separate from the property code.

    python -m benchmarks.mp2_magnetic_diagnostics
    python -m benchmarks.mp2_magnetic_diagnostics h2co-b2plyp nh2-rsxqidh --grid 120 770

The artificial removal of one contribution is solely a diagnostic.
"""
import argparse
import json
from unittest.mock import patch

import numpy as np
from pyscf.data import nist

from benchmarks.mp2_magnetic import DH_DATA, _largest, reference
from electrolites import epr_response as epr, mp2_magnetic as mag, nmr
from electrolites._london_tau import LondonTau


def shielding(name, ref, grid):
    """Isolate the explicit London derivative of the XC response potential."""
    mf, opts = reference(name, grid=grid, ref=ref)
    r = mag.shielding(mf, **opts)
    with patch.object(LondonTau, 'kernel', return_value=0.):
        zero = mag.shielding(mf, **opts)
    t = r['total']-zero['total']
    raw = np.asarray(ref['mp2']['total'])
    scf = np.asarray(ref['scf']['total'])
    error = r['total']-raw
    correction = r['corr']-(raw-scf)
    metrics = dict(scf=_largest(scf, r['scf']), xc=_largest(t, 0.),
                   full=_largest(error, 0.), half=_largest(error, .5*t),
                   none=_largest(error, t),
                   corr_full=_largest(correction, 0.), corr_half=_largest(correction, .5*t),
                   projection=float(np.vdot(error, t)/np.vdot(t, t)))
    if mf._numint._xc_type(mf.xc) == 'MGGA':
        # With the basis held fixed only the orbital-current part remains.
        kernel = LondonTau.kernel

        def fixed(self, dm, d1, london):
            return kernel(self, dm, d1, False)

        with patch.object(LondonTau, 'kernel', fixed):
            orbital = mag.shielding(mf, **opts)['total']-zero['total']
        metrics['orbital_current'] = _largest(orbital, 0.)
        metrics['half_minus_current'] = _largest(error, .5*t+orbital)
        metrics['corr_half_minus_current'] = _largest(correction, .5*t+orbital)
    print(name, metrics, flush=True)
    return dict(orca=raw, scf_orca=scf, full=r['total'], half=r['total']-.5*t,
                none=zero['total'], half_error=error-.5*t)


def hyperfine(name, ref, grid):
    """Swap nuclear PSO and electronic SOMF as perturbations of the same energy."""
    mf, opts = reference(name, grid=grid, ref=ref)
    st, rsh, fitted, r2 = mag._prepare(mf, opts, 1e-10, 80, spin=True)
    dm = sum(mag._density(st, r2))
    mol, spin = st.mol, .5*st.mol.spin
    atoms, _, gn = epr._nuclei(mol, None, None)
    z = .5*epr._spin_orbit(mf, dm.sum(0), dm[0]-dm[1], 'exact')
    pso = np.concatenate([nmr._pso(mol, mol.atom_coord(k)) for k in atoms])
    _, d, _ = mag._imaginary(st, rsh, r2, fitted, z)
    a = epr.orbital_hyperfine(mol, atoms, d.sum(0), spin, gn)
    _, reverse, _ = mag._imaginary(st, rsh, r2, fitted, np.stack([pso, pso]))
    b = np.einsum('sxij,syij->yx', z, reverse).reshape(-1, 3, 3).swapaxes(1, 2)
    b *= epr._hyperfine_unit(nist.G_ELECTRON, spin)*gn[:, None, None]

    def compare(tensors, method):
        errors = []
        for t, target in zip(tensors, ref[method]['hfc'], strict=True):
            o = np.asarray(target['axes'])
            errors.append(np.diag(o.T @ t @ o)-target['A(ORB)'])
        return _largest(errors, 0.)

    bare = epr.hyperfine_soc(mf, conv_tol=1e-10)
    result = dict(scf=compare(bare.A, 'scf'), relaxed=compare(a, 'mp2'),
                  reverse=compare(b, 'mp2'), reciprocity=_largest(a, b))
    print(name, result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', nargs='*')
    parser.add_argument('--grid', nargs=2, type=int, default=(60, 302))
    args = parser.parse_args()
    data = json.loads(DH_DATA.read_text())
    for name in args.cases or ['h2co-b2plyp', 'h2co-pbe0dh', 'h2co-wb2plyp',
                               'h2co-rsxqidh', 'h2co-pr2scan50', 'nh2-rsxqidh']:
        if name.startswith('nh2-'):
            hyperfine(name, data[name], tuple(args.grid))
        if name+'-shift' in data:
            x, y = (shielding(i, data[i], tuple(args.grid)) for i in (name, name+'-shift'))
            print(name, 'translation', {k: _largest(x[k], y[k]) for k in x}, flush=True)


if __name__ == '__main__':
    main()
