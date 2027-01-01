"""Check CVS-EE curvature tensors without using the transport rotations.

python -m benchmarks.adc_cvs_quadratic --bend [--gpu]
python -m benchmarks.adc_cvs_quadratic --adcc [--gpu]
python -m benchmarks.adc_cvs_quadratic --split [--gpu]
python -m benchmarks.adc_cvs_quadratic --crossing [--gpu]
python -m benchmarks.adc_cvs_quadratic --isolated [--gpu]
"""
import argparse
from itertools import product
import json

import numpy as np
from numpy.testing import assert_allclose

from . import adc_cvs_vibration as cv, adc_df, radc_cvs, radc_grad, uadc_grad, uadc_xas
from .triplet_grad import _polish


def axes():
    directions = np.zeros((2, 3, 3))
    directions[0, 2, 0] = directions[1, 2, 1] = 1.
    return directions


def _moved(mol, displacement):
    return mol.set_geom_(mol.atom_coords()+displacement, unit='Bohr', inplace=False)


def _max(values):
    return float(np.max(np.abs(values)))


def _external(mol, name, fit, adcc):
    """Two HCN poles in a single K shell with the other 1s frozen."""
    mf = radc_grad.reference(mol)[0]
    _polish(mf)
    eri = adc_df.ao_fit(mol) if fit else None
    hole = int(name == 'carbon')
    if adcc:
        # Supply actual indices in the original orbital ordering.
        state = radc_cvs.external_states(mf, core=[hole], frozen=[1-hole], nroots=4,
                                         residual_min_norm=1.e-13, eri=eri)
        mp = state.ground_state
        base = mf.e_tot-.25*mp.reference_state.oovv.dot(mp.t2oo)
        omega = state.excitation_energy
        mu = np.asarray(state.transition_dipole_moment)
    else:
        state = uadc_xas.determinants(mf.to_uhf(), ((hole,),)*2, frozen=((1-hole,),)*2,
                                      nroots=4, ao_eri=eri, spin_basis=radc_cvs._highest_weight,
                                      correlate_core=False, include_double_core=False)
        base, omega, mu = mf.e_tot+state.mp2, state.energy, -state.mu
    assert omega[2]-omega[1] > 1.e-3
    return base, omega[:2], mu[:2]


def _second(function, step):
    """Symmetric sixth-order second derivative, including the central value."""
    center = function(0.)
    result = np.zeros_like(center)
    for i, c in enumerate((1.5, -.15, 1./90.), start=1):
        for sign in (-1, 1):
            result += c*(function(i*sign*step)-center)
    return result/step**2


def _centroid(q):
    trace = np.trace(q.quadratic, axis1=-2, axis2=-1)/len(q.excitation)
    slope = np.trace(q.linear, axis1=-2, axis2=-1)/len(q.excitation)
    results = dict(slope=_max(q.centroid_gradient-q.reference_linear-slope))
    if q.centroid_hessian is not None:
        results.update(centroid=_max(q.centroid_hessian-q.reference_quadratic-trace),
                       reference=_max(q.reference_hessian-q.reference_quadratic))
    return results


def bend(name, *, basis='sto-3g', fit=False, adcc=False, gpu=False):
    """Read all curvatures from a laboratory-frame polarization tensor."""
    mol = cv.linear()
    mol.basis = basis
    mol.build(False, False)
    directions = axes()
    s = cv.scanner(mol, name, nstates=2, nroots=4, fit=fit, gpu=gpu)
    q = s.quadratic(directions, step=.008, order=4, gradient_check=not gpu)
    p = q.point
    mu = p.transition_dipole
    norm = np.sum(mu**2)/2.
    assert_allclose(mu @ mu.T, np.eye(2)*norm, atol=1.e-9, rtol=0.)
    base, omega, moments = _external(mol, name, fit, adcc)
    assert_allclose(moments.T @ moments, mu.T @ mu, atol=1.e-8, rtol=0.)
    assert_allclose(base, p.response.reference_energy, atol=1.e-8, rtol=0.)
    assert_allclose(q.excitation, np.eye(2)*omega.mean(), atol=1.e-8, rtol=0.)
    assert _max(q.linear) < 1.e-7
    errors = _centroid(q)
    errors.update(tensor=0., excitation=0., total=0., polarization=0., degeneracy=0.)
    # At a linear center the pair is degenerate and the first bending
    # derivative vanishes. The second derivative of this shifted tensor
    # is thus solely the curvature matrix between the central moments.
    def observable(t):
        r, w, m = (base, omega, moments) if t == 0. else _external(
            _moved(mol, t*axis), name, fit, adcc)
        return np.r_[r, (m.T @ ((w-omega.mean())[:, None]*m)).ravel()/norm]

    first, lab = None, []
    for v in (np.array([1., 0.]), np.array([0., 1.]), np.array([.6, .8])):
        axis = np.einsum('i,iat->at', v, directions)
        ref = _second(observable, .009)
        tensor = ref[1:].reshape(3, 3)
        lab.append(tensor)
        exact = np.linalg.eigvalsh(tensor[:2, :2])
        b = np.einsum('i,j,ijab->ab', v, v, q.quadratic)
        errors['tensor'] = max(errors['tensor'], _max(mu.T @ b @ mu/norm-tensor))
        relative = q.branches(v, relative=True)
        total = q.branches(v)
        errors['excitation'] = max(errors['excitation'], _max(relative.curvatures-exact))
        errors['total'] = max(errors['total'], _max(total.curvatures-ref[0]-exact))
        # Parallel and perpendicular polarizations identify the branches.
        projections = np.square((relative.vectors.T @ mu[:, :2]) @ v)/norm
        errors['polarization'] = max(errors['polarization'], _max(projections-[1., 0.]))
        if first is None:
            first = relative.curvatures
        errors['degeneracy'] = max(errors['degeneracy'], _max(first-relative.curvatures))
    cross = (lab[2]-.36*lab[0]-.64*lab[1])/.96
    mixed = mu.T @ q.quadratic[0, 1] @ mu/norm
    errors['mixed'] = _max(mixed-cross)
    assert max(errors.values()) < 5.e-7, errors
    return dict(name=name, basis=basis, fit=fit, adcc=adcc, gpu=gpu,
                energy=float(omega.mean()), curvature=first.tolist(),
                total_curvature=q.branches([1., 0.]).curvatures.tolist(),
                xy=float(mixed[0, 1]), min_overlap=min(x.overlap for x in q.samples),
                **errors)


def split(name, *, gpu=False):
    """Bending perpendicular to the plane of a previously split HCN pair."""
    d = axes()
    mol = _moved(cv.linear(), .08*d[0])
    s = cv.scanner(mol, name, nstates=2, nroots=4, gpu=gpu)
    q = s.quadratic(d[1], step=.006, order=4, gradient_check=not gpu)
    base, omega, mu = _external(mol, name, False, False)
    assert np.diff(omega)[0] > 1.e-4
    assert_allclose(q.excitation, np.diag(omega), atol=1.e-9, rtol=0.)

    def normalize(m):
        return m/np.linalg.norm(m, axis=1)[:, None]

    def observed(t):
        if not t:
            return base+omega
        r, w, moments = _external(_moved(mol, t*d[1]), name, False, False)
        gram = abs(normalize(mu) @ normalize(moments).T)
        ids = gram.argmax(axis=1)
        assert len(set(ids)) == 2 and gram.max(axis=1).min() > .85
        return r+w[ids]

    exact = _second(observed, .008)
    result = q.branches([1.])
    diagonal = np.diag(q.quadratic[0, 0])+q.reference_quadratic[0, 0]
    errors = _centroid(q)
    errors['total'] = _max(result.curvatures-exact)
    assert max(errors.values()) < 5.e-7, errors
    assert _max(diagonal-exact) > .01
    return dict(name=name, gpu=gpu, separation=float(np.ptp(omega)),
                coupling=float(abs(q.linear[0, 0, 1])),
                diagonal=diagonal.tolist(), corrected=result.curvatures.tolist(),
                direct=exact.tolist(), **errors)


def _first(function, step):
    return sum(c*(function(k*step)-function(-k*step))
               for k, c in enumerate((.75, -.15, 1./60.), start=1))/step


def crossing(*, gpu=False):
    """An internal three-state crossing in LiH+ identified by polarization."""
    from pyscf import gto

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.17', charge=1, spin=1, basis='sto-3g', verbose=0)
    directions = np.zeros((2, 2, 3))
    directions[0, 1, 2] = directions[1, 1, 0] = 1.
    s = cv.scanner(mol, 'radical', index=2, nstates=3, nroots=6, gpu=gpu)
    q = s.quadratic(directions, step=.012, order=4, gradient_check=not gpu)
    collinear = q.branches([1., 0.], relative=True)
    transverse = q.branches([0., 1.], relative=True)
    labels = {}
    cache = {}

    def poles(t):
        if t not in cache:
            mf, _ = uadc_grad.reference(_moved(mol, t*directions[0]))
            _polish(mf)
            ref = uadc_xas.determinants(mf, ((0,), (0,)), nroots=7,
                                        correlate_core=False, include_double_core=False)
            # Assign the axial line by its transition moment, without
            # using the position of the crossing in the reference data.
            ids = np.arange(2, 5)
            intensity = ref.mu[ids]**2
            z = intensity[:, 2]/intensity.sum(axis=1)
            assert sum(z > .99) == 1 and sum(z < .01) == 2
            axial = int(ids[np.argmax(z)])
            labels[t] = axial
            cache[t] = ref.energy[np.r_[ids[z < .01], axial]]
        return cache[t]

    errors = _centroid(q)
    errors['energy'] = _max(collinear.energies-poles(0.))
    errors['axial'] = _max(collinear.slopes-_first(poles, .01))
    errors['curvature'] = _max(collinear.curvatures-_second(poles, .01))
    length = np.linalg.norm(mol.atom_coords()[1]-mol.atom_coords()[0])
    errors['rotation'] = _max(transverse.curvatures-collinear.slopes/length)
    assert max(errors.values()) < 5.e-7, errors
    assert labels[0.] == 4 and labels[.01] == 2
    assert all(r.indices == (2, 3, 4) for r in q.samples)
    return dict(name='LiH+', gpu=gpu, start=labels[0.], end=labels[.01],
                slopes=collinear.slopes.tolist(), curvatures=collinear.curvatures.tolist(),
                min_overlap=min(x.overlap for x in q.samples), **errors)


def isolated(name, *, corr=False, both=False, fit=False, jk=False, gpu=False):
    """Energy and moment slopes and curvatures for a single tracked root."""
    mol = (uadc_grad.radical() if name in ('radical', 'unequal', 'offset')
           else radc_grad.water())
    settings = dict(name=name, corr=corr, both=both, fit=fit, jk=jk,
                    reference='all-active' if both else 'solver')
    s = cv.scanner(mol, gpu=gpu, **settings)
    d = np.random.default_rng(281).normal(size=(3, 3))
    d /= np.linalg.norm(d)
    q = s.quadratic(d, step=.005, order=4, gradient_check=not gpu)
    cache = {}

    def observable(t):
        if t not in cache:
            energy, mu, _ = cv._reference(_moved(mol, t*d), (0,), **settings)
            sign = 1. if mu @ q.point.transition_dipole >= 0. else -1.
            cache[t] = np.r_[energy, sign*mu]
        return cache[t]

    first = _first(observable, .006)
    second = _second(observable, .006)
    errors = _centroid(q)
    branch = q.branches([1.])
    errors['gradient'] = _max(branch.slopes-first[0])
    errors['curvature'] = _max(branch.curvatures-second[0])
    errors['moment'] = _max(q.transition_linear[0, 0]-first[2:])
    errors['excitation'] = _max(q.quadratic[0, 0, 0, 0]-(second[0]-second[1]))
    assert max(errors.values()) < 5.e-7, errors
    setting = settings.pop('reference')
    return dict(gpu=gpu, surface=setting, **settings, **errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ('bend', 'adcc', 'split', 'crossing', 'isolated'):
        modes.add_argument('--'+name, action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    if args.crossing:
        print(json.dumps(crossing(gpu=args.gpu)), flush=True)
    elif args.split:
        for name in ('nitrogen', 'carbon'):
            print(json.dumps(split(name, gpu=args.gpu)), flush=True)
    elif args.isolated:
        for name in ('water', 'triplet', 'radical', 'selected', 'unequal', 'offset'):
            for corr, both in product((False, True), repeat=2):
                print(json.dumps(isolated(name, corr=corr, both=both, fit=both,
                                           jk=not corr, gpu=args.gpu)), flush=True)
    else:
        for name, fit in product(('nitrogen', 'carbon'), (False, True)):
            print(json.dumps(bend(name, basis='cc-pvdz' if args.adcc else 'sto-3g',
                                  fit=fit, adcc=args.adcc, gpu=args.gpu)), flush=True)


if __name__ == '__main__':
    main()
