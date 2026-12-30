"""Reoptimized first and second energy differences for pressure-TD Hessians.

python -m benchmarks.pressure_td_hessian water_rhf_pv --full --fd all --energy
python -m benchmarks.pressure_td_hessian nh2_uhf --solvent opt --fd direction --gpu
"""
import argparse
from contextlib import nullcontext
import json
from time import perf_counter

import numpy as np

from electrolites import pressure, pressure_td, pressure_td_hessian as hess
from electrolites._population import host
from electrolites.xc_threshold import density_threshold
from .pressure_td import CASES, match, solve


def _full_hessian(data):
    """Common row order: nuclei, dipole fields, then pressure/dielectric parameters."""
    p = data['parameters']
    n = data['gradient'].size
    h = data['hessian'].transpose(0, 2, 1, 3).reshape(n, n)
    r = -data['dipole_derivative'].reshape(n, 3)
    v = p['geometry'].reshape(len(p['names']), n)
    return np.block([[h, r, v.T], [r.T, -data['dipole_dipole'], p['field'].T],
                     [v, p['field'], p['hessian']]])


def _lower(state):
    """The admissible interval of each pressure and dielectric constant."""
    p = state['pressure']
    eps = state.get('cpcm')
    gap = [p['gostshyp'], p['pv']]
    if eps:
        gap.append(eps['eps']-1.)
        if not eps['equilibrium']:
            gap.append(eps['transition_eps']-1.)
    return np.array(gap)


def _derivative(evaluate, zero, h, one_sided, *, second=False):
    """Return first-step, half-step and Richardson estimates, without per-axis tuning."""
    def difference(t):
        if not one_sided:
            p, m = evaluate(t), evaluate(-t)
            return ((p-zero)+(m-zero))/t**2 if second else (p-m)/(2*t)
        if not second:
            return (4*(evaluate(t)-zero)-(evaluate(2*t)-zero))/(2*t)
        return (-5*(evaluate(t)-zero)+4*(evaluate(2*t)-zero)-(evaluate(3*t)-zero))/t**2

    full = difference(h)
    half = difference(.5*h)
    return np.stack((full, half, (4.*half-full)/3.))


class Displacements:
    """A new pressure SCF and transition-overlap matched eigenpair at every displacement."""

    def __init__(self, name, opts, result, state, data):
        self.name, self.opts, self.result, self.state, self.data = name, opts, result, state, data
        self.n = n = result.mol.natm*3
        self.hess = _full_hessian(data)
        self.slacks = _lower(data)
        self.zero = np.zeros(len(self.hess))
        self.fd_steps = np.r_[np.full(n, 2.e-4), np.full(3, 4.e-4),
                              [.01, .01, .005, .001][:len(self.slacks)]]
        self.energy_steps = np.r_[np.full(n, .003), np.full(3, .004),
                                  [.1, .1, .05, .01][:len(self.slacks)]]
        self.overlaps, self.reorders = [], 0
        self.surface_counts = [self._counts(result)]

    @staticmethod
    def _counts(td):
        model = td._field.model
        area = model.surface['area']
        return len(area), len(model._active), int(np.count_nonzero(area >= pressure.AREA_WINDOW[1]))

    def displaced(self, x):
        n = self.n
        field = x[n:n+3]
        parameters = dict(zip(('dg', 'dv', 'ds', 'do'), x[n+3:]))
        params = dict(self.opts)
        for k, v in parameters.items():
            params[k] = params.get(k, 0.)+v
        other = solve(self.name, delta=x[:n].reshape(-1, 3), field=field if np.any(field) else None,
                      **params)
        k, overlap = match(self.result, self.state, other)
        if k >= len(other.e):
            raise ValueError('matched an unrequested root, increase nstates')
        self.surface_counts.append(self._counts(other))
        self.overlaps.append(overlap)
        self.reorders += int(k+1 != self.state)
        return other, k+1

    def energies(self, x):
        """Fresh SCF total and signed TD frequency, with the external nuclear term."""
        other, k = self.displaced(x)
        nuclei = other.mol.atom_charges() @ other.mol.atom_coords()
        ground = other._scf_energy-x[self.n:self.n+3] @ nuclei
        gap = float(other.e[k-1])
        return np.array([ground+gap, ground, gap])

    def gradients(self, x):
        """Use only the separate first-derivative driver. No CP-TD or fourth derivatives."""
        other, k = self.displaced(x)
        # The benchmark's static bias is an explicit AO potential at one
        # geometry. Do not use a nuclear gradient of that biased reference.
        nuclear = not np.any(x[self.n:self.n+3])
        d = pressure_td.analyze(other, k, gradient=nuclear)
        slopes = []
        for name in self.data['parameters']['names']:
            v = dict(gostshyp=0., pv=0.)
            v[name] = 1.
            slopes.append(pressure_td.slopes(d, **v))
        g = d['gradient'].ravel() if nuclear else np.zeros(self.n)
        mol = other.mol
        field = np.einsum('xij,ij->x', mol.intor_symmetric('int1e_r', comp=3), host(other._field.dm))
        ground = field-mol.atom_charges() @ mol.atom_coords()
        return np.r_[g, -d['dipole'], [s['total'] for s in slopes],
                     ground, [s['ground'] for s in slopes]]

    def fd(self, mode, scale=1.):
        """Differentiate gradients, permanent dipoles and independent slopes."""
        n, d = self.n, self.data
        p = d['parameters']
        target = np.vstack((self.hess,
                            np.hstack((-d['ground_dipole_derivative'].reshape(n, 3).T,
                                       -d['ground_dipole_dipole'], p['ground_field'].T)),
                            np.hstack((p['ground_geometry'].reshape(len(self.slacks), n),
                                       p['ground_field'], p['ground_hessian']))))
        zero = np.r_[d['gradient'].ravel(), -d['dipole'], p['gradient'], -d['ground_dipole'],
                     p['ground_gradient']]
        groups = [('R', range(n) if mode == 'all' else [4]),
                  ('F', range(n, n+3) if mode == 'all' else [n+2])]
        groups.extend((key, [n+3+j]) for j, key in enumerate(p['names']))
        rows = [slice(0, n), slice(n, n+3), slice(n+3, len(self.hess)),
                slice(len(self.hess), len(self.hess)+3), slice(len(self.hess)+3, None)]
        errors = {}
        for label, columns in groups:
            for i in columns:
                axis = np.eye(len(self.hess))[i]
                h = self.fd_steps[i]*scale
                edge = i >= n+3 and self.slacks[i-n-3] < h
                values = _derivative(lambda t: self.gradients(t*axis), zero, h, edge)
                diff = abs(values-target[:, i])
                for key, subset in zip(('geometry', 'field', 'parameters', 'ground_field',
                                        'ground_parameters'), rows):
                    if label == 'F' and key == 'geometry':
                        continue
                    tag = label+'_'+key
                    errors[tag] = np.maximum(errors.get(tag, 0.), diff[:, subset].max(axis=1)).tolist()
        return errors

    def energy(self):
        """Second differences from scalar energies only, including off-diagonal probes."""
        n, d = self.n, self.data
        scale = self.energy_steps
        names = d['parameters']['names']
        labels = ('R', 'F', *names)
        indexes = (4, n+2, *range(n+3, len(scale)))
        rows = np.eye(len(scale))
        zero = np.array([d['energy'], self.result._scf_energy, d['excitation']])
        # Every stencil is in physical units. Use a forward formula for
        # pure curvatures at a lower bound and avoid forbidden mixed probes.
        results = {}
        for i, left in zip(indexes, labels):
            edge = i >= n+3 and self.slacks[i-n-3] < scale[i]
            for j, right in zip(indexes, labels):
                if j < i:
                    continue
                if j == i:
                    values = _derivative(lambda t: self.energies(t*rows[i]), zero, scale[i], edge,
                                         second=True)
                else:
                    if edge or (j >= n+3 and self.slacks[j-n-3] < scale[j]):
                        continue
                    def cross(t):
                        a, b = t*scale[i], t*scale[j]
                        def line(y):
                            return self.energies(y*rows[i]+b*rows[j])-self.energies(y*rows[i]-b*rows[j])
                        return (line(a)-line(-a))/(4.*a*b)
                    full, half = cross(1.), cross(.5)
                    values = np.stack((full, half, (4.*half-full)/3.))
                ref = [self.hess[i, j]]
                if i >= n+3:
                    for part in ('ground', 'excitation'):
                        ref.append(d['parameters'][part+'_hessian'][i-n-3, j-n-3])
                results[left+'_'+right] = (values[:, :len(ref)]-ref).tolist()
        return results

    def combined(self, step):
        """Simultaneous changes to all channels, checked by direct energies."""
        n = self.n
        geometry = np.random.default_rng(6107).normal(size=n)
        geometry /= np.linalg.norm(geometry)
        field = np.array([.12, -.18, .27])
        rates = np.array([20., 11., 4., 1.][:len(self.slacks)])
        direction = np.r_[geometry, field, rates]
        edge = bool(np.any(self.slacks < step*rates))
        curvature = float(direction @ self.hess @ direction)
        zero = self.data['energy']
        values = _derivative(lambda t: self.energies(t*direction)[0], zero, step, edge, second=True)
        return dict(step=step, curvature=curvature, one_sided=edge, errors=(values-curvature).tolist())

    def rotation(self):
        """A generic rotation changes the orientation relative to the finite grid."""
        r = self.result.mol.atom_coords()
        r -= r.mean(axis=0)
        axis = np.array([2., 3., 1.])/np.sqrt(14.)
        v = np.cross(axis, r)
        a = np.cross(axis, v)
        d = self.data
        curvature = v.ravel() @ self.hess[:self.n, :self.n] @ v.ravel()+np.sum(d['gradient']*a)

        def moved(angle):
            shift = self.zero.copy()
            delta = np.sin(angle)*v+(1.-np.cos(angle))*a
            shift[:self.n] = delta.ravel()
            td, state = self.displaced(shift)
            g = pressure_td.kernel(td, state)
            tangent = np.cos(angle)*v+np.sin(angle)*a
            return np.sum(g*tangent), td._scf_energy+float(td.e[state-1])

        errors = []
        for angle in (.001, .0005):
            gp, ep = moved(angle)
            gm, em = moved(-angle)
            errors.append(((gp-gm)/(2.*angle)-curvature,
                           ((ep-d['energy'])+(em-d['energy']))/angle**2-curvature))
        extrapolated = (4.*np.array(errors[1])-errors[0])/3.
        return dict(curvature=float(curvature), errors=errors, richardson=extrapolated.tolist())


def _field_lxc(result, state):
    """Isolate the contraction with the host fourth derivative, leaving the solve intact."""
    from unittest.mock import patch
    from electrolites import _tda_grid

    if result.singlet is None or not hasattr(result._bare._scf, 'xc'):
        raise ValueError('the LXC audit is for restricted KS states')
    terms = []
    base = _tda_grid._curvature

    def record(h, nuc, w, dw, d2w, z, q, dr, dz, dq, kernels):
        xp = result._field.xp
        action = xp.einsum('ijg,xjg->xig', kernels[-1], dr)
        terms.append(host(_tda_grid._pair(dr, action*w)))
        return base(h, nuc, w, dw, d2w, z, q, dr, dz, dq, kernels)

    with patch.object(_tda_grid, '_curvature', record):
        fixed = hess.analyze(result, state, nuclear=False)
    lxc = np.sum(terms, axis=0)[:3, :3]
    return fixed, dict(lxc=lxc.tolist(), excluding_lxc=(fixed['hessian']-lxc).tolist())


def benchmark(name, *, state=1, fd='none', energy=False, rotation=False, combined=False,
              threshold=None, step_scale=1., combined_step=.001, audit_lxc=False, **options):
    if combined_step <= 0 or not np.isfinite(combined_step):
        raise ValueError('combined_step must be finite and positive')
    if step_scale <= 0 or not np.isfinite(step_scale):
        raise ValueError('step_scale must be finite and positive')
    context = nullcontext() if threshold is None else density_threshold(threshold)
    with context as prepare:
        return _run(name, state, fd, energy, rotation, combined_step if combined else None,
                    threshold, step_scale, prepare, audit_lxc, options)


def _run(name, state, fd, energy, rotation, combined, threshold, step_scale, prepare, audit_lxc, options):
    start = perf_counter()
    result = solve(name, prepare=prepare, **options)
    d = hess.analyze(result, state)
    initial = perf_counter()-start
    first = pressure_td.analyze(result, state)
    if audit_lxc:
        fixed, audit = _field_lxc(result, state)
    else:
        fixed = hess.analyze(result, state, nuclear=False)
    p = d['parameters']
    data = dict(case=name, options=options, state=state, seconds=initial, threshold=threshold,
                energy=d['energy'], excitation=d['excitation'], separation=d['separation'],
                fock=d['fock_residual'], orbital=d['orbital_residual'], root=d['root_residual'],
                cpscf=d['cpscf_residual'], cptd=d.get('cptd_residual', d.get('cptda_residual')),
                asymmetry=d['asymmetry'], workspace_mb=d['workspace_mb'],
                negative=d['pressure']['negative'], regularized=d['pressure']['regularized'],
                parameters=p['names'], hessian=_full_hessian(d).tolist(),
                gradient=d['gradient'].tolist(), dipole=d['dipole'].tolist(),
                translation=float(abs(d['hessian'].sum(axis=0)).max()),
                apt_translation=float(abs(d['dipole_derivative'].sum(axis=0)).max()),
                first=max(float(abs(first[key]-d[key]).max()) for key in ('gradient', 'dipole')),
                fixed=max(float(abs(fixed[k]-d[k]).max()) for k in ('dipole', 'dipole_dipole')))
    if audit_lxc:
        data['field_terms'] = audit
    displaced = Displacements(name, dict(options, prepare=prepare), result, state, d)
    if fd != 'none':
        data['step_scale'] = step_scale
        data['errors'] = displaced.fd(fd, step_scale)
    if energy:
        data['energies'] = displaced.energy()
    if combined:
        data['combined'] = displaced.combined(combined)
    if rotation:
        data['rotation'] = displaced.rotation()
    data['surface_counts'] = sorted(set(displaced.surface_counts))
    data.update(count=len(displaced.overlaps), minimum_overlap=min(displaced.overlaps, default=1.),
                reorders=displaced.reorders, total_seconds=perf_counter()-start)
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=CASES)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument('--gpu', action='store_true')
    backend.add_argument('--fast-gpu', action='store_true')
    for option in ('triplet', 'full', 'suppress', 'energy', 'rotation', 'combined'):
        parser.add_argument('--'+option, action='store_true')
    for delta in ('dg', 'dv', 'ds', 'do'):
        parser.add_argument('--'+delta, type=float, default=0.)
    parser.add_argument('--basis', default='sto-3g')
    parser.add_argument('--xc')
    parser.add_argument('--threshold', type=float)
    parser.add_argument('--audit-lxc', action='store_true')
    parser.add_argument('--step-scale', type=float, default=1.)
    parser.add_argument('--combined-step', type=float, default=.001)
    parser.add_argument('--state', type=int, default=1)
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--order', type=int, default=17)
    parser.add_argument('--solvent', choices=['eq', 'opt', 'none'])
    parser.add_argument('--surface', choices=['ISWIG', 'SWIG', 'DROP'], default='ISWIG')
    parser.add_argument('--fd', choices=['none', 'direction', 'all'], default='none')
    args = vars(parser.parse_args())
    use_fast = args.pop('fast_gpu')
    if use_fast:
        import electrolites
        electrolites.patch('fastj', 'fastk', 'fastjk', 'fasttdejk')
        args['gpu'] = True
    print(json.dumps(dict(benchmark(**args), fast_gpu=use_fast), allow_nan=False))
