"""Independent RI-FIC-NEVPT coefficients from a complex coupling contour.

Run python -m benchmarks.fic_nevpt_ri [--gpu] [--cartesian] [--case water].
Only the zero-field response uses the production perturbation series.
"""
import argparse

import numpy as np

from benchmarks.caspt2k_ri import Fields, four_index, molecule
from benchmarks.fic_nevpt_eri import _determinant_blocks
from benchmarks.fic_nevpt_field import _coefficients, _point
from electrolites.fic_nevpt import fic_nevpt

CASES = {
    'ch2': ('casci', dict(nfrozen=1, order=4, renormalize=True)),
    'beh2': ('rhf', dict(nfrozen=1, order=7, renormalize=False)),
    'beh2-casscf': ('casscf', dict(nfrozen=0, order=6, renormalize=True)),
    'water': ('rhf', dict(nfrozen=1, root=1, order=3, renormalize=True)),
    'nh2': ('casscf', dict(nfrozen=1, order=5, renormalize=False)),
}


class Control(Fields):
    """Recompute each coefficient from an independently solved reference."""

    def __init__(self, mc, reference, options, backend='cpu'):
        self.mc, self.name, self.options = mc, reference, options
        self.result = r = fic_nevpt(mc, **options, backend=backend, density_fit=mc.with_df)
        self.p = r.properties().relaxed(reference, mc=None if reference == 'casci' else mc)
        self.prepare(one_body=True, by_order=True)
        e = self.energy(mc, four_index(self.b, self.v, self.rank))
        self.error = e-np.r_[r.e_ref, 0., r.energies[2:]]
        if abs(self.error).max() > 1.e-9:
            raise ArithmeticError('inconsistent unperturbed coefficients')

    def energy(self, m, g):
        r = self.result
        return coefficients(m, g, r, self.options.get('root', 0))


def coefficients(m, g, r, root=0, *, external=None):
    """Extract each energy coefficient from an independent finite-coupling solve."""
    e0, h, d = _determinant_blocks(m, g, r, root, external=external)
    radius = .4
    samples = []
    for z in radius*np.exp(2j*np.pi*np.arange(32)/32):
        energy, x = _point(h, d, z, r.renormalize)
        if r.renormalize:
            # Recover the small root with the stationary Rayleigh quotient.
            # The continued operator is complex symmetric, so transpose
            # without conjugating. This is important for sixth-order fields.
            y = np.r_[1., x]
            energy = (z*(y @ h @ y) + (1.-z)*(x @ d @ x))/(y @ y)
        samples.append(energy)
    result = _coefficients(samples, radius, r.order)
    result[0] += e0
    return result


def run(name, backend, cartesian=False):
    c = Control(molecule(name), *CASES[name], backend=backend)
    print(name, 'energy errors', abs(c.error).max(), 'rank', c.result.dimension,
          'auxiliary', c.p.df_info, flush=True)
    for kind, direction, step in c.directions(cartesian):
        value, err, ov = c.check(kind, direction, step)
        print(name, kind, 'total', value.sum(), 'max errors', abs(err).max(1),
              'extrapolated total', err[-1].sum(), 'overlap', ov, flush=True)
        if not np.all(abs(err[-1]) < 1.e-8):
            raise ArithmeticError(f'{name} {kind} check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--cartesian', action='store_true')
    args = parser.parse_args()
    for case in args.case or CASES:
        run(case, 'gpu' if args.gpu else 'cpu', args.cartesian)
