"""Optimize one DLPNO branch and compare complete internal harmonic spectra.

The built-in example is water. Coordinates and displacements are in bohr
except for XYZ input (angstrom). Emit one JSON record per evaluation or
spectrum. This is a small-system diagnostic with an RHF preconditioner.
"""
import argparse
from dataclasses import dataclass
import json
import time

import numpy as np
from pyscf import gto
from pyscf.data import elements, nist
from pyscf.hessian import thermo

from electrolites.dlpno.pno_window import LinearizedGap, interpolate_cc_pno, interpolate_mp2_pno
from electrolites.dlpno.selection import evaluate

if __package__:
    from .dlpno_selection_opt import driver, initial_frame, reference
else:
    from dlpno_selection_opt import driver, initial_frame, reference


def _volume(x):
    """Signed triple product of three edges, with its Cartesian gradient."""
    if x.shape != (4, 3):
        raise ValueError('The signed-volume diagnostic requires four atoms')
    a, b, c = x[1:] - x[0]
    v = a @ np.cross(b, c)
    g = np.array([np.cross(b, c), np.cross(c, a), np.cross(a, b)])
    return v, np.vstack([-g.sum(axis=0), g])


@dataclass(frozen=True)
class VolumeProbe(LinearizedGap):
    """Isolate one missing out-of-plane response on a labelled four-atom branch.

    Odd under reflection, so this test must never be applied as a general
    symmetry-preserving correction to the molecular energy.
    """
    volume: float
    coefficient: float

    @classmethod
    def from_gap(cls, mol, model, target):
        v, dv = _volume(mol.atom_coords())
        denom = (dv * dv).sum()
        if not denom > 0.:
            raise ValueError('The volume response vanishes on collinear atoms')
        residual = target - model.at(mol)[1]
        coeff = (residual * dv).sum() / denom
        rms = np.sqrt(np.mean((residual - coeff * dv)**2))
        return cls(model.atoms, model.value, model.distances, model.slopes, rms, v, coeff)

    def at(self, mol):
        value, gradient = super().at(mol)
        v, dv = _volume(mol.atom_coords())
        return value + self.coefficient * (v - self.volume), gradient + self.coefficient * dv


def internal_frame(x, mass):
    """Mass-normalized Cartesian displacements spanning all 3N-6 modes."""
    x, mass = np.asarray(x, float), np.asarray(mass, float)
    if (mass.ndim != 1 or x.shape != (mass.size, 3) or mass.size < 3 or
            not np.isfinite(x).all() or not np.all(np.isfinite(mass) & (mass > 0))):
        raise ValueError('Expected coordinates and positive masses for at least three atoms')
    r = x - np.average(x, axis=0, weights=mass)
    rotations = np.cross(np.eye(3), r[:, None, :]).transpose(0, 2, 1)
    external = np.column_stack((np.tile(np.eye(3), (len(x), 1)), rotations.reshape(-1, 3)))
    sm = np.repeat(np.sqrt(mass), 3)[:, None]
    if np.linalg.matrix_rank(sm * external) != 6:
        raise ValueError('This diagnostic requires a nonlinear geometry')
    return np.linalg.qr(sm * external, mode='complete')[0][:, 6:] / sm


def spectrum(x, mass, gradient, step):
    """Central differences with a fixed Cartesian displacement norm per mode."""
    if not 0 < step < np.inf:
        raise ValueError('Expected a finite positive displacement')
    b = internal_frame(x, mass)
    columns = []
    for v in b.T:
        scale = np.linalg.norm(v)
        dx = (step / scale) * v.reshape(-1, 3)
        minus, plus = gradient(x - dx), gradient(x + dx)
        columns.append(b.T @ (plus - minus).ravel() * (scale / (2 * step)))
    h = np.column_stack(columns)
    k = np.linalg.eigvalsh((h + h.T) * .5)
    factor = np.sqrt(nist.HARTREE2J / (nist.ATOMIC_MASS * nist.BOHR_SI**2))
    nu = np.sign(k) * np.sqrt(abs(k)) * factor / (2 * np.pi * nist.LIGHT_SPEED_SI * 100)
    return dict(step_bohr=step, gradient_calls=2 * len(k), frequencies_cm=nu.tolist(),
                imaginary=int((k < 0).sum()), max_asymmetry=float(abs(h - h.T).max()),
                relative_asymmetry=float(np.linalg.norm(h - h.T) /
                                         max(np.linalg.norm(h), np.finfo(float).tiny)))


def emit(**data):
    print(json.dumps(data, allow_nan=False), flush=True)


def run(args):
    mol = gto.M(atom=args.xyz or 'O 0 0 0; H 0 .76 .59; H .07 -.75 .57',
                basis=args.basis, verbose=0)
    x = mol.atom_coords()
    mass = (np.asarray(args.masses) if args.masses else
            mol.atom_mass_list(mass_table=elements.COMMON_ISOTOPE_MASSES))
    internal_frame(x, mass)
    frame, preconditioner = initial_frame(mol)
    h = preconditioner.copy()
    start = time.monotonic()

    def at(y):
        return driver(reference(mol.set_geom_(y, unit='Bohr', inplace=False)))

    mix = args.mode in ('mp2', 'cc')
    interp = interpolate_mp2_pno if args.mode == 'mp2' else interpolate_cc_pno
    ref = None
    if mix:
        ref = evaluate(at(x)).selection
        settings = dict(reference=ref, pair=tuple(args.pair), low=args.low, width=args.width)
        if args.cc_ranks:
            settings['cc_ranks'] = tuple(args.cc_ranks)
        if args.anchor:
            anchor = gto.M(atom=args.anchor, basis=args.basis, verbose=0)
            if anchor.elements != mol.elements:
                raise ValueError('Anchor must have the same atom order')
            z = interp(at(anchor.atom_coords()), gradient=True, **settings)
            model = z.linearize_gap(anchor)
            if args.signed_volume:
                emit(distance_fit_rms=model.residual_rms)
                model = VolumeProbe.from_gap(anchor, model, z.gap_gradient)
            settings.update(gap=model, gap_width=args.gap_width)
            emit(anchor_gap=model.value, fit_rms=model.residual_rms,
                 anchor_weight=z.weight.value, seconds=time.monotonic()-start)

    def point(y, refresh=False):
        if mix:
            return interp(at(y), gradient=True, **settings)
        return evaluate(at(y), ref, refresh=refresh, gradient=True)

    replay = False
    verify = False
    for it in range(args.max_steps):
        refresh = args.mode == 'dynamic' and ref is not None and (not replay or verify)
        z = point(x, refresh)
        # Keep the discrete choices on replay. Transport the orbitals stepwise.
        if not mix:
            ref = z.selection
        changed = len(z.changes) if not mix else 0
        gmax = float(abs(z.gradient).max())
        emit(iteration=it, energy=z.energy, gmax=gmax, changes=changed, xyz_bohr=x.tolist(),
             rescreened=(it == 0 or refresh) and not mix, verification=verify,
             weight=z.weight.value if mix else None, seconds=time.monotonic()-start)
        g = frame.T @ z.gradient.ravel()
        if verify or (refresh and changed):
            # A fresh evaluation of the same geometry supplies no secant.
            h = preconditioner.copy()
        elif it:
            y = g - previous
            if y @ s > 1.e-15:
                hs = h @ s
                h += np.outer(y, y)/(y @ s) - np.outer(hs, hs)/(s @ hs)
        previous = g
        s = -np.linalg.solve(h, g)
        largest = np.max(np.linalg.norm((frame @ s).reshape(-1, 3), axis=1))
        if gmax < args.tolerance and largest < 1.e-5:
            if replay and not verify:
                verify = True
                continue
            break
        verify = False
        if args.freeze_below and gmax < args.freeze_below:
            replay = True
        s *= min(1., .05/max(largest, 1.e-18))
        x += (frame @ s).reshape(-1, 3)
    else:
        raise RuntimeError('Optimization did not converge, skipping harmonic analysis')

    fresh = evaluate(at(x), ref, gradient=True, refresh=True)
    emit(rotational_MHz=(1000 * thermo.rotation_const(mass, x)).tolist(),
         fresh_gmax=float(abs(fresh.gradient).max()), fresh_shift=fresh.energy-z.energy,
         fresh_changes=len(fresh.changes))
    for step in args.steps:
        for refresh in ([False, True] if args.mode == 'dynamic' else [False]):
            label = ('rescreen' if refresh else 'replay') if not mix else args.mode
            changed_points = 0

            def gradient(y):
                nonlocal changed_points
                sample = point(y, refresh)
                if not mix and sample.changes:
                    changed_points += 1
                return sample.gradient

            result = spectrum(x, mass, gradient, step)
            emit(branch=label, changed_points=None if mix else changed_points, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xyz', help='neutral closed-shell XYZ in angstrom')
    parser.add_argument('--basis', default='6-31g')
    parser.add_argument('--masses', type=float, nargs='+', help='one isotopic mass per atom in u')
    parser.add_argument('--mode', choices=('dynamic', 'replay', 'mp2', 'cc'), default='dynamic')
    parser.add_argument('--pair', type=int, nargs=2, metavar=('I', 'J'))
    parser.add_argument('--low', type=int, help='lower adjacent rank')
    parser.add_argument('--cc-ranks', type=int, nargs=2, metavar=('R0', 'R1'))
    parser.add_argument('--width', type=float, default=.05)
    parser.add_argument('--anchor', help='XYZ inside the narrow gate for a first-order gap fit')
    parser.add_argument('--gap-width', type=float)
    parser.add_argument('--signed-volume', action='store_true',
                        help='four-atom diagnostic only, breaks reflection symmetry')
    parser.add_argument('--steps', type=float, nargs='+', default=[.001, .0002])
    parser.add_argument('--freeze-below', type=float,
                        help='switch dynamic screening to replay below this gmax (Eh/bohr), '
                             'rescreen each proposed minimum until confirmed')
    parser.add_argument('--max-steps', type=int, default=22,
                        help='limit on gradient calls including repeated verification points')
    parser.add_argument('--tolerance', type=float, default=5.e-7)
    args = parser.parse_args()
    if args.mode in ('mp2', 'cc'):
        if args.pair is None or args.low is None or not 0 < args.width < 1:
            parser.error('supply --pair I J, --low R and 0 < width < 1')
    elif any(x is not None for x in (args.anchor, args.pair, args.low, args.gap_width)):
        parser.error('rank and gap options require --mode mp2 or cc')
    if args.freeze_below is not None and (
            args.mode != 'dynamic' or not args.tolerance < args.freeze_below < np.inf):
        parser.error('--freeze-below requires dynamic screening and must exceed the tolerance')
    if args.cc_ranks and args.mode != 'mp2':
        parser.error('--cc-ranks requires --mode mp2')
    if (args.gap_width is not None) != bool(args.anchor) or (
            args.anchor and not args.width <= args.gap_width < 1):
        parser.error('supply both --anchor and --gap-width, with width <= gap-width < 1')
    if args.signed_volume and not args.anchor:
        parser.error('--signed-volume requires an anchored gap fit')
    if args.max_steps < 1 or not all(0 < t < np.inf for t in [args.tolerance, *args.steps]):
        parser.error('invalid step limit, tolerance or displacement')
    run(args)


if __name__ == '__main__':
    main()
