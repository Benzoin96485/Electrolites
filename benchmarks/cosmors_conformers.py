"""Two fixed ethanol rotamers in water. See docs/M6_COSMORS_CONFORMERS.md."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from scipy.special import expit

if __package__:
    from .cosmors_orca import cases
    from .cosmors_response import maxima
else:
    from cosmors_orca import cases
    from cosmors_response import maxima
from electrolites import cosmors as c


def molecules(gpu):
    ethanol = cases()['dimethyl-sulfoxide-in-ethanol'][1]
    water = cases()['methanol-in-water'][1]
    mol = gto.M(atom=ethanol, basis=c.BASIS, verbose=0)
    xyz = mol.atom_coords(unit='Angstrom')
    axis = xyz[2]-xyz[1]
    rot = Rotation.from_rotvec(2.*np.pi/3.*axis/np.linalg.norm(axis))
    xyz[-1] = xyz[2]+rot.apply(xyz[-1]-xyz[2])
    shifted = mol.set_geom_(xyz, unit='Angstrom', inplace=False)
    for m in (mol, shifted, gto.M(atom=water, basis=c.BASIS, verbose=0)):
        mf = dft.RKS(m, xc=c.XC).density_fit(auxbasis='def2-universal-jfit')
        mf.grids.level, mf.conv_tol, mf.max_cycle = 4, 1.e-10, 100
        surface = c.segments(mf.to_gpu() if gpu else mf)
        del surface.scf
        yield surface


def save(path, ms):
    fields = ('coords', 'area', 'charge', 'atom', 'z', 'volume', 'e_diel', 'e_conductor')
    np.savez(path, **{f'{k}_{i}': getattr(m, k) for i, m in enumerate(ms) for k in fields})


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return [c.Segments(**{k[:-2]: (v.item() if v.ndim == 0 else v)
                              for k, v in data.items() if k.endswith(f'_{i}')}) for i in range(3)]


def independent(ms):
    """One internal conversion. Use a scalar root and the original activity routine."""
    de = c.KJ*(ms[1].e_conductor-ms[0].e_conductor)

    @lru_cache(None)
    def liquid(x, t):
        def chemical(log_ratio):
            y = [x*expit(-log_ratio), x*expit(log_ratio), 1.-x]
            return c.ln_gamma(ms, y, t, reference='conductor')

        def balance(log_ratio):
            a, b, _ = chemical(log_ratio)
            return log_ratio+de/(c.R*t)+b-a

        r = brentq(balance, -50., 50., xtol=1.e-13)
        a, b, s = chemical(r)
        # Use the first conformer's chemical potential, including its
        # internal ideal log fraction. Its energy defines the species zero.
        return np.array([a-np.logaddexp(0., r), s, expit(r)])

    def value(x, t):
        return liquid(x, t)-[liquid(1., t)[0], liquid(0., t)[1], 0.]

    return value


def check(ms, gpu):
    t = c.T0
    value = independent(ms)
    delta_e = np.diff([m.e_conductor for m in ms[:2]])[0]*c.KJ
    delta_diel = np.diff([m.e_diel for m in ms[:2]])[0]*c.KJ
    print(json.dumps(dict(energy_kJ=delta_e, diel_kJ=delta_diel,
                          conductor_population=expit(-delta_e/(c.R*t)))), flush=True)
    errors = {}
    for x in (0., .15, .6, 1.):
        comp = np.array([x, 1.-x])
        groups = [ms[:2], ms[2:]]
        a = c.conformer_response(groups, comp, t)
        if gpu:
            b = c.conformer_response(groups, comp, t, backend='gpu')
            for k, v in a.items():
                if k in ('iterations', 'residual'):
                    continue
                if isinstance(v, tuple):
                    for p, q in zip(v, b[k]):
                        maxima(errors, gpu=p-q)
                else:
                    maxima(errors, gpu=v-b[k])
        z = value(x, t)
        dp = a['dpopulations_dn'][0][1]
        v = a['dln_gamma_dn']
        dt = np.r_[a['dln_gamma_dT'], a['dpopulations_dT'][0][1]]
        dx = np.r_[v[:, 0]-v[:, 1], dp[0]-dp[1]]
        maxima(errors, scalar_root=z-np.r_[a['ln_gamma'], a['populations'][0][1]],
               Gibbs_Duhem=comp @ v, symmetry=v-v.T, residual=a['residual'])
        for h in (.08, .04):
            delta = (value(x, t+h)-value(x, t-h))/(2.*h)
            maxima(errors, **{f'dT_{h}': delta-dt})
        for h in (2.e-5, 1.e-5):
            if x in (0., 1.):
                s = h if x == 0. else -h
                delta = (-3.*z+4.*value(x+s, t)-value(x+2.*s, t))/(2.*s)
            else:
                delta = (value(x+h, t)-value(x-h, t))/(2.*h)
            maxima(errors, **{f'dx_{h}': delta-dx})
        print(json.dumps(dict(x=x, p=a['populations'][0][1], ln_gamma=a['ln_gamma'].tolist(),
                              h_excess=a['h_excess'], min_curvature=a['min_curvature'],
                              iterations=a['iterations'])), flush=True)
    print(json.dumps(dict(max_abs=errors)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--save', type=Path, help='Save computed surfaces to a scratch .npz file')
    group.add_argument('--load', type=Path, help='Use previously calculated surfaces')
    args = parser.parse_args()
    surfaces = load(args.load) if args.load else list(molecules(args.gpu))
    if args.save:
        save(args.save, surfaces)
    check(surfaces, args.gpu)
