"""Replay ORCA 7.0.0 CFC-DROP surfaces, forces and numerical Hessians."""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from benchmarks import isodensity_orca as iso
from benchmarks import _moist_surface as tables


DATA = Path(__file__).with_name('data')/'cfc_drop_orca7.json'
STEP = tables.STEP


@dataclass(frozen=True)
class Case(tables.SurfaceCase):
    key: str = 'cpcm'
    points: int = 110
    prune: int | None = 2
    a1: float | None = None
    a2: float | None = None
    c: float | None = None
    point: bool = True
    stencil: bool = False
    freq: bool = False
    cavity: str = 'CFC-DROP'

    @property
    def parameters(self):
        return {k: v for k, v in [('a1', self.a1), ('a2', self.a2), ('c', self.c)]
                if v is not None}

    def deck(self, k=0, step=None):
        job = 'NumFreq' if step else 'EnGrad'
        text = iso.deck(self.key, k, job, step, full=True, cavity=self.cavity,
                        point=self.point, points=self.points)
        text = text.replace('1e-9', '1e-11').replace('1e-10', '1e-12')
        opts = [] if self.prune is None else [f'WLeb_Prune {self.prune}']
        opts.extend(f'CFC_{k.upper()} {v}' for k, v in self.parameters.items())
        if not opts:
            return text.replace(' %drop\n  WLeb_Prune 0\n end\n', '')
        return text.replace('WLeb_Prune 0', '\n  '.join(opts))

    @property
    def inner(self):
        return self.stencil and self.prune != 0

    @property
    def offsets(self):
        # The sharper one-center exponential has another angular cutoff
        # between -0.125 and -0.25 units of the base step.
        extra = (-.0625, .0625) if self.a1 == -22. else ()
        return super().offsets+extra

    def increments(self):
        if self.key == 'mix' and self.freq:
            return {'frequency': (STEP/8., 'fine8'), 'coarse': (STEP/4., 'fine4'),
                    'middle': (STEP/2., 'fine2'), 'outer': (STEP, ''),
                    'widest': (2.*STEP, 'coarse')}
        return super().increments()

    def options(self):
        return dict(cfc=self.parameters, wleb_prune=self.prune,
                    drop_tolerance=1.e-13 if self.prune == 0 else None)

    @property
    def values(self):
        return dict(dict(a1=-15., a2=-9., c=5.), **self.parameters)

    def audit(self, path):
        text = (path/'case.out').read_text()
        actual = {}
        for name, key in [('Atomic exponent (a1)', 'a1'), ('Pair exponent (a2)', 'a2'),
                          ('Pair coupling (c)', 'c'), ('Pair power (m)', 'm'),
                          ('Main tolerance', 'tol')]:
            value = re.findall(re.escape(name)+r'\s+\.\.\.\s+(\S+)', text)
            if not value:
                raise ValueError(f'missing CFC parameter {name} at {path}')
            actual[key] = float(value[-1])
        if ('v1.2.1-alpha (ba52c8c)' not in text
                or actual != dict(self.values, m=4., tol=1.e-13)
                or self.prune is None and not re.search(r'WLEB_PRUNE \(DROP\)\s+\.\.\.\s+2 ', text)):
            raise ValueError(f'incompatible CFC-DROP parameters at {path}')

    @staticmethod
    def selection(surf):
        info = surf.pruning_info
        margin = min(info[k] for k in ('projection_margin', 'branch_margin', 'anchor_margin'))
        return surf['anchor'], margin

    def active(self, offset, table, suffix=None):
        """Recover sphere anchors from the line normal to the implicit surface.

        This independent scalar formula uses printed radii and coordinates
        and does not invoke the DROP projection or its derivatives.
        """
        from pyscf.dft import gen_grid
        from scipy.spatial import cKDTree

        raw = np.asarray(table)
        atom = raw[:, tables.columns(suffix or self.files[0]).index('atom')].astype(int)
        mol = iso._geometry(self.key)
        centers = mol.atom_coords()+offset*iso.STEP*iso._direction()
        radii = np.array([{'O': 3.446860451, 'N': 3.514890592, 'H': 2.494438484}[a]
                          for a in mol.elements])
        d = raw[:, None, :3]-centers
        u = d/radii[:, None]
        s = np.linalg.norm(u, axis=2)
        ds = u/(s*radii)[..., None]
        a1, a2, c = (self.values[k] for k in ('a1', 'a2', 'c'))
        v = np.exp(a1*(s-1.))
        pd = v.sum(axis=1)
        grad = a1*np.einsum('ga,gax->gx', v, ds)
        for j in range(1, len(radii)):
            for i in range(j):
                t = 1.-(u[:, i]*u[:, j]).sum(axis=1)
                dt = -(d[:, i]+d[:, j])/(radii[i]*radii[j])
                e = c*np.exp(a2*(s[:, i]+s[:, j]-2.))
                pd += t**4*e
                grad += (t**3*e)[:, None]*(4.*dt+(a2*t)[:, None]*(ds[:, i]+ds[:, j]))
        n = -grad/np.linalg.norm(grad, axis=1)[:, None]
        local = raw[:, :3]-centers[atom]
        along = np.sum(local*n, axis=1)
        disc = along**2+radii[atom]**2-np.sum(local**2, axis=1)
        if np.min(disc) <= 0. or np.max(abs(pd-1.)) > 1.e-7:
            raise ValueError('CFC point is off the unit pseudo-density or lacks a sphere intercept')
        anchor = local+(np.sqrt(disc)-along)[:, None]*n
        err, angular = cKDTree(gen_grid.MakeAngularGrid(self.points)[:, :3]).query(
            anchor/radii[atom, None])
        index = atom*self.points+angular
        if err.max() > 1.e-7 or len(np.unique(index)) != len(index):
            raise ValueError('unexpected or duplicate CFC anchor in the native controls')
        return np.sort(index).tolist()


CASES = {
    'default': Case(prune=None, stencil=True, freq=True),
    'iefpcm': Case('iefpcm', a1=-12., a2=-8., c=3., stencil=True, freq=True),
    'mix': Case('mix', stencil=True, freq=True),
    'pv': Case('pv', prune=0, c=8., stencil=True, freq=True),
    'explicit': Case(a1=-15., a2=-9., c=5.),
    'zero': Case(prune=0, stencil=True),
    'sharp': Case(a1=-22., stencil=True),
    'soft': Case(a2=-6., stencil=True),
    'small': Case(c=.1),
    'large': Case(c=15., stencil=True),
    '50': Case(points=50),
    '302': Case(points=302),
    '590': Case(points=590),
    'p4': Case(prune=4),
    'nh2': Case('nh2', stencil=True),
    'cosmo': Case('cosmo'),
    'ssvpe': Case('ssvpe', point=False),
    'lpb': Case('lpb', a1=-14., a2=-8.),
    'gost': Case('gost', c=6.),
}

REJECTED = {
    'a1': (Case(a1=0.), 'CFC_A1 in %moist must be negative'),
    'a2': (Case(a2=0.), 'CFC_A2 in %moist must be negative'),
    'c': (Case(c=0.), 'CFC_C in %moist must be positive'),
}


def generate(folder, exe, names, workers):
    return tables.generate(folder, exe, names, workers, CASES, REJECTED)


def read(path=DATA):
    return tables.read(path, CASES, REJECTED)


def compare(name, item, gpu=False):
    return tables.compare(CASES[name], name, item, gpu)


if __name__ == '__main__':
    tables.main(__doc__, DATA, CASES, REJECTED)
