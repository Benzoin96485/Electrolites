"""MOIST iSwiG surface, threshold priority and nuclear response in ORCA 7."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmarks import isodensity_orca as iso
from benchmarks import _moist_surface as tables


DATA = Path(__file__).with_name('data')/'moist_iswig_orca7.json'
STEP = tables.STEP


@dataclass(frozen=True)
class Case(tables.SurfaceCase):
    key: str = 'cpcm'
    points: int = 110
    cut_f: float | None = None
    cut_a: float | None = None
    point: bool = True
    stencil: bool = False
    freq: bool = False
    inner: bool = False
    cavity: str = 'ISWIG'

    def deck(self, k=0, step=None):
        job = 'NumFreq' if step else 'EnGrad'
        text = iso.deck(self.key, k, job, step, full=True, cavity=self.cavity,
                        point=self.point, points=self.points)
        text = text.replace('1e-9', '1e-11').replace('1e-10', '1e-12')
        opts = ''
        if self.cut_f is not None:
            opts += f'  Cut_F {self.cut_f}\n'
        if self.cut_a is not None:
            opts += f'  Cut_A {self.cut_a}\n'
        if opts:
            text = text.replace('%moist\n', '%moist\n %iswig\n'+opts+' end\n')
        return text

    def options(self):
        return dict(cut_f=1.e-10 if self.cut_f is None else self.cut_f, cut_a=self.cut_a)

    @staticmethod
    def selection(surf):
        return surf['raw_index'], surf['cutoff_margin']

    def active(self, offset, table, suffix=None):
        """Resolve each independently printed point to its sphere and angular grid."""
        from scipy.spatial import cKDTree
        from pyscf.dft import gen_grid
        records = np.asarray(table)
        atom = records[:, tables.columns(suffix or self.files[0]).index('atom')].astype(int)
        mol = iso._geometry(self.key)
        centers = mol.atom_coords()+offset*iso.STEP*iso._direction()
        d = records[:, :3]-centers[atom]
        u = d/np.linalg.norm(d, axis=1)[:, None]
        dist, angular = cKDTree(gen_grid.MakeAngularGrid(self.points)[:, :3]).query(u)
        index = atom*self.points+angular
        if dist.max() > 1.e-8 or len(np.unique(index)) != len(index):
            raise ValueError('native surface directions are inconsistent')
        return np.sort(index).tolist()


CASES = {
    'default': Case(stencil=True, freq=True),
    'zero-area': Case(cut_f=1.e-10, cut_a=0.),
    'tiny': Case(cut_f=1.e-24, stencil=True, inner=True),
    'crossing': Case(cut_f=.0263, stencil=True, inner=True),
    'loose': Case(cut_f=.5),
    'switch': Case(cut_f=.001, stencil=True),
    'area': Case(cut_a=.01, stencil=True),
    'override': Case(cut_f=.5, cut_a=.01),
    'large-area': Case(cut_f=.1, cut_a=1.1),
    '50': Case(points=50),
    '302': Case(points=302),
    '590': Case(points=590),
    'cosmo': Case('cosmo', cut_f=.001),
    'iefpcm': Case('iefpcm', cut_f=.5, cut_a=.01, stencil=True, freq=True),
    'ssvpe': Case('ssvpe', cut_f=.001, point=False),
    'lpb': Case('lpb', cut_a=.01),
    'nh2': Case('nh2', cut_f=.001, stencil=True),
    'gost': Case('gost', cut_a=.01),
    'pv': Case('pv', cut_f=.5, cut_a=.01, freq=True),
    'mix': Case('mix', cut_f=.5, cut_a=.01, stencil=True, freq=True),
}


REJECTED = {
    'zero-switch': (Case(cut_f=0.), 'CUT_F in %iswig must lie strictly between 0 and 1'),
    'one-switch': (Case(cut_f=1.), 'CUT_F in %iswig must lie strictly between 0 and 1'),
    'negative-area': (Case(cut_a=-.01), 'CUT_A in %iswig must not be negative'),
}


def generate(folder, exe, names, workers):
    return tables.generate(folder, exe, names, workers, CASES, REJECTED)


def read(path=DATA):
    return tables.read(path, CASES, REJECTED)


def compare(name, item, gpu=False):
    return tables.compare(CASES[name], name, item, gpu)


if __name__ == '__main__':
    tables.main(__doc__, DATA, CASES, REJECTED)
