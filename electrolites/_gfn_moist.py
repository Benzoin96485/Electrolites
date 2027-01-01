"""MOIST polarization for valence AO densities and GFN effective cores."""
from copy import deepcopy
from numbers import Real

import numpy as np

from ._gfn_surface import PackedSurface
from .moist import Continuum
from .pressure import _table_key


METHODS = {
    'moist-cpcm': 'C-PCM', 'moist-cosmo': 'COSMO',
    'moist-iefpcm': 'IEF-PCM', 'moist-ssvpe': 'SS(V)PE',
    'moist-dpcm': 'DPCM', 'moist-dpcm-original': 'DPCM-ORIGINAL',
    'moist-lpb': 'LPB', 'moist-nle': 'NLE', 'moist-slic': 'SLIC',
}

# Static eps values printed by native ORCA 7 MOIST, replayed in gfn_moist_orca.
EPS = {'water': 78.355, 'toluene': 2.3741, 'acetonitrile': 35.688,
       'ethanol': 24.852, 'methanol': 32.613, 'dichloromethane': 8.93,
       'thf': 7.4257, 'hexane': 1.8819, 'benzene': 2.2706}


def resolve(model, solvent):
    if model not in METHODS:
        raise ValueError(f'available GFN MOIST models are {tuple(METHODS)}')
    if isinstance(solvent, Real) and not isinstance(solvent, bool) and solvent >= 1.:
        return float(solvent)
    if isinstance(solvent, str) and solvent.lower() in EPS:
        return solvent.lower()
    raise ValueError(f'provide a dielectric constant >= 1 or a MOIST solvent in {tuple(EPS)}')


class ValenceContinuum(Continuum):
    """Keep element identity for radii and use GFN core charges in the ESP."""

    def __init__(self, mol, basis, model, solvent, options):
        self.core = np.bincount(basis.atom, weights=basis.refs, minlength=mol.natm)
        self.core.flags.writeable = False
        options.setdefault('point_potential', True)
        if not isinstance(options['point_potential'], bool):
            raise ValueError('point_potential must be a bool')
        if model == 'moist-nle':
            options.setdefault('nle_source', 'mixed')
        super().__init__(mol, method=METHODS[model], eps=EPS.get(solvent, solvent), **options)

    def _fresh(self, mf):
        # The input molecule can use an unrelated AO basis. Rebuild the
        # valence contractions, effective cores and shared surface settings.
        return mf._surface_models(electronic=True)[1]

    def _core_charges(self):
        return self.core

    def signature(self):
        settings = deepcopy(self.settings())
        settings['radii_table'] = _table_key(self.radii_table)
        if self.blend is not None:
            settings['blend'] = tuple(self.blend)
        return (settings, self.core.tobytes(), self.mol.atom_coords().tobytes(),
                self.eps_inf, self.kappa, deepcopy(self.slic))

    def to_gpu(self):
        raise NotImplementedError("select device='cuda' on the GFN calculation")


class Polarization(PackedSurface):
    """Variational AO potential and normal-field contractions on the SCF device."""

    def __init__(self, medium, model):
        if medium.model is None:
            medium.build()
        super().__init__(model, len(medium.v_grids_n), 1+medium.model.normal)
        self.medium = medium
        self.v = model.value(medium.v_grids_n)
        self.normal = medium.model.normal
        self.interface = None
        if self.normal:
            self.vn = model.value(medium._vn_nuclear)
            if medium.method == 'SLIC':
                from ._gfn_slic import Interface
                self.interface = Interface(medium, model)
                if not model.x.requires_grad:
                    medium.solver_info['gfn_newton'] = self.interface.newton_info
                return
            # DPCM and the mixed NLE source depend linearly on both fields.
            # The identity supplies the unit sources column by column. Each
            # quadrature factor is diagonal in the normal source.
            eye = np.eye(len(self.v))
            zero = np.zeros_like(eye)
            self.flux = model.value(medium.model.charges(zero, eye))
            if medium.method == 'NLE':
                self.potential = model.value(medium.model.charges(eye, zero))
            else:
                self.potential = None
        else:
            self.potential = model.value(medium._matrix)

    def _blocks(self):
        return self.medium._integrals()

    def energy(self, dm):
        import torch
        packed = self.pack(dm)
        values, normal = [], []
        for block, g, f in self.integrals():
            values.append(self.v[block]-packed@g)
            if self.normal:
                normal.append(self.vn[block]-packed@f)
        v = torch.cat(values)
        if self.interface is not None:
            from ._gfn_slic import Charges
            q = Charges.apply(torch.cat(normal), self.interface)
            return .5*v@q+self.medium.phi_static*self.medium.mol.charge
        q = self.flux@torch.cat(normal) if self.normal else 0.
        if self.potential is not None:
            q = q+self.potential@v
        return .5*v@q
