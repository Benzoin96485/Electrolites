"""DRACO: cavity radii that depend on the charges and coordination of the atoms.

R_I = R0_I {1 + erf[a (q_I + k q_I CN_I - b)]} with EEQ or CEH charges and GFN2-xTB
coordination numbers (Plett et al. 2024, Wittmann et al. 2025). ``Draco`` is
used as ``moist.attach(mf, 'C-PCM', eps, radii=Draco(parameters))``; energies and
gradients contain the response of the radii. Use ``Draco.from_archive()``
for author-supplied EEQ or CEH data and ``Draco(parameters)`` for a user-defined
model. See docs/M6_DRACO.md and docs/M6_DRACO_NATIVE_CEH.md.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from pyscf.data import nist
from pyscf.data.elements import charge as nuclear_charge
from pyscf.solvent import smd as pyscf_smd
from pyscf.solvent.pcm import modified_Bondi
from scipy.special import erf

from . import _draco_external, _eeq, ceh, draco_data

#: solvents with a smaller Abraham acidity change the radius of oxygen
ACIDITY = .43
#: H, C, N, O, F, S, Cl, Br: the elements that the article scales
SCALED = (1, 6, 7, 8, 9, 16, 17, 35)


def _model(model):
    name = model.lower().replace('-', '')
    if name not in ('cpcm', 'smd', 'cosmo'):
        raise ValueError('DRACO has C-PCM, SMD and COSMO parameter sets')
    return name


def _solvent(name):
    name = name.strip().lower()
    key = {'dmso': 'dimethylsulfoxide', 'h2o': 'water'}.get(name, name)
    if key not in pyscf_smd.solvent_db or not key:
        raise ValueError(f'no SMD descriptors for the solvent {name!r}')
    return key


class Draco:
    """Radii of a molecule, for the argument ``radii`` of ``moist.attach``.

    parameters : dictionary from element symbols or numbers to (a, b, k), or for
        oxygen (a, b, k, c) with the term c (0.43 - acidity). None keeps the
        static radius of an element, and so do elements outside of ``SCALED``
        without an entry. Water and the other solvents have separate sets.
    table : static radii R0 (bohr) by nuclear charge that belong to the
        parameters; by default 1.2 times the modified Bondi radii.
    acidity : Abraham hydrogen bond acidity of the solvent, needed for c.
    charges : function (z, x, charge) that returns atomic charges and a function
        from dE/dq to the nuclear gradient; EEQ by default.
    """

    def __init__(self, parameters, table=None, acidity=None, charges=_eeq.charges):
        if acidity is not None and (not np.isfinite(acidity) or acidity < 0.):
            raise ValueError('the acidity must be finite and nonnegative')
        self.parameters = {}
        for key, value in dict(parameters).items():
            z = nuclear_charge(key)
            if value is not None:
                value = tuple(float(v) for v in value)
                if len(value) not in ((3, 4) if z == 8 else (3,)) or not np.isfinite(value).all():
                    raise ValueError('an element needs three finite parameters a, b, k')
                if len(value) == 4 and acidity is None:
                    raise ValueError('the oxygen term needs the acidity of the solvent')
            self.parameters[z] = value
        self.table = np.array(1.2*modified_Bondi if table is None else table, dtype=float)
        if self.table.ndim != 1:
            raise ValueError('static radius table must be indexed by atomic number')
        self.acidity, self.charges = acidity, charges

    @classmethod
    def from_archive(cls, solvent='water', model='cpcm', *, data=None, charges='eeq',
                     xtb=None, tblite=None, step=1e-3):
        """Native radius formula with optional DRACO 1.0.0 data.

        EEQ and charges='native-ceh' have analytic derivatives.
        The latter reads CEH-v2 tables from the tblite 0.8.0 archive
        (see docs/M6_DRACO_NATIVE_CEH.md). CEH uses xTB 6.8 by default
        (``xtb`` or ELECTROLITES_XTB). Supply ``tblite`` instead for
        0.8.0 CLI charges at higher precision. Both paths use the
        molecular spin imbalance and compute a numerical Jacobian only
        for gradients. The tblite path needs 6N extra calls per geometry.

        ``data`` is a local source archive or its unmodified data.f90.
        See ``electrolites.draco_data`` for the environment and cache defaults.
        Solvent acidities come from the PySCF SMD descriptors. No damping
        or other postprocessing of the published radii is applied.
        """
        key = _solvent(solvent)
        name = charges.lower()
        if name == 'native-ceh':
            if xtb is not None or tblite is not None:
                raise ValueError('native CEH uses the parameter archive and takes no executable')
            name, provider = 'ceh', ceh.charges
        elif name == 'ceh':
            if not np.isfinite(step) or step <= 0.:
                raise ValueError('step must be positive and finite')
            if tblite is None:
                provider = _draco_external.XTBCharges(_draco_external.program(xtb, 'XTB'), step)
            elif xtb is None:
                path = _draco_external.program(tblite, 'TBLITE')
                provider = _draco_external.TBLiteCharges(path, step)
            else:
                raise ValueError('choose one CEH executable, xtb or tblite')
        elif name == 'eeq' and xtb is None and tblite is None:
            provider = _eeq.charges
        else:
            raise ValueError('choose EEQ, native-ceh or CEH charges, xtb and tblite require CEH')
        params, table = draco_data.parameters(_model(model), key == 'water', data, name)
        return cls(params, table=table, acidity=pyscf_smd.solvent_db[key][2], charges=provider)

    @property
    def _analytic_response(self):
        return self.charges is _eeq.charges or self.charges is ceh.charges

    @property
    def _needs_spin(self):
        return self.charges is ceh.charges or isinstance(self.charges, _draco_external.CEHCharges)

    def __call__(self, mol):
        """Radii (bohr) and the function from dE/dR to the nuclear gradient (atoms, 3)."""
        options = dict(spin=mol.spin) if self._needs_spin else {}
        return self.evaluate([nuclear_charge(e) for e in mol.elements], mol.atom_coords(),
                             mol.charge, **options)

    def evaluate(self, z, x, charge=0, *, spin=0):
        """Use elemental Z, bohr and molecular charge. Only CEH uses spin.

        Pass N_alpha - N_beta for CEH. EEQ and custom charge functions
        retain their three-argument interface.
        """
        z, x = _eeq.geometry(z, x)
        if z.max() >= len(self.table) or not (
                np.isfinite(self.table[z]) & (self.table[z] > 0.)).all():
            raise ValueError('no static radius for one or more elements')
        missing = sorted((set(z.tolist()) & set(SCALED))-set(self.parameters))
        if missing:
            raise ValueError(f'no DRACO parameters for the elements {missing}; '
                             'None keeps a static radius')
        rows = [self.parameters.get(i) for i in z.tolist()]
        a, b, k = np.array([(0., 0., 0.) if p is None else p[:3] for p in rows]).T
        if self._needs_spin:
            q, q_pull = self.charges(z, x, charge, spin=spin)
        else:
            q, q_pull = self.charges(z, x, charge)
        q = np.asarray(q, dtype=float)
        if q.shape != z.shape or not np.isfinite(q).all():
            raise ValueError('the charge function must return a finite charge per atom')
        cn, cn_pull = _eeq.coordination(z, x, 'exp')
        arg = a*(q*(1.+k*cn)-b)
        f = 1.+erf(arg)
        if self.acidity is not None and self.acidity < ACIDITY:
            f = f+np.array([p[3] if p is not None and len(p) == 4 else 0. for p in rows])*(
                ACIDITY-self.acidity)
        if not (f > 0.).all():
            raise ValueError('a radius is not positive')
        r0 = self.table[z]
        slope = r0*2./np.sqrt(np.pi)*np.exp(-arg*arg)*a

        def pullback(bar):
            bar = np.asarray(bar, dtype=float)
            if bar.shape != z.shape or not np.isfinite(bar).all():
                raise ValueError('expected one finite radius derivative per atom')
            bar = bar*slope
            return q_pull(bar*(1.+k*cn))+cn_pull(bar*q*k)
        return r0*f, pullback


def _cds(mol, solvent, descriptors=None):
    # CDS is an element-dependent, purely geometrical term. PySCF's
    # get_cds_legacy reads mol.atom_charges(), which is Z - Ncore on ECP
    # centers. Only its private geometry view should report elemental Z.
    z = np.asarray([nuclear_charge(e) for e in mol.elements], dtype=np.int32)
    if not (z > 0).all():
        raise ValueError('ghost atoms cannot be used for SMD CDS')
    if not np.array_equal(mol.atom_charges(), z):
        mol = mol.copy(deep=False)
        mol.atom_charges = lambda: z.copy()
    model = pyscf_smd.SMD(mol, solvent)
    if descriptors is not None:
        model.solvent_descriptors = list(descriptors)
    return pyscf_smd.get_cds_legacy(model)


def smd(mol, solvent):
    """Ingredients of SMD for a solvent of PySCF's table.

    Returns the dielectric constant and acidity, the static radii (bohr) by nuclear
    charge, and the CDS energy and gradient. DRACO changes the electrostatic part only.
    The radii are those of the original SMD for DRACO: oxygen has 1.52 Angstrom in all
    solvents, because the term with c replaces the solvent dependence of SMD.
    """
    solvent = _solvent(solvent)
    acidity, eps = (pyscf_smd.solvent_db[solvent][i] for i in (2, 5))
    energy, gradient = _cds(mol, solvent)
    table = pyscf_smd.smd_radii(ACIDITY)
    # PySCF has the later SMD18 values for these two elements.
    table[35], table[53] = 3.06/nist.BOHR, 1.98/nist.BOHR
    return {'eps': eps, 'acidity': acidity, 'table': table,
            'e_cds': energy, 'grad_cds': gradient}


class ExternalDraco:
    """Use the public standalone DRACO program for EEQ or CEH without damping.

    The pullback uses a fourth-order numerical radius Jacobian, computed
    only on request. The solvation energy and its surface derivatives still
    use the same electronic solver. Only the tested solvent names are
    accepted because the external program can silently accept unknown names.
    """

    def __init__(self, solvent='water', model='cpcm', *, charges='eeq', executable=None,
                 step=1e-3, timeout=60.):
        name = _solvent(solvent)
        if name not in ('water', 'methanol', 'acetonitrile', 'dimethylsulfoxide'):
            raise ValueError('no verified DRACO program solvent mapping for '+name)
        self.solvent = name
        self.model = _model(model)
        self.charges = charges.lower()
        if self.charges not in ('eeq', 'ceh'):
            raise ValueError('choose EEQ or CEH charges')
        self.step, self.timeout = float(step), float(timeout)
        if not np.isfinite([self.step, self.timeout]).all() or min(self.step, self.timeout) <= 0.:
            raise ValueError('step and timeout must be positive and finite')
        self.executable = _draco_external.program(executable)

    def __call__(self, mol):
        if self.charges == 'ceh' and mol.spin:
            raise NotImplementedError('standalone DRACO CEH has no spin input. '
                                      'Use the parameter archive with xTB or tblite CEH')
        z, x = _eeq.geometry([nuclear_charge(e) for e in mol.elements], mol.atom_coords())
        if z.max() > (88 if self.model == 'smd' else 94):
            raise ValueError('element outside the DRACO static radius table')
        if mol.charge != int(mol.charge):
            raise ValueError('external DRACO needs an integer charge')
        charge = int(mol.charge)
        step = self.step
        args = (self.executable, self.solvent, self.model, self.charges, z)
        timeout = self.timeout

        def radii(y):
            return _draco_external.evaluate(*args, y, charge, timeout)

        @lru_cache(maxsize=1)
        def jacobian():
            out = np.empty(x.shape+(len(z),))
            for i in np.ndindex(x.shape):
                d = np.zeros_like(x)
                d[i] = step
                out[i] = (8*(radii(x+d)-radii(x-d))-(radii(x+2*d)-radii(x-2*d)))/(12*step)
            return out

        def pullback(bar):
            bar = np.asarray(bar, dtype=float)
            if bar.shape != z.shape or not np.isfinite(bar).all():
                raise ValueError('expected one finite radius derivative per atom')
            return jacobian() @ bar

        return radii(x), pullback


@dataclass(frozen=True)
class _CDS:
    solvent: str

    def __call__(self, mol, *, gradient=False):
        # PySCF returns both in one pass. MOIST caches them per geometry.
        energy, grad = _cds(mol, self.solvent)
        return dict(energy=energy, gradient=grad)


def attach(mf, solvent='water', model='cpcm', *, eps=None, data=None,
           charges='eeq', executable=None, xtb=None, tblite=None, step=1e-3, **settings):
    """Attach DRACO to a molecular mean field, including CDS for SMD.

    The default is analytic EEQ with the external parameter file of
    ``Draco.from_archive``. For CEH-v2 with analytic charge response use
    ``charges='native-ceh'``. For external CEH, supply ``xtb`` or set
    ELECTROLITES_XTB. Alternatively ``tblite`` selects the higher-precision
    0.8.0 CLI. Both use ``mf.mol.spin``. Passing ``executable``
    instead selects ``ExternalDraco`` for the entire radius calculation.
    ``step`` is the numerical CEH or external radius displacement in bohr.

    The default dielectric is the PySCF SMD descriptor for all models.
    Provide ``eps`` to compare with a particular C-PCM solvent table.
    The defaults are 194-point iSwiG spheres and point coupling.
    Additional settings (e.g. ``cavity='DROP'``) go to ``moist.attach``.
    """
    from . import moist
    name, key = _model(model), _solvent(solvent)
    charges = charges.lower()
    if executable is not None:
        if data is not None or xtb is not None or tblite is not None:
            raise ValueError('external DRACO supplies its own parameters and charges')
        radii = ExternalDraco(key, name, charges=charges, executable=executable, step=step)
    else:
        radii = Draco.from_archive(key, name, data=data, charges=charges,
                                   xtb=xtb, tblite=tblite, step=step)
    if eps is None:
        eps = pyscf_smd.solvent_db[key][5]
    if name == 'smd':
        if 'nonelectrostatic' in settings:
            raise ValueError('SMD already includes its own CDS contribution')
        settings['nonelectrostatic'] = _CDS(key)
    settings.setdefault('cavity', 'ISWIG')
    settings.setdefault('lebedev_order', 23)
    settings.setdefault('point_potential', True)
    method = 'COSMO' if name == 'cosmo' else 'C-PCM'
    return moist.attach(mf, method, eps, radii=radii, **settings)
