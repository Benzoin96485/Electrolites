"""DRACO: cavity radii that depend on the charges and coordination of the atoms.

R_I = R0_I {1 + erf[a (q_I + k q_I CN_I - b)]} with EEQ charges and the GFN2-xTB
coordination numbers (Plett et al. 2024, Wittmann et al. 2025). ``Draco`` is
used as ``moist.attach(mf, 'C-PCM', eps, radii=Draco(parameters))``; energies and
gradients contain the response of the radii. The element parameters a, b, k are
an input: neither the article nor its supporting information prints them. ``docs/M6_DRACO.md``.
"""
import numpy as np
from pyscf.data import nist
from pyscf.data.elements import charge as nuclear_charge
from pyscf.solvent import smd as pyscf_smd
from pyscf.solvent.pcm import modified_Bondi
from scipy.special import erf

from . import _eeq

#: solvents with a smaller Abraham acidity change the radius of oxygen
ACIDITY = .43
#: H, C, N, O, F, S, Cl, Br: the elements that the article scales
SCALED = (1, 6, 7, 8, 9, 16, 17, 35)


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
        self.table = np.asarray(1.2*modified_Bondi if table is None else table, dtype=float)
        self.acidity, self.charges = acidity, charges

    def __call__(self, mol):
        """Radii (bohr) and the function from dE/dR to the nuclear gradient (atoms, 3)."""
        return self.evaluate([nuclear_charge(e) for e in mol.elements], mol.atom_coords(),
                             mol.charge)

    def evaluate(self, z, x, charge=0):
        z = _eeq.check(z)
        missing = sorted((set(z.tolist()) & set(SCALED))-set(self.parameters))
        if missing:
            raise ValueError(f'no DRACO parameters for the elements {missing}; '
                             'None keeps a static radius')
        rows = [self.parameters.get(i) for i in z.tolist()]
        a, b, k = np.array([(0., 0., 0.) if p is None else p[:3] for p in rows]).T
        q, q_pull = self.charges(z, x, charge)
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
            bar = np.asarray(bar)*slope
            return q_pull(bar*(1.+k*cn))+cn_pull(bar*q*k)
        return r0*f, pullback


def smd(mol, solvent):
    """Ingredients of SMD for a solvent of PySCF's table.

    Returns the dielectric constant and acidity, the static radii (bohr) by nuclear
    charge, and the CDS energy and gradient. DRACO changes the electrostatic part only.
    The radii are those of the original SMD for DRACO: oxygen has 1.52 Angstrom in all
    solvents, because the term with c replaces the solvent dependence of SMD.
    """
    if solvent not in pyscf_smd.solvent_db:
        raise ValueError(f'no SMD descriptors for the solvent {solvent}')
    model = pyscf_smd.SMD(mol)
    model.solvent = solvent
    acidity, eps = (pyscf_smd.solvent_db[solvent][i] for i in (2, 5))
    energy, gradient = pyscf_smd.get_cds_legacy(model)
    table = pyscf_smd.smd_radii(ACIDITY)
    # PySCF has the later SMD18 values for these two elements.
    table[35], table[53] = 3.06/nist.BOHR, 1.98/nist.BOHR
    return {'eps': eps, 'acidity': acidity, 'table': table,
            'e_cds': energy, 'grad_cds': gradient}
