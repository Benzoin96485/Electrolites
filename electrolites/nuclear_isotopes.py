"""Site-resolved ground-state nuclear spin and magnetic constants."""
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from math import isfinite
from numbers import Integral, Real

from pyscf.data.elements import charge
from pyscf.data.nucprop import ISOTOPE_GYRO

__all__ = ['Isotope', 'lookup', 'select']


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


def _number(x):
    return isinstance(x, Real) and not isinstance(x, bool) and isfinite(x)


@dataclass(frozen=True)
class Isotope:
    """Nuclear charge Z, mass number A, spin I, g factor and signed Q in barn.

    Q=None denotes missing data. The magnetic moment in nuclear
    magnetons is I*g_N. This describes the ground state of the nucleus.
    """
    Z: int
    A: int
    I: float
    g_N: float
    Q: float | None = None

    def __post_init__(self):
        if not (_integer(self.Z) and _integer(self.A) and 0 < self.Z <= self.A):
            raise ValueError('expected positive integral Z and A with Z <= A')
        if not _number(self.I) or self.I < 0 or (2*self.I-self.A) % 2 != 0:
            raise ValueError('spin must be nonnegative with the mass-number parity')
        if self.A % 2 == 0 and self.Z % 2 == 0 and self.I != 0:
            raise ValueError('expected a spin-zero even-even nuclear ground state')
        if not _number(self.g_N) or (self.I == 0 and self.g_N != 0):
            raise ValueError('invalid nuclear g factor')
        if self.Q is not None and not _number(self.Q):
            raise ValueError('expected a finite signed Q in barn')
        if self.I < 1:
            if self.Q:
                raise ValueError('Q must vanish below spin one')
            object.__setattr__(self, 'Q', 0.)

    @property
    def moment(self):
        return self.I*self.g_N


@lru_cache(maxsize=1)
def _table():
    """Read the additional mass numbers distributed with PySCF at run time."""
    path = files('pyscf.data').joinpath('nuclear_g_factor.dat')
    if not path.is_file():
        raise FileNotFoundError('PySCF nuclear_g_factor.dat unavailable. Supply Isotope records.')
    table = {}
    for line in path.read_text(encoding='utf8').splitlines():
        if not line.strip() or line.lstrip().startswith('%'):
            continue
        z, a, _, _, _, spin, g, _, q = line.split()
        z, a = int(z), int(a)
        if a <= 0 or float(spin) < 0:
            continue
        if (z, a) in table:
            raise ValueError(f'duplicate isotope entry Z={z} A={a}')
        table[z, a] = float(spin), float(g), None if q.lower() == 'nan' else float(q)
    # PySCF 2.13.0's supplemental data have I=3 for 14C. The evaluated
    # ENSDF decay record specifies J^pi=0+ for the parent ground state.
    table[6, 14] = (0., 0., 0.)
    return table


def lookup(element, mass=None):
    """Resolve a mass number or the first magnetic isotope in PySCF."""
    try:
        z = charge(element) if isinstance(element, str) else element
    except (KeyError, RuntimeError) as err:
        raise ValueError(f'unknown element {element!r}') from err
    if not _integer(z) or not 0 < z <= 118:
        raise ValueError('expected a real element')
    if mass is None:
        if z >= len(ISOTOPE_GYRO) or not ISOTOPE_GYRO[z][0][0]:
            raise ValueError(f'missing default magnetic isotope for Z={z}')
        mass = ISOTOPE_GYRO[z][0][0]
    if not _integer(mass) or mass <= 0:
        raise ValueError('expected a positive integer mass number')
    key = int(z), int(mass)
    if key not in _table():
        raise ValueError(f'missing isotope Z={z} A={mass}. Supply an explicit Isotope.')
    return Isotope(*key, *_table()[key])


def _check_site(mol, atom, record):
    z = int(mol.atom_charge(atom)+mol.atom_nelec_core(atom))
    if record.Z != z:
        raise ValueError(f'isotope does not match atom {atom} (Z={z})')
    return record


def select(mol, masses=None, *, atoms=None):
    """Return an ordered atom-to-Isotope mapping for magnetic properties.

    Keys in masses are zero-based atom indices or element symbols. The
    atom key takes precedence. Values are mass numbers or Isotope records.
    All selected atoms are included, using the default magnetic isotope
    at each unspecified site. Ghost centers are excluded by default.
    This does not change nuclear masses, charges or sizes in the SCF.
    """
    if masses is None:
        masses = {}
    if not isinstance(masses, Mapping):
        raise TypeError('masses must map atom indices or symbols to isotopes')
    sites = {i: mol.atom_pure_symbol(i) for i in range(mol.natm) if mol.atom_charge(i)}
    for key in masses:
        if not ((_integer(key) and key in sites)
                or (isinstance(key, str) and key in sites.values())):
            raise ValueError(f'unknown isotope site or symbol {key!r}')
    out = {}
    for i in sites if atoms is None else atoms:
        if not _integer(i) or i not in sites or i in out:
            raise ValueError('select distinct real atom indices')
        value = masses.get(i, masses.get(sites[i]))
        if isinstance(value, Isotope):
            out[int(i)] = _check_site(mol, i, value)
        else:
            out[int(i)] = lookup(sites[i], value)
    return out


def _magnetic(mol, k, g_factors):
    """Retain the old numeric override and the isotope label of a record."""
    label = mol.atom_pure_symbol(k)
    z = int(mol.atom_charge(k)+mol.atom_nelec_core(k))
    value = g_factors.get(k, g_factors.get(label)) if g_factors else None
    if isinstance(value, Isotope):
        _check_site(mol, k, value)
        return value.A, value.g_N
    iso, _, default = ISOTOPE_GYRO[z][0]
    if g_factors and (k in g_factors or label in g_factors):
        return iso, value
    return iso, default
