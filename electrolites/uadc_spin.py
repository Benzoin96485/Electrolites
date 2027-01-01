"""Spin-square matrices for complete spin-conserving ADC(2) windows.

Use analyze on a solved molecular UHF adc_ee or adc_charged result.
See docs/M3_UADC_SPIN.md and docs/M3_UADC_ION_SPIN.md.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from . import adc_configurations, uadc_population
from ._population import host
from ._uadc_spin import Space, charged_amplitudes

__all__ = ['Group', 'analyze']


@dataclass(frozen=True)
class Group:
    """Separate perturbation orders in a complete spectral subspace.

    matrix is in the signed solver basis. Its eigenvalues and mean
    do not depend on an orthogonal choice of basis within the group.
    Energies are in hartree and spin operators use hbar=1.
    """

    indices: tuple
    energies: tuple
    reference_s2: float
    projection: np.ndarray
    bare: np.ndarray
    first: np.ndarray
    second: np.ndarray

    @property
    def matrix(self):
        """Effective S² to order 2/1/0 in the primary/secondary blocks."""
        return self.bare+self.first+self.second

    @property
    def eigenvalues(self):
        """Principal values inside the chosen span, in ascending order."""
        return np.linalg.eigvalsh(self.matrix)

    @property
    def mean(self):
        """Trace of the effective spin operator divided by group size."""
        return float(np.trace(self.matrix)/len(self.indices))

    @property
    def by_projection(self):
        """Principal spin-square values separated by conserved M_s."""
        values, vectors = np.linalg.eigh(self.projection)
        ms = np.rint(2.*values)/2.
        if (not np.allclose(ms, values, atol=1.e-7, rtol=0.)
                or not np.allclose(self.matrix @ self.projection,
                                   self.projection @ self.matrix, atol=1.e-7, rtol=0.)):
            raise ValueError('the selected space does not conserve spin projection')
        result = {}
        for m in np.unique(ms):
            q = vectors[:, ms == m]
            result[float(m)] = np.linalg.eigvalsh(q.T @ self.matrix @ q)
        return result

    def excess(self, spin):
        """Return each principal value minus the target S(S+1)."""
        if (not isinstance(spin, Real) or isinstance(spin, bool) or not np.isfinite(spin)
                or spin < 0 or not float(2*spin).is_integer()):
            raise ValueError('specify a nonnegative integer or half-integer spin S')
        m = abs(np.linalg.eigvalsh(self.projection))
        if (np.any(m > spin+1.e-7)
                or np.any(abs(spin-m-np.rint(spin-m)) > 1.e-7)):
            raise ValueError('target spin S is incompatible with the selected spin projection')
        return self.eigenvalues-spin*(spin+1.)


def _batches(groups, doubles):
    """Amortize small tensor contractions without splitting a group."""
    # Up to 16 MiB of doubles per batch, or a complete multiplet if larger.
    width = min(8, max(1, (2**21)//doubles))
    batch, count = [], 0
    for group in groups:
        if batch and count+len(group) > width:
            yield batch
            batch, count = [], 0
        batch.append(group)
        count += len(group)
    if batch:
        yield batch


def analyze(adc, indices=None):
    """Evaluate spin contamination for UHF ADC(2) EE, IP or EA roots.

    The default includes all computed roots. Zero-based indices select
    whole groups in the independently counted spectrum. Selecting more
    than one member of a group returns that group just once. The signed
    matrix is in increasing root order. A complete set of original UHF
    orbitals and full property amplitudes are required. Charged spin
    analysis rebuilds second-order doubles with the original fit and
    correlation mask. CVS-EE and CVS-IP use the full active vectors.
    """
    xp, es, _, _ = uadc_population._backend(adc, allow_ee_df=True, allow_charged_df=True)
    neutral = es.method_type == 'ee'
    if not neutral and not hasattr(adc, 'pole_groups'):
        raise ValueError('use adc_charged.solve for a complete charged window')
    if es.with_df is not adc.with_df:
        raise ValueError('density fitting changed after the ADC solve')
    _, _, groups = adc_configurations._validated(adc, indices)
    space = Space(adc, xp)
    if neutral:
        space.amplitudes(es.t1, es.t2)
        doubles = (space.occ*space.vir)**2
    else:
        space.amplitudes(*charged_amplitudes(adc, xp))
        doubles = space.occ*space.vir*(space.occ if es.method_type == 'ip' else space.vir)
    results = []
    for batch in _batches(groups, doubles):
        selected = tuple(i for group in batch for i in group)
        if neutral:
            blocks = (np.eye(len(selected))*space.ms, *map(host, space.neutral(selected)))
        else:
            blocks = tuple(map(host, space.charged(selected)))
        if not all(np.isfinite(array).all() for array in blocks):
            raise ArithmeticError('nonfinite ADC(2) spin-square matrix')
        offset = 0
        for group in batch:
            part = slice(offset, offset+len(group))
            offset += len(group)
            values = (array[part, part].copy() for array in blocks)
            energies = tuple(map(float, adc.E[list(group)]))
            result = Group(group, energies, space.reference, *values)
            if not neutral:
                # Only the multiplicities of both channels are fixed.
                # Individual columns may mix them within a degenerate span.
                shift = .5 if es.method_type == 'ea' else -.5
                labels = [adc.spin_channels[i] for i in group]
                expected = sorted(space.ms+(shift if s == 'alpha' else -shift) for s in labels)
                if (set(labels)-{'alpha', 'beta'}
                        or not np.allclose(np.linalg.eigvalsh(result.projection),
                                           expected, atol=1.e-7, rtol=0.)):
                    raise ValueError('the charged spin projections disagree with the pole counts')
            results.append(result)
    return tuple(results)
