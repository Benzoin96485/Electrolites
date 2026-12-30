"""CUDA correlations and retarded Fourier scans for :mod:`electrolites.asa`.

Oscillator labels, quadrature control and small surface parameters are host
data. All time-dependent tables and complex amplitudes live on the device.
"""
import cupy as cp
import numpy as np

from . import _asa_modes as modes
from ._vibronic_gpu import _gaussian, fourier, trace

__all__ = ['correlation', 'fourier']


_laguerre = cp.ElementwiseKernel(
    'raw complex128 linear, raw float64 argument, raw int32 levels, raw int32 changes, '
    'int32 samples, int32 modes, int32 paths', 'complex128 value', r"""
    const int row = i/samples, t = i%samples;
    value = 1.;
    for (int j = 0; j < modes; ++j) {
        const int n = levels[(row/paths)*modes+j], m = changes[(row%paths)*modes+j];
        if (!(n || m)) continue;
        const double x = argument[j*samples+t];
        double prev = 0., p = 1.;
        for (int a = 0; a < n; ++a) {
            const double next = ((2*a+1+m-x)*p-(a+m)*prev)/(a+1);
            prev = p;
            p = next;
        }
        value *= p;
        for (int a = 1; a <= m; ++a)
            value *= linear[j*samples+t]/sqrt(double(n+a));
    }
    """, 'asa_laguerre')


def _parallel(block, k):
    changes = [np.bincount(lower+upper, minlength=block.modes) for lower, upper in block.paths]
    levels = cp.asarray(block.levels, dtype=cp.int32)
    changes = cp.asarray(changes, dtype=cp.int32)
    k = cp.asarray(k)

    def evaluate(z):
        x = 1.-z
        vacuum = cp.exp(x @ (-.5*k*k))
        linear = cp.ascontiguousarray((x*(k/np.sqrt(2.))).T)
        argument = cp.ascontiguousarray((x.real*(k*k)).T)
        y = _laguerre(linear, argument, levels, changes, len(z), len(k), len(changes),
                      size=len(z)*len(block.channels))
        return y.reshape(-1, len(z))*vacuum

    return evaluate


# One row per normalized Hermite derivative, parallel over all rows of the
# same degree and all quadrature times. The final sparse contraction for HT
# uses the same reduction with time-independent Cartesian weights.
_reduce = cp.ElementwiseKernel(
    'raw complex128 coeff, raw complex128 basis, raw int32 offsets, raw int32 parent, '
    'raw int32 coordinate, raw float64 weight, int32 first, int32 samples, bool hermite',
    'complex128 value', r"""
    const int row = first+i/samples, t = i%samples;
    value = 0.;
    for (int p = offsets[row]; p < offsets[row+1]; ++p) {
        complex<double> term = coeff[parent[p]*samples+t];
        if (hermite) term *= basis[coordinate[p]*samples+t];
        value += weight[p]*term;
    }
    """, 'asa_hermite_reduce')


def _hermite(block, overlap):
    """Pack the CPU occupation plan once for all time panels and refinements."""
    a2, cross, d2, a, b = map(cp.asarray, overlap[:5])
    n, log_c2 = len(b), overlap[5]
    steps, columns = block.plan
    # Each sparse entry selects a lower-degree coefficient and one of
    # [linear, same leg (flattened), opposite legs (flattened)] per time.
    degree, offsets, indices, coordinates, weights = [0], [0], [], [], []
    for i, parent, scale, terms in steps:
        degree.append(degree[parent]+1)
        indices.append(parent)
        coordinates.append(i % n)
        weights.append(scale)
        for j, factor, p in terms:
            indices.append(p)
            coordinates.append(n+(i % n)*n+j % n+(i//n != j//n)*n*n)
            weights.append(scale*factor)
        offsets.append(len(indices))
    boundaries = np.flatnonzero(np.diff(degree)).tolist()+[len(steps)]
    plan = (cp.asarray(offsets, dtype=cp.int32), cp.asarray(indices, dtype=cp.int32),
            cp.asarray(coordinates, dtype=cp.int32), cp.asarray(weights))
    if block.components == 1:
        selected = cp.asarray(columns)
    else:
        contract = block.contract
        # Fold the oscillator gather into the ordered dipole contraction.
        contract_plan = (cp.asarray(contract.indptr, dtype=cp.int32),
                         cp.asarray(columns[contract.indices], dtype=cp.int32),
                         plan[2], cp.asarray(contract.data))

    def evaluate(z):
        vacuum, mean, minus, plus = _gaussian(z, d2, b, log_c2)
        linear = a+mean @ cross.T
        same = a2+cross @ (.5*(minus-plus)*z[:, None, :]) @ cross.T
        opposite = cross @ (.5*(minus+plus)*z[:, None, :]) @ cross.T
        samples = len(z)
        basis = cp.ascontiguousarray(cp.concatenate(
            (linear, same.reshape(samples, -1), opposite.reshape(samples, -1)), axis=1).T)
        coeff = cp.empty((len(steps)+1, samples), dtype=cp.complex128)
        coeff[0] = vacuum
        for first, stop in zip(boundaries, boundaries[1:]):
            out = coeff[first+1:stop+1].ravel()
            _reduce(coeff.ravel(), basis.ravel(), *plan, first, samples, True, out)
        if block.components == 1:
            return coeff[selected]
        result = _reduce(coeff.ravel(), basis.ravel(), *contract_plan, 0, samples, False,
                         size=contract.shape[0]*samples)
        return result.reshape(-1, samples)

    return evaluate


def correlation(ground, excited, k, squeeze, pairs, overlap, kt, moments):
    """Prepare a callable mapping CuPy time samples to complex amplitudes."""
    from ._asa_profiles import _correlation

    if not isinstance(pairs, modes.Transitions):
        if kt or overlap is not None or moments is not None:
            mu, deriv = (np.ones(1), None) if moments is None else moments
            return trace(ground, excited, k, mu, overlap, deriv, kt, absorption_only=True)
        if squeeze is not None:
            squeeze = cp.asarray(squeeze)
        if pairs is not None:
            pairs = tuple(map(cp.asarray, pairs))
        excited, k = map(cp.asarray, (excited, k))
        return lambda t: _correlation(t, excited, k, squeeze, pairs, xp=cp)

    weight = cp.asarray(np.broadcast_to(pairs.weight, (len(pairs.levels), len(pairs.paths))).ravel())
    phase = pairs.shift if overlap is None else pairs.energy[:, None]+pairs.shift
    phase = cp.asarray(np.broadcast_to(phase, (len(pairs.levels), len(pairs.paths))).ravel())
    freq = cp.asarray(excited)
    evaluate = _parallel(pairs, k) if overlap is None else _hermite(pairs, overlap)

    def resolved(t):
        values = evaluate(cp.exp(-1j*cp.outer(t, freq)))
        initial = weight[:, None]*cp.exp(1j*cp.outer(phase, t))
        values.reshape(-1, pairs.components, len(t))[:] *= initial[:, None, :]
        return values.T

    return resolved
