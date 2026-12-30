"""CUDA correlations and retarded Fourier scans for :mod:`electrolites.asa`.

Oscillator labels, quadrature control and small surface parameters are host
data. All time-dependent tables and complex amplitudes live on the device.
"""
import cupy as cp
import numpy as np

from . import _asa_modes as modes


def _inverse_log(matrices):
    """Batched inverses and analytic log determinants of I ± ZD.

    I ± ZD are strictly accretive. D is contractive. In the full thermal
    trace D is orthogonal, but the populated leg has |z| < 1 and the cross
    block is nonsingular. Thus all unpivoted Schur pivots have positive
    real part, including along Z -> sZ, 0 <= s <= 1. Their log sum starts
    at zero and preserves the branch through every winding of det(I ± ZD).
    A principal log of the product can flip the sign of the propagator.
    """
    matrices = cp.ascontiguousarray(matrices, dtype=cp.complex128)
    count, n, cols = matrices.shape
    if n != cols or not n or not count:
        raise ValueError('expected a nonempty batch of square oscillator matrices')
    handle = cp.cuda.device.get_cublas_handle()
    blas = cp.cuda.cublas
    offsets = cp.arange(count, dtype=cp.uintp)*cp.uintp(matrices.strides[0])
    ptr = offsets+cp.uintp(matrices.data.ptr)
    info = cp.empty(count, dtype=cp.int32)
    # The C-contiguous input is factored as its transpose. A null pivot
    # pointer disables row exchanges. The inverse has the same layout.
    blas.zgetrfBatched(handle, n, ptr.data.ptr, n, 0, info.data.ptr, count)
    pivots = matrices.diagonal(axis1=1, axis2=2)
    logdet = cp.log(pivots).sum(axis=1)
    failed = (info != 0) | (pivots.real <= 0.).any(axis=1)
    inverse = cp.empty_like(matrices)
    dest = offsets+cp.uintp(inverse.data.ptr)
    blas.zgetriBatched(handle, n, ptr.data.ptr, n, 0, dest.data.ptr, n, info.data.ptr, count)
    if bool((failed | (info != 0)).any()):
        raise np.linalg.LinAlgError('singular or non-accretive ASA oscillator propagator')
    return inverse, logdet


def _gaussian(z, matrix, b, log_c2):
    """Sum paired Hermite generating functions, retaining both inverses."""
    samples, n = z.shape
    zd = z[:, :, None]*matrix
    eye = cp.eye(n)
    mats = cp.stack((eye-zd, eye+zd)).reshape(2*samples, n, n)
    inverse, logs = _inverse_log(mats)
    minus, plus = inverse[:samples], inverse[samples:]
    mean = (minus @ (z*b)[:, :, None])[:, :, 0]
    vacuum = cp.exp(log_c2 + mean @ b - .5*(logs[:samples]+logs[samples:]))
    return vacuum, mean, minus, plus


def _absorption(ground, excited, k, overlap, kt, moments):
    """Analytic trace over *all* initial levels, with optional affine dipoles."""
    q = np.exp(-ground/kt) if kt else np.zeros_like(ground)
    if moments is not None:
        mu, deriv = moments
    if overlap is None:
        freq, k, q = map(cp.asarray, (ground, k, q))
        if moments is not None:
            mu, deriv = map(cp.asarray, moments)

        def parallel(t):
            z = cp.exp(-1j*cp.outer(t, freq))
            delta = z-1.
            vacuum = cp.exp((delta+q*delta.conj()) @ (.5*k*k/(1.-q)))
            if moments is not None:
                zg = q*z.conj()
                mean = (1.+(zg-z)/(1.-q))*(.5*k)
                cov = .5*(zg+z)/(1.-q)
                field = mu+mean @ deriv
                vacuum *= (field*field).sum(axis=1)+cov @ (deriv*deriv).sum(axis=1)
            return vacuum[:, None]

        return parallel

    a2, cross, d2, a, b, log_c2 = overlap
    matrix = cp.asarray(np.block([[a2, cross], [cross.T, d2]]))
    bias = cp.asarray(np.r_[a, b])
    freq = cp.asarray(np.r_[ground, -excited])
    log_c2 += np.log1p(-q).sum()
    q = cp.asarray(q)
    if moments is not None:
        origin = cp.asarray(mu+a @ deriv/np.sqrt(2.))
        linear = np.vstack((np.eye(len(a))+a2, cross.T)) @ deriv/np.sqrt(2.)
        metric = cp.asarray((linear @ linear.T).ravel())
        linear = cp.asarray(linear)

    def mixed(t):
        z = cp.exp(1j*cp.outer(t, freq))
        z[:, :len(q)] *= q
        vacuum, mean, minus, plus = _gaussian(z, matrix, bias, log_c2)
        if moments is not None:
            field = origin+mean @ linear
            cov = .5*(minus+plus)*z[:, None, :]
            # Both vertices carry the same time phase, with no conjugation.
            vacuum *= (field*field).sum(axis=1)+cov.reshape(len(t), -1) @ metric
        return vacuum[:, None]

    return mixed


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
            return _absorption(ground, excited, k, overlap, kt, moments)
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


def fourier(detuning):
    """Prepare a complex transform on the requested frequencies without binning."""
    x = cp.asarray(detuning)
    m = len(x)
    step = (detuning[-1]-detuning[0])/max(1, m-1)
    uniform = m >= 64 and np.allclose(np.diff(detuning), step, rtol=1e-11, atol=1e-10)

    def accumulate(value, t, corr, width):
        # GEMM is faster on modest grids. Cap each temporary phase array at
        # 64 MiB. For long uniform scans use a chirp transform on each of the
        # 16 uniform Gauss node series, restoring the block's full time offset.
        if not uniform or m*len(t) < 262144:
            block = max(1, 4194304//t.size)
            for start in range(0, m, block):
                sl = slice(start, start+block)
                value[sl] += cp.exp(1j*cp.outer(x[sl], t.ravel())) @ corr
            return
        from cupyx.scipy.signal import ZoomFFT

        series = corr.reshape(*t.shape, -1)
        for start in range(0, m, 8192):
            sl = slice(start, start+8192)
            count, lo = len(x[sl]), detuning[start]
            transform = ZoomFFT(len(t), [-lo, -lo-count*step], m=count, fs=2*np.pi/width)
            phase = cp.exp(1j*cp.outer(x[sl], t[0]))
            block = max(1, 4194304//((len(t)+count)*t.shape[1]))
            for col in range(0, corr.shape[1], block):
                part = slice(col, col+block)
                z = transform(series[:, :, part], axis=0)
                value[sl, part] += (z*phase[:, :, None]).sum(axis=1)

    return accumulate
