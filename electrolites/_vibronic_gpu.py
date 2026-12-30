"""Shared CUDA propagation and quadrature for harmonic spectra and ASA."""
import cupy as cp
import numpy as np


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
        raise np.linalg.LinAlgError('singular or non-accretive oscillator propagator')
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


def _products(origin, linear, paired, diagonal):
    """Prepare affine operators and their connected second moments.

    Pairing retains the signed electric/magnetic interference as a third
    channel. Both vertices carry the same complex time phase. The moment
    coefficients have already been split into real Cartesian components.
    """
    if paired:
        d, m = np.hsplit(linear, 2)
        pairs = ((d, d), (m, m), (d, m))
    else:
        pairs = ((linear, linear),)
    metric = np.column_stack([(a*b).sum(axis=1) if diagonal else (a @ b.T).ravel()
                              for a, b in pairs])
    origin, linear, metric = map(cp.asarray, (origin, linear, metric))

    def product(mean, cov):
        values = origin+mean @ linear
        if paired:
            a, b = cp.hsplit(values, 2)
            squares = cp.column_stack(((a*a).sum(axis=1), (b*b).sum(axis=1), (a*b).sum(axis=1)))
        else:
            squares = (values*values).sum(axis=1, keepdims=True)
        return squares+cov.reshape(len(mean), -1) @ metric

    return product


def trace(ground, excited, k, mu, overlap, deriv, kt, *, paired=False, absorption_only=False):
    """Prepare thermal absorption and emission traces for all time blocks.

    ASA needs only the absorption column. ESD integrates both directions,
    with additional vacuum columns for the constant-dipole decomposition.
    """
    strength = mu @ mu
    if overlap is None:
        freq, k = cp.asarray(ground), cp.asarray(k)
        q = cp.asarray(np.exp(-ground/kt) if kt else np.zeros_like(ground))
        if deriv is not None:
            products = _products(mu, deriv, paired, True)

        def parallel(t):
            z = cp.exp(-1j*cp.outer(t, freq))
            delta = z-1.
            vacuum = cp.exp((delta+q*delta.conj()) @ (.5*k*k/(1.-q)))
            if deriv is None:
                fc = vacuum*strength
                return fc[:, None] if absorption_only else cp.column_stack((fc, fc.conj()))

            def moment(zg, ze):
                return products((1.+(zg-ze)/(1.-q))*(.5*k), .5*(zg+ze)/(1.-q))

            absorption = vacuum[:, None]*moment(q*z.conj(), z)
            if absorption_only:
                return absorption
            emission = vacuum.conj()[:, None]*moment(z.conj(), q*z)
            return cp.column_stack((absorption, emission, vacuum, vacuum.conj()))

        return parallel

    a2, cross, d2, a, b, log_c2 = overlap
    matrix = cp.asarray(np.block([[a2, cross], [cross.T, d2]]))
    bias = cp.asarray(np.r_[a, b])
    freq = cp.asarray(np.r_[ground, -excited])
    if deriv is not None:
        origin = mu+a @ deriv/np.sqrt(2.)
        linear = np.vstack((np.eye(len(a))+a2, cross.T)) @ deriv/np.sqrt(2.)
        products = _products(origin, linear, paired, False)

    thermal = []
    for f in ((ground,) if absorption_only else (ground, excited)):
        q = np.exp(-f/kt) if kt else np.zeros_like(f)
        thermal.append((cp.asarray(q), log_c2+np.log1p(-q).sum()))

    def mixed(t):
        phase = cp.exp(1j*cp.outer(t, freq))
        signals, vacua = [], []
        for col, (q, weight) in enumerate(thermal):
            # Emission populates the excited leg but retains the sign of
            # the photon frequency and the same ground-coordinate dipole.
            z = phase if absorption_only else phase.copy()
            z[:, col*len(q):(col+1)*len(q)] *= q
            vacuum, mean, minus, plus = _gaussian(z, matrix, bias, weight)
            if deriv is None:
                signals.append((vacuum*strength)[:, None])
            else:
                cov = .5*(minus+plus)*z[:, None, :]
                signals.append(vacuum[:, None]*products(mean, cov))
                vacua.append(vacuum)
        return signals[0] if absorption_only else cp.column_stack(signals+vacua)

    return mixed


# The first and third photon moments need j_l(x), l=0,...,3. Upward
# recurrence loses digits near zero. Use the regular Taylor series
# x^l/(2l+1)!! times sum_r (-x^2/2)^r / [r! (2l+3)...(2l+2r+1)].
spherical_jn = cp.ElementwiseKernel(
    'float64 x', 'float64 j0, float64 j1, float64 j2, float64 j3', r"""
    if (fabs(x) < 2.) {
        double j[4], prefactor = 1.;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            double series = 1.;
            #pragma unroll
            for (int r = 14; r > 0; --r)
                series = 1.-x*x*series/(2*r*(2*l+2*r+1));
            j[l] = prefactor*series;
            prefactor *= x/(2*l+3);
        }
        j0 = j[0]; j1 = j[1]; j2 = j[2]; j3 = j[3];
    } else {
        double s, c;
        sincos(x, &s, &c);
        j0 = s/x;
        j1 = (j0-c)/x;
        j2 = 3.*j1/x-j0;
        j3 = 5.*j2/x-j1;
    }
    """, 'vibronic_spherical_jn')


def density(transform, t, corr, width, points):
    """Accumulate bounded Fourier blocks with absolute node phases."""
    value = cp.zeros((points, corr.shape[1]), dtype=cp.complex128)
    series = corr.reshape(*t.shape, -1)
    for start in range(0, len(t), 8192):
        sl = slice(start, start+8192)
        transform(value, t[sl], series[sl].reshape(-1, corr.shape[1]), width)
    return value.real
