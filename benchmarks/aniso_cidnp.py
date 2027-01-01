"""Reproduce FAD field profiles and independent checks in docs/M3_ANISO_CIDNP.md."""
import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from electrolites.aniso_cidnp import CIDNP, FlexibleBiradical
from electrolites.aniso_endor import MUB_MHZ_T

# Archive order is different from the numbered curves in Fig. 7.
_MODEL = 'FEGA'
_INTERPOLATED = 'JLMK'
_RESIDUAL = 'NPQO'
_SCORE = 'RTUS'


def _verify(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('use the exact FAD source version in the method note')


def nmr(path):
    """Read the authors' processed light-on and dark proton spectra."""
    _verify(path, '5cde6d78c3b2f759109e1005383c5ebfa974c47eeae3b29bac86339a568d5d78')
    with ZipFile(path) as z:
        spectra = []
        for i, nc in ((11, -5), (12, -6)):
            raw = z.read(f'20191113/{i}/pdata/1/1r')
            spectra.append(np.frombuffer(raw, '<i4')*2.**nc)
    spectra = np.array(spectra)
    ppm = 9.998501-4000./400.13*np.arange(32768)/32768
    for name, center in [('A8', 8.355), ('A2', 7.984), ('F8', 2.368)]:
        x = abs(ppm-center)
        base = spectra[:, (x > .028) & (x < .043)].mean(axis=1)
        for half in (.01, .015, .02):
            dark, light = spectra[:, x < half].mean(axis=1)-base
            print(name, 'half width/ppm, dark, light, fractional difference',
                  half, dark, light, (light-dark)/dark)


def _column(raw, key):
    """Only for the verified OPJ, with tagged 10-byte numerical cells."""
    i = raw.index(key.encode('ascii')+b'\0')
    size = int.from_bytes(raw[i+60:i+64], 'little')
    if size % 10 or raw[i+64] != 10:
        raise ValueError('unexpected Origin column layout')
    a = np.ndarray((size//10,), '<f8', buffer=raw, offset=i+67, strides=(10,))
    return a[a != -1.23456789e-300]


def _marks(path, grid, curves, fields, a8, alternate):
    """Identify columns by comparing markers and colored strokes to Fig. 7a."""
    from pypdf import PdfReader
    _verify(path, '4bca1f17c97e5a7bd659dfcf0bd8f16b815ccca542c1941c0aadae09c412eb41')
    rgb = np.array(PdfReader(str(path)).pages[6].images[1].image.convert('RGB'))
    crop = rgb[110:702, 310:1200].astype(int)

    def pixels(color):
        y, x = np.where(np.max(abs(crop-color), axis=2) < 16)
        return 310+x, 110+y

    def axis(field):
        return 321.+346.875*np.log10(field)  # axis calibrated in gauss

    colors = [(0, 24, 189), (0, 0, 0), (49, 173, 107), (255, 0, 255)]
    for i, color in enumerate(colors):
        x, y = pixels(color)
        # Includes black markers, error bars and axes. Count only matches.
        match = [np.mean(abs(y-(160.5-520*np.interp(x, axis(grid), c))) < 7)
                 for c in curves]
        print('Fig7 RGB', color, 'fraction within 7 px of FEGA', np.round(match, 5))
        if np.argmax(match) != i:
            raise ValueError('unexpected color to column mapping')
    x, y = pixels((206, 0, 0))
    centers = [np.median(y[abs(x-p) < 10]) for p in axis(fields[:6])]
    print('first six red centers, predicted B and B@2',
          centers, 160.5-520*a8[:6], 160.5-520*alternate[:6])
    np.testing.assert_allclose(centers, 160.5-520*a8[:6], atol=1.2)


def original(path, *, paper=None, csv=None):
    _verify(path, 'e56a6f6ced9dd6922919de79589e7a76bfda1d5deb837be744f9b5e121ba380d')
    with ZipFile(path) as z:
        raw = z.read('fig.7 lowfield cidnp exp and simulation.opj')

    def data(key):
        return _column(raw, 'Book23_'+key)

    def calc(key):
        return _column(raw, 'Book21_'+key+'@5')

    f = data('A')
    obs = data('B')
    theory = np.array([calc(k) for k in _MODEL])
    grid = calc('D')
    if len(f) != 39 or theory.shape != (4, 1201):
        raise ValueError('unexpected FAD table')
    np.testing.assert_allclose(calc('I'), f[:38])
    np.testing.assert_allclose(calc('N1'), obs[:38], rtol=0., atol=1.e-12)
    for name, column in [('A8', 'B'), ('F8', 'F')]:
        tag = rf'\A149="{name}"\A152="{column}"\A164="Book23"\A166="Sheet1"'
        print('legend bytes', raw.index(tag.encode()), tag)
    if paper:
        _marks(paper, grid, theory, f, obs, data('B@2'))
    extracted = dict(field_gauss=f[:38], A8=obs[:38], alternate=data('B@2')[:38],
                     C=data('C')[:38], F8=data('F')[:38])
    np.testing.assert_allclose(grid[1:-1], 5.*np.arange(1, 1200))
    print('A8 n, minimum field/mT, F8 minimum field/mT',
          len(f), .1*f[obs.argmin()], .1*data('E')[data('F').argmin()])
    for i, (x, y, q) in enumerate(zip(_INTERPOLATED, _RESIDUAL, _SCORE, strict=True)):
        expr = f'sum(col({y})*col({y}));\r\n#$[1:1]'.encode()
        pos = raw.index(expr)
        # Column name in the preceding fixed-size record.
        if raw[pos-69:pos-68] != q.encode():
            raise ValueError('unexpected score column')
        print('formula bytes', pos, repr(expr), 'residual formula bytes',
              raw.index(f'col(N1)-col({x})'.encode()))
        sim = calc(x)
        residual = calc(y)
        np.testing.assert_allclose(residual, obs[:38]-sim, atol=1.e-12)
        score, = calc(q)
        np.testing.assert_allclose(score, residual[0]**2, atol=1.e-14)
        predicted = np.interp(f[:38], grid, theory[i])
        err = obs[:38]-predicted
        print('largest interpolation change, row', np.max(abs(predicted-sim)),
              1+np.argmax(abs(predicted-sim)))
        extracted[x] = sim
        extracted[y] = residual
        extracted[y+'_squared'] = residual**2
        extracted[_MODEL[i]+'_linear'] = predicted
        print('curve', i+1, _MODEL[i], x, y, q, 'published, first squared', score, residual[0]**2,
              'SSE, RMSE', residual @ residual, np.mean(residual**2)**.5,
              'SSE interpolated', err @ err, 'SSE with inverse C^2', np.sum((residual/data('C')[:38])**2),
              'SSE alternative A8', np.sum((data('B@2')[:38]-sim)**2),
              'SSE all 39', residual @ residual+(obs[-1]-theory[i, -1])**2)
    if csv:
        np.savetxt(csv, np.column_stack(list(extracted.values())), delimiter=',',
                   header=','.join(extracted), comments='')
    return grid, theory, f, obs


def distances(path):
    _verify(path, '09ca9b8ba6e82513e399dc6dbcceeb4fe4b013aec6d9760007dec5b4a27e4257')
    with ZipFile(path) as z:
        return [.1*np.loadtxt(z.open(f'distr_{i}.dat')) for i in range(1, 5)]


def fad(r, *, proton=False, g=(2.0034, 2.0035), **changes):
    # Convert the archived angular constants from rad/(us Oe) explicitly.
    # The Fortran source uses separate g-dependent and fixed conversion factors.
    a = 17.6066/(2*np.pi)
    options = dict(g=np.array(g, np.float32).astype(float)*8.7931e4/(2*np.pi*MUB_MHZ_T),
                   hyperfine_mhz=-7*a, nuclear_mhz_t=42.57748 if proton else 0.,
                   contact_per_us=2.e4, escape_per_us=.1, spectator_count=4,
                   spectator_mhz=16.7*a, variance_per_us2=6.1e5, local_tau_us=1.e-6,
                   rotation_tau_us=.0008, noise_mhz_t=1.e4*a,
                   dipole_mhz_nm3=np.sqrt(1.06905e11)/(2*np.pi*1000))
    options.update(changes)
    return FlexibleBiradical(r, 2*2.3e9*a*np.exp(-21.4*r), 20., **options)


def profiles(archive, table, *, backend, full=False, saved=None):
    grid, theory, f, obs = table
    distributions = distances(archive)
    grid[0] = 0.  # The archive uses 0.001 Oe as a log-axis placeholder.
    selected = np.arange(len(grid)) if full else np.r_[0:40, 40:1200:20, 1200]
    fields = np.r_[grid[selected], f]*.0001
    output = {'field_t': fields, 'measurement': obs, 'archive': theory[:, selected]}
    np.testing.assert_array_equal(distributions[2], distributions[0][-78:])
    controls = [('1_other_g', 0, distributions[0], dict(g=(2.0030, 2.0034))),
                ('3_cut103', 2, distributions[0][distributions[0] <= 1.03], {}),
                ('3_last80', 2, distributions[0][-80:], {}),
                ('1_proton', 0, distributions[0], dict(proton=True))]
    for label, k, r, options in [(str(i+1), i, a, {}) for i, a in enumerate(distributions)]+controls:
        model = fad(r, **options)
        res = model.profile(fields, backend=backend, batch_size=1024 if backend == 'gpu' else 128)
        z = res.spin
        norm = -z[:len(selected)].min()
        calc = z[:len(selected)]/norm
        err = calc-theory[k, selected]
        output[label] = z
        print('profile', label, 'cells, max r/nm', len(r), max(r),
              'peak mT', grid[selected][calc.argmin()]*.1,
              'norm', norm, 'RMS, max uniform', np.mean(err[:-1]**2)**.5, np.max(abs(err[:-1])),
              '4.7 T raw, implied, normalized error', z[-1], norm*theory[k, -1], err[-1],
              'SSE vs 38', np.sum((z[-39:-1]/norm-obs[:-1])**2),
              'max conservation error', np.max(abs(res.singlet_yield+res.escape_yield-1.)))
        if label in ('2', '4', '1_other_g', '3_last80'):
            np.testing.assert_allclose(calc[:-1], theory[k, selected[:-1]], atol=1.e-6, rtol=0.)
    if saved:
        np.savez(saved, **output)


def molecular():
    from benchmarks.aniso_eseem import amidogen
    from benchmarks.aniso_hyperfine_epr import GN
    from electrolites.kramers import kramers_tensors
    from electrolites.aniso_radical_pair import Pair, Radical
    tensors = kramers_tensors(amidogen(), atoms=[0, 1], g_factors={0: GN[15], 1: GN[1]})
    left = Radical.from_kramers(tensors, {0: .5, 1: .5})
    right = Radical(2.0035)
    model = CIDNP(left, right, coupling_mhz=15.)
    pair = Pair(left, right, coupling_mhz=15.)
    print('NH2 g', left.g, 'A nitrogen and proton', [s.a_mhz for s in left.nuclei])
    for b in ([0., 0., .004], [.004, 0., 0.], [0., 0., .35]):
        r = model.evaluate(b, ks_per_us=80., escape_per_us=10., initial_singlet=0.)
        total = pair.evaluate(b, ks_per_us=90., kt_per_us=10., initial_singlet=0.)
        print('NH2 + ideal radical', b, 'yield, spin, polarization',
              r.singlet.probability, r.singlet.spin, r.singlet.polarization)
        np.testing.assert_allclose(r.singlet.probability, total.singlet_yield*8/9, atol=1.e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distribution', type=Path)
    parser.add_argument('--field', type=Path)
    parser.add_argument('--nmr', type=Path)
    parser.add_argument('--paper', type=Path)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('CPU', 'GPU'))
    parser.add_argument('--molecular', action='store_true')
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--save', type=Path)
    parser.add_argument('--backend', choices=('cpu', 'gpu'), default='cpu')
    args = parser.parse_args()
    if args.compare:
        with np.load(args.compare[0]) as first, np.load(args.compare[1]) as second:
            if set(first.files) != set(second.files):
                raise ValueError('different sets of profiles')
            for k in first.files:
                print(k, 'maximum absolute change', np.max(abs(first[k]-second[k])))
                np.testing.assert_allclose(first[k], second[k], atol=1.e-9, rtol=0.)
    if args.nmr:
        nmr(args.nmr)
    if args.molecular:
        molecular()
    if (args.paper or args.csv or args.distribution) and not args.field:
        parser.error('supply --field with --distribution, --paper or --csv')
    if args.field:
        table = original(args.field, paper=args.paper, csv=args.csv)
        if args.distribution:
            profiles(args.distribution, table, backend=args.backend, full=args.full, saved=args.save)


if __name__ == '__main__':
    main()
