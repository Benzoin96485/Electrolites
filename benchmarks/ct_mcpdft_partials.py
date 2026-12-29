"""Independent scalar check of complex translation and its three derivatives.

Requires mpmath. Inputs include unpolarized points, a vanishing density
gradient, a small minority spin and explicitly complex spin densities.
No production constants or derivative expressions enter the reference.
"""
import numpy as np


def _scalar(mp, n, sigma, ratio, functional, part):
    """Direct complex spin sum, including the conventional PBE A."""
    pi = mp.pi
    third = mp.mpf(1) / 3
    z = mp.sqrt(1-ratio)
    ys = (1+z, 1-z)
    rs = (3 / (4*pi*n))**third
    kf = (3*pi**2*n)**third
    beta = mp.mpf('.06672455060314922')
    gamma = (1-mp.log(2)) / pi**2
    pbe = functional == 'PBE'
    if part == 0:
        def enhancement(y):
            if not pbe:
                return 1
            kappa = mp.mpf('.804')
            s2 = sigma / (4*kf**2*n**2*y**(2*third))
            return 1 + kappa - kappa / (1 + beta*pi**2*s2/(3*kappa))

        x = sum(y**(4*third)*enhancement(y) for y in ys)
        return mp.re(-mp.mpf('.375') * (3/pi)**third * n**(4*third) * x)

    x = mp.sqrt(rs)

    def vwn(a, x0, b, c):
        a, x0, b, c = map(mp.mpf, (a, x0, b, c))
        big = x*x + b*x + c
        q = mp.sqrt(4*c-b*b)
        phi = 2*mp.atan(q/(2*x+b))/q
        conv = mp.log((x-x0)**2/big) + (b+2*x0)*phi
        return a*(mp.log(x*x/big) + b*phi - b*x0*conv/(x0*x0+b*x0+c))

    def pw(a, a1, b1, b2, b3, b4):
        a, a1, b1, b2, b3, b4 = map(mp.mpf, (a, a1, b1, b2, b3, b4))
        q = 2*a*(b1*x+b2*x**2+b3*x**3+b4*x**4)
        return -2*a*(1+a1*rs)*mp.log(1+1/q)

    if pbe:
        e0 = pw('.0310907', '.21370', '7.5957', '3.5876', '1.6382', '.49294')
        e1 = pw('.01554535', '.20548', '14.1189', '6.1977', '3.3662', '.62517')
        spin = -pw('.0168869', '.11125', '10.357', '3.6231', '.88026', '.49671')
    else:
        e0 = vwn('.0310907', '-.10498', '3.72744', '12.9352')
        e1 = vwn('.01554535', '-.325', '7.06042', '18.0578')
        spin = vwn(-1/(6*pi**2), '-.0047584', '1.13107', '13.0045')
    f = (sum(y**(4*third) for y in ys)-2) / (2**(4*third)-2)
    f2 = 8 / (9*(2**(4*third)-2))
    e = e0 + spin*f/f2*(1-z**4) + (e1-e0)*f*z**4
    if pbe:
        phi = sum(y**(2*third) for y in ys)/2
        t2 = sigma*pi / (16*phi**2*kf*n**2)
        a = beta/gamma / (mp.exp(-e/(gamma*phi**3))-1)
        e += gamma*phi**3 * mp.log(1+beta/gamma*t2*(1+a*t2)/(1+a*t2+(a*t2)**2))
    return mp.re(n*e)


def compare(device='cpu'):
    from mpmath import mp
    from electrolites._ct_partials import partials
    from electrolites._population import host

    if device == 'gpu':
        import cupy as xp
    else:
        xp = np
    cases = np.array([
        (1.e-7, 1.e-15, .24), (.013, 0., 1.), (.4, .12, 1.e-24),
        (.28, .19, .1), (.7, 0., .72), (.3, .03, 1.-1.e-12),
        (.3, .03, 1.), (.3, .03, 1.+1.e-12), (.1, 1., 1.5),
        (2., .1, 2.), (2., 30., 4.), (10., 3., 10.),
    ])
    for kind in ('LDA', 'PBE'):
        values = partials(*xp.asarray(cases.T), kind)
        for part, result in enumerate(values):
            err = []
            with mp.workdps(70):
                for i, case in enumerate(cases):
                    n, sigma, r = map(mp.mpf, case)

                    def scalar(x, s, t):
                        return _scalar(mp, x, s, t, kind, part)

                    true = np.array([scalar(n, sigma, r), mp.diff(lambda x: scalar(x, sigma, r), n),
                                     mp.diff(lambda x: scalar(n, x, r), sigma),
                                     mp.diff(lambda x: scalar(n, sigma, x), r)], float)
                    test = np.array([0. if v is None else float(host(v)[i]) for v in result])
                    err.append(abs(test-true) / np.maximum(1., abs(true)))
            yield kind, part, np.asarray(err)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', action='store_true')
    for method, component, errors in compare('gpu' if p.parse_args().gpu else 'cpu'):
        print(method, 'exchange' if not component else 'correlation', errors.max(axis=0))
