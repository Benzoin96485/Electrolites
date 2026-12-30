"""One occupied and one virtual orbital, no response code or AO library."""

from mpmath import mp


def _integrals(radius, z, alpha, probes=(), *, field=0):
    """Unique one- and two-electron integrals and intersite overlap."""
    def boys(x):
        if not x:
            return mp.one
        return mp.sqrt(mp.pi / x) * mp.erf(mp.sqrt(x)) / 2

    # Unique products of two normalized s primitives on the internuclear axis.
    exponent = mp.matrix([alpha, mp.mpf('0.8')])
    center = [0, radius]
    pairs = [(0, 0), (0, 1), (1, 1)]
    h = mp.matrix(3, 1)
    eri = mp.matrix(3)
    products = []
    for k, (i, j) in enumerate(pairs):
        a, b = exponent[i], exponent[j]
        p = a + b
        u = a * b / p
        x = (a * center[i] + b * center[j]) / p
        t = u * (center[i] - center[j])**2
        s = (2 * mp.sqrt(a * b) / p)**mp.mpf('1.5') * mp.exp(-t)
        attr = z * boys(p * x**2) + boys(p * (x - radius)**2)
        for charge, rho, yq, loc in probes:
            attr += charge * boys(p * ((x - loc)**2 + rho**2 + yq**2))
        h[k] = s * (u * (3 - 2*t) - 2 * mp.sqrt(p / mp.pi) * attr + field*x)
        products.append((p, x, s))
        for m, (q, y, sy) in enumerate(products):
            v = p * q / (p + q)
            eri[k, m] = eri[m, k] = 2 * mp.sqrt(v / mp.pi) * s * sy * boys(v * (x - y)**2)

    return h, eri, products[1][2]


def _coefficients(radius, z, alpha, probes=(), *, field=0):
    """RHF and CIS energy harmonics in an orthonormal sum/difference frame."""
    h, eri, s = _integrals(radius, z, alpha, probes, field=field)
    # Pair densities in the (11, 12, 22) basis. The middle entry
    # includes both off-diagonal terms.
    gg = mp.matrix([1, 2, 1]) / (2 * (1 + s))
    uu = mp.matrix([1, -2, 1]) / (2 * (1 - s))
    gu = mp.matrix([1, 0, -1]) / (2 * mp.sqrt(1 - s**2))
    mean, diff = (gg + uu) / 2, (gg - uu) / 2
    one = h + eri * mean
    c = z / radius + mp.fdot(h + one, mean) - field*radius
    for i, (charge, rho, yq, loc) in enumerate(probes):
        c += charge * (z / mp.sqrt(rho**2 + yq**2 + loc**2)
                       + 1 / mp.sqrt(rho**2 + yq**2 + (loc - radius)**2))
        for q2, x2, y2, z2 in probes[:i]:
            c += charge * q2 / mp.sqrt((rho-x2)**2 + (yq-y2)**2 + (loc-z2)**2)
    pp = mp.fdot(diff, eri * diff)
    qq = mp.fdot(gu, eri * gu)
    return mp.matrix([c, (pp + qq) / 2, 2 * mp.fdot(one, diff), 2 * mp.fdot(one, gu),
                      (pp - qq) / 2, mp.fdot(diff, eri * gu)])


def _energy(coef, theta, state):
    c, j, a, b, u, v = coef
    fourth = u * mp.cos(4 * theta) + v * mp.sin(4 * theta)
    if state == 'rhf':
        return c + j + a * mp.cos(2 * theta) + b * mp.sin(2 * theta) + fourth
    if state == 'singlet':
        return c - 2 * fourth
    if state == 'triplet':
        return c - 2 * j
    raise ValueError(state)


def _angle(coef):
    def dtheta(t):
        return mp.diff(lambda x: _energy(coef, x, 'rhf'), t)
    t = mp.findroot(dtheta, (0, mp.mpf('0.3')))
    if mp.diff(dtheta, t) <= 0 or abs(dtheta(t)) > 1.e-30:
        raise ArithmeticError("RHF orbital is not a stable stationary point")
    return t


def independent(z, alpha, radius, *, probes=(), direction=None, dps=45):
    """Differentiate along (dR, dX1, dY1, dZ1, ...), using (charge, x, z) probes."""
    with mp.workdps(dps):
        r = mp.mpf(str(radius))
        a = mp.mpf(str(alpha))
        problem = [tuple(mp.mpf(str(y)) for y in p) for p in probes]
        if direction is None:
            direction = [1] + [0] * (3 * len(problem))
        if len(direction) != 1 + 3 * len(problem):
            raise ValueError('Expected one axial and three Cartesian components per probe')
        dr, *rest = [mp.mpf(str(y)) for y in direction]
        vectors = [rest[i:i+3] for i in range(0, len(rest), 3)]

        def varied(u):
            charges = []
            for (q, x, loc), (dx, dy, dz) in zip(problem, vectors):
                charges.append((q, x+u*dx, u*dy, loc+u*dz))
            return _coefficients(r+u*dr, z, a, charges)

        coeff = [mp.diff(varied, mp.zero, n) for n in range(3)]
        t = _angle(coeff[0])

        def derivative(nr, nt, state='rhf'):
            return mp.diff(lambda x: _energy(coeff[nr], x, state), t, nt)

        k = derivative(0, 2)
        dt = -derivative(1, 1) / k
        ddt = -(derivative(2, 1) + 2*dt*derivative(1, 2) + dt**2*derivative(0, 3)) / k
        data = dict(angle=float(t), stiffness=float(k), dtheta=float(dt), ddtheta=float(ddt))
        data['multiplier'] = float(-derivative(0, 1, 'singlet') / k)
        if not dr:
            # For a pure potential perturbation in this two-orbital model,
            # F_ttq/4 is the frozen-angle difference of diagonal potentials.
            # F_ttt/12 gives the orbital derivative of the RHF gap.
            data['gap_derivative'] = float(derivative(1, 2) / 4 + dt * derivative(0, 3) / 12)
        for state in ('rhf', 'singlet', 'triplet'):
            direct = derivative(2, 0, state)
            mixed = 2 * dt * derivative(1, 1, state)
            square = dt**2 * derivative(0, 2, state)
            response = ddt * derivative(0, 1, state)
            data[state] = dict(energy=float(derivative(0, 0, state)),
                               gradient=float(derivative(1, 0, state) + dt * derivative(0, 1, state)),
                               curvature=float(direct + mixed + square + response),
                               terms=list(map(float, (direct, mixed, square, response))))
        return data


def electric(z, alpha, radius, *, dps=45, full=False):
    """Third derivatives of reoptimized energy with an axial electric field."""
    with mp.workdps(dps):
        r = mp.mpf(str(radius))
        a = mp.mpf(str(alpha))

        states = ('singlet', 'triplet')

        def energy(length, field, *, reference=False):
            c = _coefficients(length, z, a, field=field)
            theta = _angle(c)
            levels = [_energy(c, theta, state) for state in states]
            if full:
                ground = _energy(c, theta, 'rhf')
                coupling = (levels[0]-levels[1])/2
                if reference:
                    return [e-ground > abs(coupling) for e in levels]
                levels = [ground+mp.sqrt((e-ground)**2-coupling**2) if valid else mp.zero
                          for e, valid in zip(levels, stable)]
            return mp.matrix(levels)

        point = (r, mp.zero)
        stable = energy(*point, reference=True) if full else [True, True]
        values = dict(dipole=-mp.diff(energy, point, (0, 1)),
                      polarizability=-mp.diff(energy, point, (0, 2)),
                      beta=-mp.diff(energy, point, (0, 3)),
                      derivative=-mp.diff(energy, point, (1, 2)))
        return {state: {k: float(x[i]) for k, x in values.items()} if stable[i] else None
                for i, state in enumerate(states)}
