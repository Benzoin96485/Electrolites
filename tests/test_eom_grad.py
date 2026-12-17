"""CPU checks of the EOM-EE response with independent right CC residuals."""
import numpy as np
from numpy.testing import assert_allclose, assert_raises
from pyscf import cc, gto, lib, scf
from pyscf.cc import ccsd_lambda, uccsd_lambda

from electrolites.eom_grad import _polarize, _source, _validate
from electrolites.eom_tracking import EETracker


def test_density_polarization():
    # Affine in Lambda. The coefficients independent of Lambda include
    # energy terms with zero, one and two T factors.
    rng = np.random.default_rng(41)
    t, r, left, z = rng.normal(size=(4, 5))
    a, b, c, d, e, f, g, h = rng.normal(size=(8, 5))

    def build(x, y):
        u, v = x[0], y[0]
        return (a + b*u + c*u**2 + v*(d + e*u + f*u**2 + g*u**3 + h*u**4),)

    base, = build((t,), (z,))
    expected = base + r*left*(e + 2*f*t + 3*g*t**2 + 4*h*t**3)
    for k in (1., -.5, 2.):
        got, = _polarize(build, (t,), (k*r,), (left/k,), (base.copy(),))
        assert_allclose(got, expected, atol=1e-13, rtol=0)


def _check_source(unrestricted):
    """Differentiate the right residual twice, off the CC solution.

    Only the action supplied to the implementation uses Lambda. The
    reference uses the right Jacobi update and exact quartic coefficients.
    """
    mol = gto.M(atom='H 0 0 0; H .02 .1 .74; H 0 1.6 0; H .12 1.7 .82',
                basis='sto-3g', spin=int(unrestricted), charge=int(unrestricted), verbose=0)
    mf = (scf.UHF if unrestricted else scf.RHF)(mol).run(conv_tol=1e-12)
    mc = (cc.UCCSD if unrestricted else cc.CCSD)(mf)
    eris = mc.ao2mo()

    def unpack(v):
        a, b = mc.vector_to_amplitudes(v)
        return a + b if unrestricted else (a, b)

    def parts(x):
        return (x[:2], x[2:]) if unrestricted else x

    def dot(x, y):
        if unrestricted:
            return x @ y
        p, q = unpack(x)
        u, v = unpack(y)
        return 2*np.vdot(p, u) + np.vdot(q, 2*v - v.swapaxes(2, 3))

    if unrestricted:
        lam = uccsd_lambda
        a, b = [e[:o, None] - e[None, o:] for e, o in zip(eris.mo_energy, mc.nocc)]
        den = mc.amplitudes_to_vector((a, b), tuple(
            lib.direct_sum('ia+jb->ijab', x, y) for x, y in ((a, a), (a, b), (b, b))))
    else:
        lam = ccsd_lambda
        e, o = eris.mo_energy, mc.nocc
        a = e[:o, None] - e[None, o:]
        den = mc.amplitudes_to_vector(a, lib.direct_sum('ia+jb->ijab', a, a))

    def residual(v):
        y = mc.update_amps(*mc.vector_to_amplitudes(v), eris)
        return den*(mc.amplitudes_to_vector(*y) - v)

    def action(x, y):
        imds = lam.make_intermediates(mc, *parts(x), eris)

        def jacobi(v):
            p = lam.update_lambda(mc, *parts(x), *parts(v), eris, imds)
            return mc.amplitudes_to_vector(*p)

        return unpack(den*(jacobi(y) - jacobi(unpack(np.zeros_like(den)))
                           - mc.amplitudes_to_vector(*parts(y))))

    rng = np.random.default_rng(883)
    t, left, probe = .04*rng.normal(size=(3, len(den)))

    def first(v):
        return (8*(residual(t+v) - residual(t-v)) - residual(t+2*v) + residual(t-2*v))/12

    def second(v):
        return (16*(residual(t+v) + residual(t-v)) - 30*residual(t)
                - residual(t+2*v) - residual(t-2*v))/12

    jacobian = np.column_stack([first(v) for v in np.eye(len(t))])
    w, x = np.linalg.eig(jacobian)
    k = np.flatnonzero((abs(w.imag) < 1e-12) & (w.real > .01))[0]
    r = x[:, k].real
    expected = dot(left, (second(r+probe) - second(r-probe))*.25)
    src = _source(action, unpack(t), unpack(r), unpack(left), w[k].real, np.einsum)
    actual = dot(mc.amplitudes_to_vector(*parts(src)), probe)
    assert abs(expected) > 1e-6
    assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_singlet_source():
    _check_source(False)


def test_open_shell_source():
    _check_source(True)


def test_arguments():
    assert _validate(None, None, None, 1e-11, 1e-9) == (0, 2)
    for i, n in ((-1, 3), (1, 1), (True, 2), (0, True), (0, 1.2)):
        assert_raises(ValueError, _validate, i, n, None, 1e-11, 1e-9)
    assert_raises(ValueError, _validate, 0, 2, EETracker(), 1e-11, 1e-9)
    assert_raises(ValueError, _validate, None, None, EETracker(), 1e-11, 1e-9)
    assert_raises(ValueError, _validate, None, 3, None, np.nan, 1e-9)


def test_orca_controls(tmp_path):
    from benchmarks.eom_grad import extract

    case = tmp_path / 'example'
    case.mkdir()
    inp = """! RHF cc-pVDZ AUTOCI-EOM-CCSD NoFrozenCore NoSym EnGrad
%autoci NRoots = 2 IRoot = 2 end
* xyz 0 1
He 0 0 0
*
"""
    states = ('Total energy: -2.3 au  Excitation energy: 0.4 au\n'
              'Total energy: -2.1 au  Excitation energy: 0.6 au\n')
    out = f"""Program Version 7.0.0
EOM-CCSD converged
{states}EOM-CCSD LHS converged
{states}Current IROOT is ... 2
Z-vector equation converged
CARTESIAN GRADIENT (ANALYTIC)
-------------------------------
  0: 0.0 0.0 0.0
FINAL SINGLE POINT ENERGY -2.3
DIPOLE MOMENT
Method : SCF
Total Dipole Moment : 0.1 0.2 0.3
DIPOLE MOMENT
Method : AUTOCI
Level : Relaxed density
Total Dipole Moment : 0.0 0.0 0.0
ORCA TERMINATED NORMALLY
"""
    (case / 'control.out').write_text(out)
    (case / 'calc.inp').write_text(inp.replace('NoFrozenCore', 'FrozenCore'))
    assert_raises(ValueError, extract, tmp_path)
    (case / 'calc.inp').write_text(inp)
    data = extract(tmp_path)['example']
    assert (data['index'], data['energy'], data['excitation']) == (1, -2.1, .6)
    assert data['dipole'] == [0., 0., 0.]
    for invalid in (out.replace('... 2', '... 1'), out.replace('0.6 au', '0.5 au', 1),
                    out.replace('Relaxed density', 'Unrelaxed density'),
                    out.replace('Z-vector equation converged', '')):
        (case / 'control.out').write_text(invalid)
        assert_raises(ValueError, extract, tmp_path)
