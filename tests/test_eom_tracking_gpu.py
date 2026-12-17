"""Follow a real energy crossing of two UHF NH2 states in both directions."""
import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf

from electrolites.dfuccsd import DFUCCSD
from electrolites.eom_tracking import EETracker


def calculate(angle):
    y, z = 1.03 * np.sin(np.deg2rad(angle/2)), 1.03 * np.cos(np.deg2rad(angle/2))
    mol = gto.M(atom=[('N', (0, 0, 0)), ('H', (0, y, z)), ('H', (0, -y, z))],
                basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13)
    assert mf.converged
    mc = DFUCCSD(mf.to_gpu())
    mc.conv_tol, mc.conv_tol_normt, mc.max_cycle = 1e-12, 1e-10, 160
    mc.kernel()
    return mc, mc.eomee_properties(nroots=5, with_density=True)


def parity(mc, props, root):
    # Independently identify the states by y -> -y. Exchange the two H
    # 1s functions and change the sign of N 2py in the AO basis.
    assert '2py' in mc.mol.ao_labels()[3]
    reflect = np.eye(7)[[0, 1, 2, 3, 4, 6, 5]]
    reflect[3, 3] = -1.
    signs = []
    for key in ('dm_0k', 'dm_k0'):
        d = np.array([c @ block[root] @ c.T
                      for c, block in zip(mc.mo_coeff, props[key])])
        flipped = reflect @ d @ reflect
        sign = np.sign(np.vdot(d, flipped))
        assert_allclose(flipped, sign*d, atol=1e-8, rtol=0.)
        signs.append(sign)
    assert signs[0] == signs[1]
    return signs[0]


def run():
    a, b = calculate(104), calculate(108)
    for start, other, sign in [(3, 4, -1), (4, 3, 1)]:
        tracker = EETracker(start)
        for (mc, p), expected in ((a, start), (b, other), (a, start)):
            result = tracker.update(mc, p)
            print(result.index, p['e'][result.index], result.scores)
            assert result.accepted and result.index == expected
            assert parity(mc, p, result.index) == sign
            if result.scores is not None:
                assert result.scores[expected] > .99
    # Deliberately remove the new target and try again with all five states.
    tracker = EETracker(3)
    tracker.update(*a)
    mc, p = b
    short = {k: tuple(d[:4] for d in p[k]) for k in ('dm_0k', 'dm_k0')}
    result = tracker.update(mc, dict(short, e=p['e'][:4]))
    assert not result.accepted and result.index == 3 and result.scores.max() < .5
    result = tracker.update(*b)
    assert result.accepted and result.index == 4


if __name__ == '__main__':
    run()
    print('all passed')
