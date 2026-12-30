"""Orbital guesses and diagnostics for the STO-3G NH2 gradient controls."""
import numpy as np

# Rounded PySCF CASSCF orbitals for the longer N-H bond of this STO-3G
# geometry. A fresh unconstrained solve follows symmetric S-orthogonalization.
LONG_BOND = [
    [1., -.2,  .1, -.1, 0., -.1,  .1],
    [0.,  .8, -.6,  .1, 0.,  .7, -.7],
    [0.,  0.,  0.,  0., 1.,  0.,  0.],
    [0., -.3, -.3,  .4, 0.,  .7,  .8],
    [0.,  0.,  .7,  .5, 0.,  .6, -.5],
    [0., -.1,  0.,  .6, 0., -1.2, -.1],
    [0.,  .3,  .4, -.1, 0., -.1, 1.2],
]


def pair_weights(mc):
    """Active projector populations on the two hydrogen 1s functions."""
    lam, u = np.linalg.eigh(mc._scf.get_ovlp())
    basis = (u * np.sqrt(lam)) @ u.T
    act = mc.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas]
    return np.sum((basis[-2:] @ act)**2, axis=1)


def short_bond():
    """Reflect the initial active N-H pair to the second hydrogen."""
    c = np.array(LONG_BOND)
    c[3] *= -1
    c[[5, 6]] = c[[6, 5]]
    return c
