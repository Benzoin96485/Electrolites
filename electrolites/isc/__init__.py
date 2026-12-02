"""Spin-forbidden reaction kinetics: the SPINKS-style workflow on GPU4PySCF
(`docs/SPIN_CROSSING_PLAN.md`).

The modules here, in the order a calculation uses them:

* ``seam``     -- the minimum-energy crossing point's vibrational analysis:
                  effective Hessian, reaction-coordinate reduced mass,
                  gradient gap and mean gradient, transverse frequencies (SI1);
* ``kinetics`` -- nonadiabatic statistical theory: Landau-Zener and weak-
                  coupling probabilities, rovibrational densities of states,
                  N(E), k(E) and k(T) (SI1);
* ``nast_io``  -- the NAST input format, to cross-check against the NAST
                  program;
* ``orca_io``  -- ORCA ``.hess`` / ``.engrad`` readers, the oracle's files.

The two numerical modules (``seam`` and ``kinetics``) are NumPy/SciPy only:
they need neither a GPU nor GPU4PySCF.
"""
