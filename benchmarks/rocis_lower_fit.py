"""Does the sign correction of the S-1 diagonal require new DFT/ROCIS coefficients?

The experimental spectra behind the published coefficients are not
available as data. Fit the corrected model to the published one instead,
for high-spin references like the two complexes of that fit with S-1 states.
"""
import argparse
import json

import numpy as np

SYSTEMS = {
    # Octahedral with an assumed Fe-Cl distance of 2.39 angstrom.
    'fecl6': dict(atom='Fe 0 0 0; Cl 2.39 0 0; Cl -2.39 0 0; Cl 0 2.39 0; Cl 0 -2.39 0; '
                       'Cl 0 0 2.39; Cl 0 0 -2.39', charge=-3, spin=5),
    # A trigonal V(III) model.
    'vf3': dict(atom='V 0 0 0; F 0 1.73 0; F 1.498224 -.865 0; F -1.498224 -.865 0',
                charge=0, spin=2),
}
DEFAULT = (.18, .20, .40)


def reference(name):
    from pyscf import dft, gto
    cfg = SYSTEMS[name]
    mol = gto.M(atom=cfg['atom'], charge=cfg['charge'], spin=cfg['spin'], basis='def2-svp',
                verbose=0)
    mf = dft.ROKS(mol, xc='B3LYP5').density_fit()
    mf.grids.level, mf.level_shift, mf.init_guess = 4, .2, 'atom'
    mf.run(conv_tol=1.e-8, conv_tol_grad=1.e-4, max_cycle=100)
    # The second-order solver removes the level shift and finishes difficult cases.
    solver = mf.newton().run(mf.mo_coeff, mf.mo_occ, conv_tol=1.e-10, conv_tol_grad=1.e-6)
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = solver.mo_coeff, solver.mo_occ, solver.mo_energy
    mf.e_tot, mf.converged = solver.e_tot, solver.converged
    if not mf.converged:
        raise RuntimeError('ROKS did not converge')
    return mf


def core(mf):
    """The three metal 2p orbitals."""
    s = mf.get_ovlp()
    ao = mf.mol.search_ao_label(r'^0 \w+ 2p')
    weight = ((s @ mf.mo_coeff)[ao]*mf.mo_coeff[ao]).sum(axis=0)*(np.asarray(mf.mo_occ) == 2)
    idx = np.sort(np.argsort(weight)[-3:])
    if idx[2]-idx[0] != 2 or weight[idx].min() < .9:
        raise ValueError('check the 2p shell')
    return int(idx[0]), int(idx[2])


def lines(mf, coefficients, virtuals, exchange, roots):
    from electrolites import rocis_soc
    s, v = mf.mol.spin, virtuals
    stop = int((mf.mo_occ > 0).sum())-1+v
    r = rocis_soc.l_edge(mf, core(mf), roots, higher=3*v, lower=3*(s+v), acceptor_stop=stop,
                         lower_space='contracted', lower_exchange=exchange, dftcis=coefficients,
                         stationarity_tol=1.e-4, complete_multiplets=True, max_memory=60000)
    return r['energy_ev'], r['f_length']


def spectrum(stick, grid, fwhm=.2):
    e, f = stick
    a = 4*np.log(2)/fwhm**2
    return np.array([f @ np.exp(-a*(e-x)**2) for x in grid])


def r2(stick, target, grid):
    """Coefficient of determination with one free scale and rigid shift.

    An empirical shift is always applied to these spectra. Aligning the
    maximum is discontinuous if L2 and L3 have similar heights.
    """
    step = grid[1]-grid[0]
    y = spectrum(stick, grid)
    variance = ((target-target.mean())**2).sum()
    shifts = np.arange(-int(.8/step), int(.8/step)+1)
    out = []
    for n in shifts:
        z = np.roll(y, n)
        out.append(1-((z*(z @ target)/(z @ z)-target)**2).sum()/variance)
    k = int(np.argmax(out))
    return float(out[k]), float(shifts[k]*step)


def run(name, virtuals, roots, fit):
    from scipy.optimize import minimize
    mf = reference(name)
    stick = lines(mf, DEFAULT, virtuals, 'published', roots)
    grid = np.arange(stick[0].min()-2, stick[0].max()+2, .01)
    target = spectrum(stick, grid)

    def score(c, exchange='hf'):
        c = tuple(float(x) for x in np.clip(c, 0, 1))
        return r2(lines(mf, c, virtuals, exchange, roots), target, grid)

    out = dict(name=name, virtuals=virtuals, corrected=score(DEFAULT))
    if fit:
        # The scale of the difference: the published model with other coefficients.
        for k, label in enumerate(('c1', 'c2', 'c3')):
            out[f'published {label}+.02'] = score(np.add(DEFAULT, .02*np.eye(3)[k]), 'published')
        z = minimize(lambda c: 1-score(c)[0], DEFAULT, method='Nelder-Mead',
                     options=dict(maxfev=fit, xatol=1.e-4, fatol=1.e-7,
                                  initial_simplex=np.array(DEFAULT)
                                  + np.vstack([np.zeros(3), .02*np.eye(3)])))
        out.update(coefficients=z.x.tolist(), fitted=score(z.x), evaluations=int(z.nfev),
                   converged=bool(z.success))
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name', choices=SYSTEMS)
    parser.add_argument('--virtuals', type=int, default=6)
    parser.add_argument('--roots', type=int)
    parser.add_argument('--fit', type=int, default=0, help='number of evaluations')
    a = parser.parse_args()
    print(json.dumps(run(a.name, a.virtuals, a.roots, a.fit)))
