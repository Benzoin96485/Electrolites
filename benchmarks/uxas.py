"""Spin-conserving UHF and UKS spectra against ORCA 7.0.0."""
import json
from pathlib import Path

import numpy as np
from pyscf import dft, gto, scf

from benchmarks import transient
from electrolites import xas
from electrolites._population import array_module, host
from electrolites.ecd import AU2CGS_R

CASES = json.loads(Path(__file__).with_name('data').joinpath('uxas_orca7.json').read_text())['cases']


def build_reference(case, gpu=False, level=5):
    state, *atoms = case['input'].split('* xyz ')[1].splitlines()[:-1]
    charge, mult = map(int, state.split())
    mol = gto.M(atom=';'.join(atoms), charge=charge, spin=mult-1, basis='def2-svp', verbose=0)
    hf = case['xc'] == 'uhf'
    mf = scf.UHF(mol) if hf else dft.UKS(mol, xc=case['xc'])
    if gpu:
        mf = mf.to_gpu()
    if not hf:
        if 'atom_grid' in case:
            mf.grids.atom_grid = tuple(case['atom_grid'])
            mf.grids.prune = None
        else:
            mf.grids.level = level
        mf.small_rho_cutoff = 0
    return mf.run(conv_tol=1e-11, conv_tol_grad=1e-8, max_cycle=150)


def calculate(mf, case, core_fock='orbital'):
    if array_module(mf.mo_coeff[0]) is np:
        from pyscf import tdscf
    else:
        from gpu4pyscf import tdscf
    td = mf.TDA() if case['tda'] else mf.TDHF() if case['xc'] == 'uhf' else tdscf.uks.TDDFT(mf)
    td.set(nstates=len(case['energy']), conv_tol=1e-9)
    options = {}
    if 'xasloc' in case:
        options.update(xasloc=case['xasloc'], core_fock=core_fock)
    r = xas.analyze(td, case['window'], origin=case['origin'], transient=case.get('do_trans'),
                    multipoles=True, semiclassical='f_semiclassical' in case, **options)
    r['e0'] = float(mf.e_tot)
    if 'transient' in r:
        # Empirical ORCA control. For a window that skips low virtuals
        # this prefix includes those orbitals, so it is not the SCF density.
        prefix = []
        for c, (_, _, start, _) in zip(mf.mo_coeff, r['orbwin']):
            prefix.append(host(c[:, :start] @ c[:, :start].T))
        with mf.mol.with_common_orig(r['origin']):
            position = mf.mol.intor_symmetric('int1e_r', comp=3)
        r['prefix_dipole'] = np.einsum('kij,ji->k', position, prefix[0]-prefix[1])
    return r


def length_diagnostic(result):
    """Test the empirical ORCA 7.0.0 offset separately from the CIS moments."""
    t = result['transient']
    overlap = np.asarray(t['spin_overlap'])
    offset = (overlap[:, :1]-overlap[:, 1:])*np.asarray(result['prefix_dipole'])
    d = np.asarray(t['dipole'])+offset
    return dict(dipole=d, f_length=(2./3)*np.asarray(t['energy'])*(d*d).sum(axis=1),
                R_length_cgs=.5*(d*t['angular_momentum']).sum(axis=1)*AU2CGS_R)


def deviations(result, ref):
    err = transient.deviations(result, ref)
    for key in ('e0', 'reference_s2', 's2', 'f_semiclassical', 'R_length_cgs', 'R_velocity_cgs'):
        if key in ref:
            err[key] = float(np.max(abs(np.subtract(result[key], ref[key]))))
    if 'transient' in ref:
        test = dict(result, transient={**result['transient'], **length_diagnostic(result)})
        comparison = transient.deviations(test, ref)
        for key in ('dipole', 'f_length', 'R_length_cgs'):
            err['diagnostic_'+key] = comparison['transient_'+key]
    return err


def run(names, gpu=False, level=5, repeats=1, projected=False):
    transient._run(CASES, build_reference, calculate, deviations, names, gpu, level, repeats, projected)


if __name__ == '__main__':
    transient._cli(run, CASES, __doc__)
