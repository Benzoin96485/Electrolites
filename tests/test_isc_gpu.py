"""The GPU side of the spin-crossing code: SOMF integrals (SI7), CASCI,
UHF natural-orbital active spaces, |dS| = 2 and the two-GPU MECP.

* :mod:`electrolites.isc.somf_gpu` -- the derivative basis represents every
  d/dx_a of every AO exactly (projection residual ~1e-15), and the GPU
  SOMF J/K equal libcint's ``int2e_p1vxp1`` contraction on the host (H2O
  def2-TZVP, CH2 cc-pVTZ with its general contractions, spherical and
  Cartesian) to 1e-12 relative;
* ``soc_between`` with the CASCI on the GPU (``casscf_gpu`` + ``fci_gpu``)
  and the SOMF integrals on the GPU gives the host's energies and |H_SO|
  (CH2 singlet/triplet on the ROHF SOMOs; phases of CI vectors are
  arbitrary, so moduli);
* UNO: the natural orbitals of a UHF density are S-orthonormal, their
  occupations add to N, and the CH2 triplet gets a CAS(2,2) with
  occupations near one; the workflow's SOC step with ``soc_active='uno'``
  records that space and gives the same coupling on the host and the GPU;
* |dS| = 2 (CH2 singlet/quintet in CAS(4,4)): the matrix is exactly zero;
* :class:`electrolites.isc.remote.RemoteState` on a second GPU returns the
  energy and gradient this process computes, and an MECP search with it
  takes the serial search's path (needs two GPUs; skipped otherwise).

Skips everything without a GPU.

    python tests/test_isc_gpu.py
"""
import os
import shutil
import sys
import tempfile

import numpy as np

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:56s} {detail}', flush=True)


CH2 = [['C', 0.0, 0.0, 0.105], ['H', 0.0, 0.99, -0.315], ['H', 0.0, -0.99, -0.315]]


def somf_part():
    from pyscf import gto, scf
    from electrolites.isc import soc, somf_gpu as G
    print('SOMF integrals on the GPU')
    cases = [
        ('H2O def2-TZVP', dict(atom='O 0 0 0.1173; H 0 0.7572 -0.4692; '
                                    'H 0 -0.7572 -0.4692', basis='def2-tzvp')),
        ('CH2 cc-pVTZ', dict(atom='C 0 0 0.1; H 0 0.98 -0.5; H 0 -0.98 -0.5',
                             basis='cc-pvtz', spin=2)),
        ('CH2 cc-pVTZ cart', dict(atom='C 0 0 0.1; H 0 0.98 -0.5; H 0 -0.98 -0.5',
                                  basis='cc-pvtz', spin=2, cart=True)),
    ]
    for name, kw in cases:
        mol = gto.M(verbose=0, **kw)
        mf = (scf.ROHF(mol) if mol.spin else scf.RHF(mol)).run()
        dm = mf.make_rdm1()
        if dm.ndim == 3:
            dm = dm[0] + dm[1]
        mol_d, t = G.deriv_basis(mol)
        res = G.projection_residual(mol, mol_d, t)
        report(f'{name}: derivative basis exact', res < 1e-12, f'residual {res:.1e}')
        vj0, vk0 = soc._jk_p1vxp1(mol, dm)
        vj1, vk1 = G.jk_p1vxp1(mol, dm)
        ej = np.abs(vj1 - vj0).max() / np.abs(vj0).max()
        ek = np.abs(vk1 - vk0).max() / np.abs(vk0).max()
        report(f'{name}: GPU J, K == int2e_p1vxp1', ej < 1e-12 and ek < 1e-12,
               f'rel. {ej:.1e} {ek:.1e}')
        if name.startswith('H2O'):
            z0 = soc.somf_integrals(mol, dm, 'exact', device='cpu')
            z1 = soc.somf_integrals(mol, dm, 'exact', device='gpu')
            report('somf_integrals(device=gpu) == cpu',
                   np.abs(z1 - z0).max() < 1e-12 * np.abs(z0).max())


def casci_part():
    from pyscf import gto, scf
    from electrolites.isc import soc
    print('CASCI on the GPU, |dS| = 2')
    mol = gto.M(atom=CH2, basis='def2-svp', spin=2, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-11)
    r = {}
    for be, dev in (('cpu', 'cpu'), ('gpu', 'gpu')):
        r[be] = soc.soc_between(mf, 2, 2, 0, 1, method='exact', backend=be,
                                somf_device=dev)
    de = np.abs(np.subtract(r['gpu'].energies, r['cpu'].energies)).max()
    dh = np.abs(np.abs(r['gpu'].matrix) - np.abs(r['cpu'].matrix)).max()
    report('CAS(2,2) GPU == CPU: energies, |H_SO|', de < 1e-9 and dh < 1e-8,
           f'dE {de:.1e} Eh, d|H| {dh:.1e} cm-1, '
           f'effective {r["gpu"].representations["effective"]:.4f} cm-1')
    q = soc.soc_between(mf, 4, 4, 0, 2, method='exact', backend='gpu', ncore=2)
    report('singlet/quintet CAS(4,4): H_SO == 0 exactly',
           q.matrix.shape == (1, 5) and not np.any(q.matrix)
           and q.representations['effective'] == 0.0)


def uno_part():
    from pyscf import gto, scf
    from electrolites.isc import soc, electronic as el, workflow as W
    print('UHF natural orbitals')
    mol = gto.M(atom=CH2, basis='def2-svp', spin=2, verbose=0)
    uhf = scf.UHF(mol).run(conv_tol=1e-11)
    s = mol.intor('int1e_ovlp')
    n, c = soc.natural_orbitals(uhf.make_rdm1(), s)
    report('UNO: C^T S C = 1, sum n = N',
           np.abs(c.T @ s @ c - np.eye(len(n))).max() < 1e-10
           and abs(n.sum() - mol.nelectron) < 1e-10)
    ncore, ncas, nel = soc.uno_active_space(n, mol.nelectron)
    report('CH2 triplet UNO space: CAS(2,2), occupations ~1',
           (ncas, nel) == (2, 2) and np.all(np.abs(n[ncore:ncore + 2] - 1) < 0.02),
           f'{ncore} core, {np.round(n[ncore - 1:ncore + 3], 4).tolist()}')
    # the workflow's SOC step on the UNO space, host and GPU
    effs = {}
    for dev in ('cpu', 'gpu'):
        tmp = tempfile.mkdtemp(prefix='isc_uno_')
        try:
            inp = {'atoms': CH2, 'charge': 0, 'low': 0, 'high': 2,
                   'method': {'xc': 'hf', 'basis': 'def2-svp', 'disp': None,
                              'density_fit': False, 'device': 'gpu'},
                   'soc_active': 'uno', 'soc_device': dev}
            wf = W.Workflow(W.Spec.from_input(inp), tmp, log=False)
            x = np.array([a[1:] for a in CH2]) / el.BOHR
            wf.mecp = lambda: {'coords': x, 'dm_high': uhf.make_rdm1()}
            so = wf.soc()
            effs[dev] = so['effective_cm1']
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    report('workflow soc_active=uno: CAS(2,2), GPU == host',
           (so['ncas'], so['nelecas']) == (2, 2) and so['orbitals'] == 'UHF natural'
           and abs(effs['gpu'] - effs['cpu']) < 1e-6,
           f'{effs["gpu"]:.4f} / {effs["cpu"]:.4f} cm-1')


def remote_part():
    from electrolites.isc import electronic as el, mecp as M, remote as R
    gpus = R.visible_gpus()
    if len(gpus) < 2:
        print('RemoteState: one GPU visible, skipped')
        return
    print(f'RemoteState on GPU {gpus[1]}')
    meth = el.Method(xc='hf', basis='def2-svp', disp=None, density_fit=False,
                     conv_tol=1e-11)
    sym = [a[0] for a in CH2]
    x = np.array([a[1:] for a in CH2]) / el.BOHR
    st = {s: el.State(spin=s, charge=0, kind='r' if s == 0 else 'u') for s in (0, 2)}
    mfs = {}
    for s in (0, 2):
        mf = el.make_scf(el.build_mol(sym, x, st[s], meth), st[s], meth)
        el.run_scf(mf, stability=False)
        mfs[s] = mf
    x1 = x + 0.02 * np.random.default_rng(5).standard_normal(x.shape)
    loc = M.scanner(mfs[2])
    e0, g0 = loc(x1)
    with R.RemoteState(sym, x, st[2], meth, dm0=mfs[2].make_rdm1(), gpu=gpus[1]) as rs:
        e1, g1 = rs(x1)
    report('remote E, gradient == local', abs(e1 - e0) < 1e-9 and np.abs(g1 - g0).max() < 1e-7,
           f'dE {e1 - e0:.1e}, |dg| {np.abs(g1 - g0).max():.1e}')
    res = {}
    for mode in ('serial', 'parallel'):
        for s in (0, 2):
            el.run_scf(mfs[s], stability=False)
        s0 = M.scanner(mfs[0])
        if mode == 'serial':
            s2 = M.scanner(mfs[2])
            res[mode] = M.optimize(s0, s2, x, conv={'gap': 1e-7}, log=None)
        else:
            with R.RemoteState(sym, x, st[2], meth, dm0=mfs[2].make_rdm1(),
                               gpu=gpus[1]) as s2:
                res[mode] = M.optimize(s0, s2, x, conv={'gap': 1e-7}, log=None)
    a, b = res['serial'], res['parallel']
    report('MECP with the remote state == serial',
           a.converged and b.converged and a.nsteps == b.nsteps
           and np.abs(a.coords - b.coords).max() < 1e-6 and abs(a.e1 - b.e1) < 1e-9,
           f'{a.nsteps}/{b.nsteps} steps, |dx| {np.abs(a.coords - b.coords).max():.1e}')


def main():
    from electrolites.isc import remote
    remote.claim_first_gpu()     # GPU4PySCF here on one GPU, a second for RemoteState
    try:
        import cupy
        if cupy.cuda.runtime.getDeviceCount() < 1:
            raise RuntimeError
        import gpu4pyscf  # noqa: F401
    except Exception:
        print('no GPU: skipped')
        return 0
    import electrolites
    electrolites.patch_all()
    somf_part()
    casci_part()
    uno_part()
    remote_part()
    print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
