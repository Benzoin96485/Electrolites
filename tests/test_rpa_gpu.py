"""dRPA on the GPU (``electrolites.rpa_gpu``, FEATURE_TARGETS P8) against
PySCF's ``gw.rpa.RPA`` on the same orbitals.

    python tests/test_rpa_gpu.py
"""
import sys

from pyscf import dft as cpu_dft
from pyscf import gto
from pyscf import scf as cpu_scf
from pyscf.gw import rpa as cpu_rpa
from gpu4pyscf import dft, scf

from electrolites import rpa
from electrolites.rpa_gpu import RPA

fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:52s} {detail}', flush=True)


water = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
              basis='def2-svp', verbose=0)
gly = gto.M(atom='/global/homes/w/weiliang/vibeqc/Electrolites/benchmarks/'
            'molecules/glycine.xyz', basis='def2-svp', verbose=0)
for label, mol, mk in (('water PBE', water, lambda m: dft.RKS(m, xc='pbe')),
                       ('water HF', water, scf.RHF),
                       ('glycine PBE', gly, lambda m: dft.RKS(m, xc='pbe')),
                       ('water DF-PBE (the SCF\'s auxbasis)', water,
                        lambda m: dft.RKS(m, xc='pbe').density_fit())):
    mf = mk(mol).run(conv_tol=1e-11)
    for frz in (None, 1):
        g = RPA(mf, frozen=frz)
        g.kernel()
        c = cpu_rpa.RPA(mf.to_cpu(), frozen=frz)
        c.kernel()
        err = max(abs(g.e_corr - c.e_corr), abs(g.e_hf - c.e_hf))
        report(f'{label}, frozen={frz}: E_corr, E_hf', err < 1e-9, f'{err:.1e}')

# electrolites.rpa on the device against the host, exact and fitted SCF
oh2p = gto.M(atom='O 0 0 .05; H 0 -.757 .587; H .1 .79 .55', basis='def2-svp',
             charge=1, spin=1, verbose=0)
h2o = gto.M(atom=oh2p.atom, basis='def2-svp', verbose=0)
h2t = gto.M(atom='H 0 0 0; H 0 0 .9', basis='def2-svp', spin=2, verbose=0)
for label, mol, xc, fit, opts in (
        ('RHF', h2o, None, False, dict(frozen=1)),
        ('RKS PBE', h2o, 'pbe', False, {}),
        ('DF-RKS PBE0, E_xx fitted', h2o, 'pbe0', True, dict(frozen=1, exx='fit')),
        ('RKS PBE, sigma-functional', h2o, 'pbe', True, dict(sigma='PBE_S1')),
        ('UHF', oh2p, None, False, {}),
        ('DF-UKS PBE0', oh2p, 'pbe0', True, dict(frozen=1)),
        ('UKS TPSS', oh2p, 'tpss', False, dict(frozen=1)),
        ('UKS CAM-B3LYP', oh2p, 'camb3lyp', False, {}),
        ('H2 triplet, no beta electron', h2t, None, False, {}),
        ('DF H2 triplet, no beta electron', h2t, None, True, {})):
    u = mol.spin > 0
    if xc is None:
        mf = (cpu_scf.UHF if u else cpu_scf.RHF)(mol)
    else:
        mf = (cpu_dft.UKS if u else cpu_dft.RKS)(mol, xc=xc)
        mf.grids.prune = None
    if fit:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.conv_tol_grad = 1e-9
    mf.run(conv_tol=1e-13)
    c, g = rpa.RPA(mf, **opts).run(), rpa.RPA(mf.to_gpu(), **opts).run()
    e = max(abs(c.e_hf - g.e_hf), abs(c.e_corr - g.e_corr))
    d = abs(c.make_rdm1() - g.make_rdm1().get()).max()
    x = abs(c.gradient() - g.gradient()).max()
    report(f'{label}: energy, density, gradient', e < 1e-9 and d < 1e-7 and x < 1e-7,
           f'{e:.1e} {d:.1e} {x:.1e}')

print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
sys.exit(1 if fails else 0)
