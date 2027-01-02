"""Restricted TD derivative setup shared by gradients, densities and Hessians."""
from numbers import Integral, Real

import numpy as np
from pyscf import ao2mo, lib
from pyscf.dft.gen_grid import BLKSIZE

from . import _td_response
from ._population import array_module, host


def _workspace(mf, pairs, kind, block_size, second, hybrid, max_cycle, *, nfields=0, fixed=False,
               full=False):
    """Estimate incremental workspace in decimal MB, excluding the input SCF."""
    mol = mf.mol
    n, m = mol.nao, nfields+(0 if fixed else 3*mol.natm)
    # Adjoint Krylov basis and AO densities shared with the gradient.
    words = max_cycle*pairs+40*n*n
    cpu = array_module(mf.mo_coeff) is np
    if mol.has_ecp() and not fixed:
        # Cartesian derivative basis (l-1,l+1), its overlap and transforms.
        # This host workspace is also needed when the TD solve is on GPU.
        l, count = mol._bas[:, [1, 3]].T
        ncart = int(count @ ((l+1)*(l+2)//2))
        nd = int(count @ (l*(l+1)//2+(l+2)*(l+3)//2))
        words += nd*nd + 3*nd*(ncart+2*n) + 12*n*n
    if second:
        # AO derivatives, response matrices and eigensolver work.
        words += 32*m*n*n+6*pairs*pairs+12*m*m
        if full:
            # Two n-by-n blocks, Cholesky/squared spectrum, both signs
            # and their projected sources. No 2n-by-2n eigenproblem.
            words += 12*pairs*pairs+12*m*pairs+4*min(pairs, 32)*n*n
    if second and cpu:
        # The direct ERI pass and batched response actions run separately.
        # At most 11 density contractions, each with nine Cartesian outputs,
        # plus per-thread reductions and a shell quartet integral buffer.
        threads = lib.num_threads()
        shell = int(np.diff(mol.ao_loc_nr()).max())
        if fixed:
            direct = 2*(1+threads)*max(m, min(32, pairs))*n*n+threads*shell**4
        else:
            direct = 11*9*(1+threads)*n*n+9*threads*shell**4
        transform = 0 if kind else max(128, n)*(n*(n+1)//2+ao2mo.incore.BLOCK)
        words += max(direct, transform, 6*min(32, pairs)*n*n)
    if cpu and mf._eri is None and (mol.incore_anyway or mf._is_mem_enough()):
        # PySCF may build its optional eightfold packed *undifferentiated*
        # ERI cache on the first J/K call if the input did not have one.
        npair = n*(n+1)//2
        words += npair*(npair+1)//2
    if kind:
        nvar = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[kind]
        # The polarized LXC transform carries four spin-component indices.
        derivatives = 2*(2*nvar)**(4 if second else 3)+2*(2*nvar)**2
        # The Becke denominator, numerator and product carry Cartesian
        # Hessians, while individual pair switches touch at most nine axes.
        grid = 80*m if fixed else (8 if second else 3)*m*m
        words += block_size*(24*m*n+grid+derivatives+800)
        # The SCF response generator caches rho, Vxc and Fxc over the
        # supplied grid. Include an AO evaluation batch as well.
        points = getattr(mf.grids.weights, 'size', 0)
        words += points*(4*nvar+4*nvar*nvar)
        words += min(points, 1200*BLKSIZE)*n*(2 if kind == 'LDA' else 5)
    extra = 0.
    if not cpu:
        from . import _tda_gpu
        extra = _tda_gpu.workspace(mol, pairs, second, hybrid, batch=m)
    return 8.e-6*words+extra


def prepare(td, state, block_size, root_tol, max_memory=None, *,
            second=False, tda_only=True, max_cycle=80, nfields=0, fixed=False,
            scalar_ecp=False):
    """Validate a restricted derivative calculation and separate the solvent.

    Both spin sectors support full response for gradients and relaxed
    properties. Second derivatives can explicitly request full response.
    """
    mf = td._scf
    if scalar_ecp and (second or getattr(mf, 'with_solvent', None) is not None):
        raise NotImplementedError('scalar ECPs require a first-order vacuum property')
    if max_memory is None:
        max_memory = mf.max_memory
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1
            or not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1
            or any(not isinstance(a, Real) or isinstance(a, bool) or not np.isfinite(a) or a <= 0
                   for a in (root_tol, max_memory))):
        raise ValueError('use positive tolerances, memory limit and integer block size')
    xp = array_module(mf.mo_coeff)
    if xp is not np and mf.mo_coeff.device.id != xp.cuda.runtime.getDevice():
        raise ValueError('activate the GPU holding the reference orbitals')
    solvent = None
    if getattr(mf, 'with_solvent', None) is not None:
        from . import _tda_cpcm
        td, solvent = _tda_cpcm.prepare(td)
        mf = td._scf
    if xp is not np:
        from . import _tda_gpu
        _tda_gpu.check_reference(td, tda_only=tda_only)
    amps = _td_response._amplitudes(td, state, scalar_ecp=scalar_ecp)
    _, occ, _, plus, _, tda = amps
    if not tda and tda_only:
        raise NotImplementedError('requires a Tamm-Dancoff root')
    if getattr(td, 'wfnsym', None) is not None:
        raise NotImplementedError('use the full response space without a symmetry filter')
    mol = mf.mol
    if len(occ) != mol.nao:
        raise NotImplementedError('requires a complete orbital basis')
    kind, exchange = _td_response._functional(mf)
    work = _workspace(mf, plus.size, kind, block_size, second, bool(exchange), max_cycle,
                      nfields=nfields, fixed=fixed, full=not tda)
    if solvent is not None:
        work += solvent.workspace(second, nfields=nfields, fixed=fixed)
    if work > max_memory:
        raise MemoryError(f'estimated TD derivative workspace {work:.1f} MB exceeds max_memory')
    if xp is not np:
        _tda_gpu.check_memory(work)
    if kind and second:
        from . import _tda_grid
        _tda_grid.check(mf, fixed=fixed)
    c = mf.mo_coeff
    if not xp.allclose(c.T @ mf.get_ovlp() @ c, xp.eye(mol.nao), rtol=0., atol=1e-8):
        raise ValueError('nonorthonormal reference orbitals')
    if solvent is not None:
        solvent.build()
        solvent.check_ground(mf)
    return td, amps, solvent, work


def solvated_response(td, state, *, block_size=512, tol=1.e-10, max_cycle=80,
                      root_tol=1.e-6, max_memory=None):
    """Solve the restricted orbital adjoint without nuclear derivatives.

    The ground-state response is static, including for vertical excitation.
    The transition term in the symmetric X+Y equation uses the TD dielectric
    only for singlets. Both channels enter the relaxed density.
    """
    bare, amps, solvent, work = prepare(td, state, block_size, root_tol, max_memory,
                                        tda_only=False, max_cycle=max_cycle)
    if solvent is None:
        raise NotImplementedError('requires a solvated TD reference')
    r = _td_response.quadratic(bare, amps, solvent=solvent, block_size=block_size,
                               tol=tol, max_cycle=max_cycle, root_tol=root_tol)
    return bare, r, solvent, work


def scalar_ecp_gradient(td):
    """An explicit ECP nuclear derivative requires a field-free reference."""
    from . import excited_population
    enabled = excited_population._scalar_ecp(td)
    if enabled:
        from . import tda_response
        tda_response._field_free(td, None)
        energy = td._scf.e_tot
        if energy is None or not np.isfinite(float(energy)):
            raise ValueError('require a finite SCF energy')
    return enabled


def core_generator(driver, mol):
    """Effective point charges and both scalar potential and AO motion."""
    if not mol.has_ecp():
        return driver.hcore_generator(mol)
    from ._scalar_ecp import _without_ecp, ecp_derivative_generator
    bare = driver.hcore_generator(_without_ecp(mol))
    ecp = ecp_derivative_generator(mol)
    return lambda atom: bare(atom)+ecp(atom)


def gpu_core(driver, mol, total):
    """Contract non-ECP terms on device and the semilocal integral on host."""
    import cupy as cp
    from gpu4pyscf.grad import rhf
    from gpu4pyscf.df import int3c2e

    bare = mol
    if mol.has_ecp():
        from ._scalar_ecp import _without_ecp, ecp_derivative_generator
        bare = _without_ecp(mol)
    h = cp.asarray(driver.get_hcore(bare))
    grad = rhf.contract_h1e_dm(bare, h, total, hermi=1)
    grad += host(int3c2e.get_dh1e(bare, total))
    if bare is not mol:
        ecp = ecp_derivative_generator(mol)
        dm = host(total)
        for a in range(mol.natm):
            grad[a] += np.einsum('xij,ji->x', ecp(a), dm)
    return grad
