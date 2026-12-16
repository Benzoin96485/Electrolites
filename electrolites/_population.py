"""Array and density conventions shared by molecular population analyses."""
import numpy as np


def array_module(a):
    if hasattr(a, '__cuda_array_interface__'):
        import cupy
        return cupy
    return np


def host(a):
    if isinstance(a, (tuple, list)):
        return np.asarray([host(block) for block in a])
    return a.get() if hasattr(a, '__cuda_array_interface__') else np.asarray(a)


def real_array(xp, a, name):
    a = xp.asarray(a)
    if a.dtype.kind == 'c':
        raise NotImplementedError(f'{name} must be real')
    if not bool(xp.isfinite(a).all()):
        raise ValueError(f'{name} must be finite')
    return a.astype(xp.float64, copy=False)


def spin_dm(mf, dm):
    """Use the input density's backend. Return spin blocks in original AO order."""
    mol = mf.mol
    if hasattr(mol, 'lattice_vectors'):
        raise NotImplementedError('molecular population analysis only')
    if dm is None:
        if not getattr(mf, 'converged', True):
            raise ValueError('converge the SCF or supply an explicit density')
        dm = mf.make_rdm1()
    xp = array_module(dm[0] if isinstance(dm, (list, tuple)) else dm)
    d = real_array(xp, dm, 'density')
    if d.shape == (mol.nao, mol.nao):
        if mol.spin:
            raise ValueError('open shells need alpha and beta density matrices')
        d = xp.stack((d * .5, d * .5))
    if d.shape != (2, mol.nao, mol.nao) or not bool(xp.allclose(
            d, d.transpose(0, 2, 1), atol=1e-10, rtol=0)):
        raise ValueError('expected symmetric total or alpha/beta AO densities')
    return xp, d
