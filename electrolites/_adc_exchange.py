"""Conventional ADC(2) four-virtual contractions by unsymmetrized AO exchange."""
import cupy as cp

from ._adc_df import _Spin


class Exchange:
    """Share one conventional Schwarz optimizer across the spin channels."""

    def __init__(self, mol, *virtual):
        if mol.omega:
            raise NotImplementedError('conventional ADC requires full Coulomb integrals')
        self.mol = mol
        self.virtual = virtual
        self.opt = None

    def spin(self, index):
        return _Spin(self, index)

    def ladder(self, tau, left, right):
        """Return L_ijab = sum_cd (ac|bd) tau_ijcd in the two virtual bases.

        Each ordered ij density can be real nonsymmetric. For equal
        spins the input is already antisymmetric in c,d and the sum
        runs over both orders. No extra exchange or factor of two.
        """
        from gpu4pyscf.scf import jk

        a, b = self.virtual[left], self.virtual[right]
        if tau.ndim != 4 or tau.shape[2:] != (a.shape[1], b.shape[1]):
            raise ValueError('inconsistent spin dimensions in ADC exchange')
        if tau.size == 0:
            return cp.zeros_like(tau)
        if self.opt is None:
            self.opt = jk._VHFOpt(self.mol, 1.e-14).build()
        # Limit the two basis changes and exchange intermediates to a
        # batch of AO matrices, independent of the number of hole pairs.
        x = tau.reshape(-1, *tau.shape[2:])
        y = cp.empty(x.shape, dtype=x.dtype)
        r = cp.cuda.runtime
        pool = cp.get_default_memory_pool()
        free = r.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            free = min(free, pool.get_limit()-pool.used_bytes())
        nao = self.opt.sorted_mol.nao
        block = min(len(x), max(1, min(256 << 20, free//32)//(8*nao**2)))
        for start in range(0, len(x), block):
            sl = slice(start, start+block)
            dm = a @ x[sl] @ b.T
            k = jk.get_k(self.mol, dm, hermi=0, vhfopt=self.opt)
            y[sl] = a.T @ k @ b
            del dm, k
        return y.reshape(tau.shape)
