# Regularized DIIS technique
# Reg terms could be bare polarization, dS, ...

import numpy as np 
import scipy.linalg as linalg
from pyscf.lib import logger
from pyscf.scf import diis
from pyscf import scf, lib, gto
from pyscf.scf.rohf import get_roothaan_fock
from pyscf.scf import hf

from liblan.dmet import ssdmet
from liblan.utils import pyscf_diis
from functools import reduce

import numpy
import scipy.linalg
from pyscf.lib import logger
from pyscf.lib import misc
from pyscf import __config__

INCORE_SIZE = getattr(__config__, 'lib_diis_incore_size', 10000000)  # 80 MB
BLOCK_SIZE  = getattr(__config__, 'lib_diis_block_size', 20000000)  # ~ 160/320 MB

# Use this to change HF/KS objects into ATDIIS-assisted ones
def tag_atdiis_(mf,reg='dS',imp_inds=None,tol=1):

    def get_fock(mf, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, diis=None,
             diis_start_cycle=None, level_shift_factor=None, damp_factor=None):

        if h1e is None: h1e = mf.get_hcore()
        if s1e is None: s1e = mf.get_ovlp()
        if vhf is None: vhf = mf.get_veff(mf.mol, dm)
        if dm is None: dm = mf.make_rdm1()
        if isinstance(dm, np.ndarray) and dm.ndim == 2:
            dm = np.array((dm*.5, dm*.5))

        focka = h1e + vhf[0]
        fockb = h1e + vhf[1]
        f = get_roothaan_fock((focka,fockb), dm, s1e)
        if cycle < 0 and diis is None:  # Not inside the SCF iteration
            return f

        if diis_start_cycle is None:
            diis_start_cycle = mf.diis_start_cycle
        if level_shift_factor is None:
            level_shift_factor = mf.level_shift
        if damp_factor is None:
            damp_factor = mf.damp

        dm_tot = dm[0] + dm[1]
        if 0 <= cycle < diis_start_cycle-1 and abs(damp_factor) > 1e-4:
            raise NotImplementedError('ROHF Fock-damping')

        if diis and cycle >= diis_start_cycle:
            f = diis.update(s1e, dm_tot, f, [dm[0],dm[1]], mf, h1e, vhf)

        if abs(level_shift_factor) > 1e-4:
            f = hf.level_shift(s1e, dm_tot*.5, f, level_shift_factor)
        f = lib.tag_array(f, focka=focka, fockb=fockb)
        return f

    class ATDIIS(lib.diis.DIIS):
        def __init__(self, mf=None, filename=None):
            lib.diis.DIIS.__init__(self, mf, filename)
            self.rollback = False
            self.space = 8
            self.reg = reg 
            self.imp_inds = imp_inds
            self.at_cyc = 0

        def get_err_vec1(self, s, d, f, dm):
            '''error vector = SDF - FDS'''
            if isinstance(f, np.ndarray) and f.ndim == 2:
                sdf = reduce(np.dot, (s,d,f))
                errvec = sdf.T.conj() - sdf

                if self.reg == 'dS':
                    vmf = lib.StreamObject()
                    vmf.make_rdm1 = lambda *args: (dm[0],dm[1])
                    vmf.get_ovlp = lambda *args: s 
                    vmf.mol = gto.M()
                    vmf.mol.spin = 1

                    a,ent,b = ssdmet.get_dmet_as_props(vmf,self.imp_inds)
                    logger.info(self, '----------ATDDIS-Entropy %.3f', ent)
                    logger.info(self, '----------debug %.3f', np.linalg.norm(errvec))
                    logger.info(self, '----------alter %s', self.at_cyc)
                    flag = np.abs(ent) > 0.1 and np.linalg.norm(errvec) < tol

                    if flag:
                        self.at_cyc = 1
                    else:
                        self.at_cyc = 0


            elif isinstance(f, np.ndarray) and f.ndim == 3 and s.ndim == 3:
                errvec = []
                for i in range(f.shape[0]):
                    sdf = reduce(np.dot, (s[i], d[i], f[i]))
                    errvec.append((sdf.T.conj() - sdf))
                errvec = np.vstack(errvec)

            elif f.ndim == s.ndim+1 and f.shape[0] == 2:  # for UHF
                nao = s.shape[-1]
                s = lib.asarray((s,s)).reshape(-1,nao,nao)
                return self.get_err_vec1(s, d.reshape(s.shape), f.reshape(s.shape),dm)
            else:
                raise RuntimeError('Unknown SCF DIIS type')
            return errvec

        def update(self, s, d, f, dm, *args, **kwargs):
            errvec = self.get_err_vec1(s, d, f, dm)
            logger.debug1(self, 'diis-norm(errvec)=%g', np.linalg.norm(errvec))
            if self.at_cyc:
                xnew = pyscf_diis.DIIS.update(self, f, xerr=errvec, alter=True)
                self._bookkeep = self._bookkeep[-1:]
            else:
                xnew = pyscf_diis.DIIS.update(self, f, xerr=errvec, alter=False)

            if self.rollback > 0 and len(self._bookkeep) == self.space:
                self._bookkeep = self._bookkeep[-self.rollback:]
            return xnew

        def extrapolate(self, nd=None, alter=False):
            if nd is None:
                nd = self.get_num_vec()
            if nd == 0:
                raise RuntimeError('No vector found in DIIS object.')

            h = self._H[:nd+1,:nd+1]
            g = numpy.zeros(nd+1, h.dtype)
            g[0] = 1

            w, v = scipy.linalg.eigh(h)
            if numpy.any(abs(w)<1e-14):
                logger.debug(self, 'Linear dependence found in DIIS error vectors.')
                idx = abs(w)>1e-14
                c = numpy.dot(v[:,idx]*(1./w[idx]), numpy.dot(v[:,idx].T.conj(), g))
            else:
                try:
                    c = numpy.linalg.solve(h, g)
                except numpy.linalg.linalg.LinAlgError as e:
                    logger.warn(self, ' diis singular, eigh(h) %s', w)
                    raise e
            logger.debug1(self, 'diis-c %s', c)
            
            if alter:
                ct = (numpy.eye(c[1:].shape[0])-2/c[1:].shape[0]*numpy.outer(numpy.ones(c[1:].shape[0]),numpy.ones(c[1:].shape[0]))) @ -c[1:]
                c[1:] = ct 

            xnew = None
            for i, ci in enumerate(c[1:]):
                xi = self.get_vec(i)
                if xnew is None:
                    xnew = numpy.zeros(xi.size, c.dtype)
                for p0, p1 in misc.prange(0, xi.size, BLOCK_SIZE):
                    xnew[p0:p1] += xi[p0:p1] * ci
            return xnew

    mf.get_fock = lambda *args: get_fock(mf,*args) 
    mf.DIIS = ATDIIS
    return mf


