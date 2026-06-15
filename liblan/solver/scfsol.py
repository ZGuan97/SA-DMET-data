# MF solvers for DMET impurity 

from pyscf import gto, scf, ao2mo
from pyscf.lib import logger
from scipy import linalg

from liblan.utils import rdiis

import numpy as np
import os



def rohf_solve_imp(hcore,eris,nelec,spin,max_mem,dm0=None,imp_inds=None,use_rdiis=False,verbose=logger.INFO):
    mol = gto.M()
    mol.verbose = verbose
    mol.incore_anyway = True
    mol.nelectron = nelec
    mol.spin = spin

    nao = hcore.shape[0]
    print('nao',nao)

    mf = scf.rohf.ROHF(mol).x2c()
    mf.max_memory = max_mem
    mf.mo_energy = np.zeros((nao))
    mf.max_cycle = 1000
    mf.diis_space = 8
    mf.init_guess = '1e'
    mf.level_shift = .2


    mf.get_hcore = lambda *args: hcore
    mf.get_ovlp = lambda *args: np.eye(nao)
    mf._eri = ao2mo.restore(8, eris, nao)

    if not use_rdiis:
        mf.DIIS = scf.ADIIS

    if use_rdiis:
        rdiis.tag_rdiis_(mf,reg='P',imp_inds=list(range(len(imp_inds))),power=0.5)
        mf.diis_space = 24
        mf.init_guess = '1e'
        mf.level_shift = .3
        mf.max_cycle = 20000

    if dm0 is None:
        mf.kernel()
    else:
        if dm0.shape != hcore.shape:
            bath_size = hcore.shape[0]-dm0.shape[0]
            dm0 = linalg.block_diag(dm0,np.eye(bath_size)*(nelec-np.trace(dm0))/bath_size)
        mf.kernel(dm0)
    return mf


def rohf_solve_imp_ene(hcore,eris,nelec,spin,max_mem,dm0=None,imp_inds=None,use_rdiis=False,verbose=logger.INFO,caoas=None,act_inds=None,dm_uo=None,big_mf=None):
    mol = gto.M()
    mol.verbose = verbose
    mol.incore_anyway = True
    mol.nelectron = nelec
    mol.spin = spin

    nao = hcore.shape[0]
    print('nao',nao)

    mf = scf.rohf.ROHF(mol).x2c()
    mf.max_memory = max_mem
    mf.mo_energy = np.zeros((nao))
    mf.max_cycle = 1000
    mf.diis_space = 8
    mf.init_guess = '1e'
    # mf.level_shift = .2
    mf.level_shift = .0


    mf.get_hcore = lambda *args: hcore
    mf.get_ovlp = lambda *args: np.eye(nao)
    mf._eri = ao2mo.restore(8, eris, nao)

    if not use_rdiis:
        mf.DIIS = scf.ADIIS

    if use_rdiis:
        rdiis.tag_rdiis_(mf,reg='dS',imp_inds=list(range(len(imp_inds))),power=0.5)
        mf.diis_space = 24
        mf.init_guess = '1e'
        mf.level_shift = .3
        mf.max_cycle = 20000
        # mf.conv_tol = 5e-4
        # mf.conv_tol_grad = 0.05

    if dm0 is None:
        mf.kernel(caoas = caoas,act_inds=act_inds,dm_uo=dm_uo,e_imp=True)
    else:
        if dm0.shape != hcore.shape:
            bath_size = hcore.shape[0]-dm0.shape[0]
            dm0 = linalg.block_diag(dm0,np.eye(bath_size)*(nelec-np.trace(dm0))/bath_size)
        mf.kernel(dm0=dm0,caoas = caoas,act_inds=act_inds,dm_uo=dm_uo,e_imp=True,big_mf = big_mf)
    return mf


