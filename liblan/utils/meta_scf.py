# MF solvers for DMET impurity 

from pyscf.lib import logger
from scipy import linalg

import numpy as np

import time

from functools import reduce
import scipy.linalg
from pyscf import lib
from pyscf.lib import logger
from pyscf.scf import chkfile
from pyscf import __config__


from liblan.dmet import ssdmet
from functools import reduce

WITH_META_LOWDIN = getattr(__config__, 'scf_analyze_with_meta_lowdin', True)
PRE_ORTH_METHOD = getattr(__config__, 'scf_analyze_pre_orth_method', 'ANO')
MO_BASE = getattr(__config__, 'MO_BASE', 1)
TIGHT_GRAD_CONV_TOL = getattr(__config__, 'scf_hf_kernel_tight_grad_conv_tol', True)
MUTE_CHKFILE = getattr(__config__, 'scf_hf_SCF_mute_chkfile', False)

def make_step(dm,ovlp,amp):
    s = ovlp
    dmx = []
    for i in range(2):
        p = dm[i] @ s 
        q = np.eye(s.shape[0])-p

        x = np.random.randn(dm[i].shape[0],dm[i].shape[1])*amp
        px = reduce(np.dot,[p,x,q.T])+reduce(np.dot,[q,x,p.T])
        
        dmx_i = reduce(np.dot,[scipy.linalg.expm(-px),dm[i],scipy.linalg.expm(px)])
        dmx.append(dmx_i)

    return np.asarray(dmx)

def check_acc(dmx,mf,dm_history,ent):
    success = 1
    for i in range(len(dm_history)):
        dist = np.trace((dmx[0]-dm_history[i][0]) @ (dmx[0]-dm_history[i][0]).T)/2 + np.trace((dmx[1]-dm_history[i][1]) @ (dmx[1]-dm_history[i][1]).T)/2
        acc = 1-np.exp(-dist)

        if np.random.rand() < acc:
            pass 
        else:
            success = 0
            break 
    
    vmf = lib.StreamObject()
    vmf.make_rdm1 = lambda *args: (dmx[0],dmx[1])
    vmf.get_ovlp = mf.get_ovlp
    vmf.mol = mf.mol

    a,ent1,b = ssdmet.get_dmet_as_props(vmf,mf.imp_inds)
    logger.info(mf, '----------Trial EnvPolEntropy %.3f', ent1)
    
    acc = min(1,np.exp((ent-ent1)/2))

    if np.random.rand() < acc:
        pass 
    else:
        success = 0

    return success

def kernel(mf, conv_tol=1e-10, conv_tol_grad=None,dump_chk=True, dm0=None, callback=None, conv_check=True, **kwargs):

    """ Driver for hybrid MD/GSA SCF """


    if 'init_dm' in kwargs:
        raise RuntimeError('''
You see this error message because of the API updates in pyscf v0.11.
Keyword argument "init_dm" is replaced by "dm0"''')
    cput0 = (time.process_time(), time.perf_counter())
    if conv_tol_grad is None:
        conv_tol_grad = np.sqrt(conv_tol)
        logger.info(mf, 'Set gradient conv threshold to %g', conv_tol_grad)

    mol = mf.mol
    if dm0 is None:
        dm = mf.get_init_guess(mol, mf.init_guess)
    else:
        dm = dm0

    h1e = mf.get_hcore(mol)
    vhf = mf.get_veff(mol, dm)
    e_tot = mf.energy_tot(dm, h1e, vhf)
    logger.info(mf, 'init E= %.15g', e_tot)

    scf_conv = False
    mo_energy = mo_coeff = mo_occ = None

    s1e = mf.get_ovlp(mol)
    cond = lib.cond(s1e)
    logger.debug(mf, 'cond(S) = %s', cond)
    if np.max(cond)*1e-17 > conv_tol:
        logger.warn(mf, 'Singularity detected in overlap matrix (condition number = %4.3g). '
                    'SCF may be inaccurate and hard to converge.', np.max(cond))

    # Skip SCF iterations. Compute only the total energy of the initial density
    if mf.max_cycle <= 0:
        fock = mf.get_fock(h1e, s1e, vhf, dm)  # = h1e + vhf, no DIIS
        mo_energy, mo_coeff = mf.eig(fock, s1e)
        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        return scf_conv, e_tot, mo_energy, mo_coeff, mo_occ

    if isinstance(mf.diis, lib.diis.DIIS):
        mf_diis = mf.diis
    elif mf.diis:
        assert issubclass(mf.DIIS, lib.diis.DIIS)
        mf_diis = mf.DIIS(mf, mf.diis_file)
        mf_diis.space = mf.diis_space
        mf_diis.rollback = mf.diis_space_rollback
    else:
        mf_diis = None

    if dump_chk and mf.chkfile:
        # Explicit overwrite the mol object in chkfile
        # Note in pbc.scf, mf.mol == mf.cell, cell is saved under key "mol"
        chkfile.save_mol(mol, mf.chkfile)

    # A preprocessing hook before the SCF iteration
    mf.pre_kernel(locals())

    mf.dm_history = []

    cput1 = logger.timer(mf, 'initialize scf', *cput0)
    for cycle in range(mf.max_cycle):
        dm_last = dm
        last_hf_e = e_tot

        fock = mf.get_fock(h1e, s1e, vhf, dm, cycle, mf_diis)
        mo_energy, mo_coeff = mf.eig(fock, s1e)
        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        mf.dm_history.append(dm)
        # attach mo_coeff and mo_occ to dm to improve DFT get_veff efficiency
        dm = lib.tag_array(dm, mo_coeff=mo_coeff, mo_occ=mo_occ)
        vhf = mf.get_veff(mol, dm, dm_last, vhf)
        e_tot = mf.energy_tot(dm, h1e, vhf)

        # Here Fock matrix is h1e + vhf, without DIIS.  Calling get_fock
        # instead of the statement "fock = h1e + vhf" because Fock matrix may
        # be modified in some methods.
        fock = mf.get_fock(h1e, s1e, vhf, dm)  # = h1e + vhf, no DIIS
        norm_gorb = np.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock))
        if not TIGHT_GRAD_CONV_TOL:
            norm_gorb = norm_gorb / np.sqrt(norm_gorb.size)
        norm_ddm = np.linalg.norm(dm-dm_last)
        logger.info(mf, 'cycle= %d E= %.15g  delta_E= %4.3g  |g|= %4.3g  |ddm|= %4.3g',
                    cycle+1, e_tot, e_tot-last_hf_e, norm_gorb, norm_ddm)

        # hopping
        if norm_gorb < 5e-1:
            vmf = lib.StreamObject()
            vmf.make_rdm1 = lambda *args: (dm[0],dm[1])
            vmf.get_ovlp = mf.get_ovlp
            vmf.mol = mf.mol

            a,ent,b = ssdmet.get_dmet_as_props(vmf,mf.imp_inds)
            logger.info(mf, '----------EnvPolEntropy %.3f', ent)

            if ent > 0.1:
                att_flag = 0
                for att in range(mf.meta_max_trial):
                    dmx = make_step(dm,mf.get_ovlp(),amp=0.01)

                    acc = check_acc(dmx,mf,mf.dm_history,ent)

                    if acc:
                        dm = dmx    # accept movement 
                        mf_diis._bookkeep = mf_diis._bookkeep[:0]   # Reset DIIS
                        att_flag = 1

                    if att_flag:
                        break 

                if not att_flag:
                    logger.error(mf,'Meta SCF failed after %s att.',att)
                    exit()
                else:
                    logger.info(mf,'Meta SCF hop successful after %s att.',att)


        if callable(mf.check_convergence):
            scf_conv = mf.check_convergence(locals())
        elif abs(e_tot-last_hf_e) < conv_tol and norm_gorb < conv_tol_grad:
            scf_conv = True

        if dump_chk:
            mf.dump_chk(locals())

        if callable(callback):
            callback(locals())

        cput1 = logger.timer(mf, 'cycle= %d'%(cycle+1), *cput1)

        if scf_conv:
            break

    if scf_conv and conv_check:
        # An extra diagonalization, to remove level shift
        #fock = mf.get_fock(h1e, s1e, vhf, dm)  # = h1e + vhf
        mo_energy, mo_coeff = mf.eig(fock, s1e)
        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        dm, dm_last = mf.make_rdm1(mo_coeff, mo_occ), dm
        dm = lib.tag_array(dm, mo_coeff=mo_coeff, mo_occ=mo_occ)
        vhf = mf.get_veff(mol, dm, dm_last, vhf)
        e_tot, last_hf_e = mf.energy_tot(dm, h1e, vhf), e_tot

        fock = mf.get_fock(h1e, s1e, vhf, dm)
        norm_gorb = np.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock))
        if not TIGHT_GRAD_CONV_TOL:
            norm_gorb = norm_gorb / np.sqrt(norm_gorb.size)
        norm_ddm = np.linalg.norm(dm-dm_last)

        conv_tol = conv_tol * 10
        conv_tol_grad = conv_tol_grad * 3
        if callable(mf.check_convergence):
            scf_conv = mf.check_convergence(locals())
        elif abs(e_tot-last_hf_e) < conv_tol or norm_gorb < conv_tol_grad:
            scf_conv = True
        logger.info(mf, 'Extra cycle  E= %.15g  delta_E= %4.3g  |g|= %4.3g  |ddm|= %4.3g',
                    e_tot, e_tot-last_hf_e, norm_gorb, norm_ddm)
        if dump_chk:
            mf.dump_chk(locals())

    logger.timer(mf, 'scf_cycle', *cput0)
    # A post-processing hook before return
    mf.post_kernel(locals())
    return scf_conv, e_tot, mo_energy, mo_coeff, mo_occ

def tag_meta_scf_(mf,imp_inds=None):
    mf.imp_inds = imp_inds 
    mf.meta_max_trial = 100

