from liblan.soc import siso
from liblan.solver import mcscfsol_pt2
from liblan.dmet import ssdmet

from pyscf import gto, scf, mcscf, lib
from pyscf.mcscf import avas 
from pyscf.tools import molden
from pyscf.lib import logger

import os
import numpy as np

def casscf_aug(mf_imp,mol_aug,statelis,title):
    # CASSCF in EOPSCF root

    mol_aug.verbose = 4

    casinfo_fname = title + '_cas_info'
    if not os.path.isfile(casinfo_fname):
        logger.error(mf_imp,'Failed to read CAS briefings.')
        exit()

    ncasorb,ncaselec,casorbind = ssdmet.read_cas_info(casinfo_fname)
    solver = mcscfsol.sacasscf_solve_imp(mf_imp,mol_aug,ncasorb,ncaselec,casorbind,statelis,avas=False)

    ssdmet.opt_energy = solver.e_states

    Ha2cm = 219474.63

    np.savetxt(title+'_opt.txt',(solver.e_states-np.min(solver.e_states))*Ha2cm,fmt='%.6f')

def cassi_so_aug(mf_imp,mol_aug,statelis,title,caoas=None):
    mol_aug.verbose = 4

    casinfo_fname = title + '_cas_info'
    if not os.path.isfile(casinfo_fname):
        logger.error(mf_imp,'Failed to read CAS briefings.')
        exit()

    ncasorb,ncaselec,casorbind = ssdmet.read_cas_info(casinfo_fname)
    solver = mcscfsol.sacasscf_solve_imp(mf_imp,mol_aug,ncasorb,ncaselec,casorbind,statelis,avas=False)

    ssdmet.opt_energy = solver.e_states

    Ha2cm = 219474.63

    np.savetxt(title+'_opt.txt',(solver.e_states-np.min(solver.e_states))*Ha2cm,fmt='%.6f')

    mysiso = siso.SISO(solver,statelis,title,mol_aug,eop=True,caoas=caoas)
    mysiso.kernel()

    Ha2cm = 219474.63
    np.savetxt(title+'_mag.txt',(mysiso.mag_energy-np.min(mysiso.mag_energy))*Ha2cm,fmt='%.6f')

def cassi_so(mol,statelis,aslabel,title,select='avas',nevpt2_ene=False,chk=None,max_cycle=1000):
    # AVAS for active space (manual OK)
    # aslabel : ['Co 3d']

    caschk_fname = title + '_cas_chk.h5'
    if not os.path.isfile(caschk_fname):

        # mf = scf.rohf.ROHF(mol).x2c().density_fit()
        mf = scf.rohf.ROHF(mol).x2c()
        if chk is None:
            chk_fname = title + '_rohf.chk'
        else:
            chk_fname = chk

        mf.chkfile = chk_fname
        mf.init_guess = 'chk'
        mf.level_shift = .1
        mf.max_cycle = max_cycle
        mf.max_memory = 100000
        mf.kernel()

        mf.analyze()

        if select == 'manual':
            with open(title+'_rohf_orbs.molden', 'w') as f1:
                molden.header(mol, f1)
                molden.orbital_coeff(mol, f1, mf.mo_coeff, ene=mf.mo_energy, occ=mf.mo_occ)

        if select == 'avas':
            as_3d = False
            as_4f = False
            for act_ao in aslabel:
                if '3d' in act_ao:
                    as_3d = True
                    avas_minao = 'def2tzvp'
                    print('avas active space using def2tzvp')
                elif '4f' in act_ao:
                    as_4f = True
                    basis_dir = '/lustre/home/1500017803/dmet/4f_SIM/basis/'
                    avas_minao = gto.load(basis_dir+'ano-rcc-vtzp.nw','Dy')
                    print('avas active space using ano-rcc')
            ncasorb,ncaselec,casorbind = avas.avas(mf, aslabel, threshold=0.5, minao=avas_minao, canonicalize=False)
            # ncasorb,ncaselec,casorbind = avas.avas(mf, aslabel, canonicalize=False)
            mc = mcscfsol_pt2.sacasscf_solve_imp(mf,mol,ncasorb,ncaselec,casorbind,statelis,avas=True,nevpt2_ene=nevpt2_ene)
            mcscfsol_pt2.sacasscf_dump_chk(mc,caschk_fname)
        elif select == 'manual':
            casinfo_fname = title + '_cas_info'
            if not os.path.isfile(casinfo_fname):
                logger.error(mf,'Failed to read CAS briefings.')
                exit()

            ncasorb,ncaselec,casorbind = ssdmet.read_cas_info(casinfo_fname)
            mc = mcscfsol_pt2.sacasscf_solve_imp(mf,mol,ncasorb,ncaselec,casorbind,statelis,nevpt2_ene=nevpt2_ene)
            mcscfsol_pt2.sacasscf_dump_chk(mc,caschk_fname)
            with open(title+'_cas_orbs.molden', 'w') as f1:
                molden.header(mol, f1)
                molden.orbital_coeff(mol, f1, mc.mo_coeff, ene=mc.mo_energy, occ=mc.mo_occ)
    else:
        mc = mcscfsol_pt2.sacasscf_load_chk(lib.StreamObject(),caschk_fname)
        
    # mc.fcisolver = mc.fcisolver.undo_state_average()
    # spin=3
    # from pyscf.fci.addons import _unpack_nelec
    # mc.nelecas = _unpack_nelec(mc.nelecas, spin)
    # mc.fcisolver.spin = spin
    # print('analyze root 40')
    # mc.analyze(ci=mc.ci[40])
    # print('analyze root 41')
    # mc.analyze(ci=mc.ci[41])

    mysiso = siso.SISO(mc,statelis,title,mol)
    mysiso.kernel()

    Ha2cm = 219474.63
    np.savetxt(title+'_opt.txt',(mc.e_states-np.min(mc.e_states))*Ha2cm,fmt='%.6f')
    np.savetxt(title+'_mag.txt',(mysiso.mag_energy-np.min(mysiso.mag_energy))*Ha2cm,fmt='%.6f')

    return 0

def cas_ae(mol,statelis,aslabel,title,select='avas',chk=None):
    # AVAS for active space (manual OK)
    # aslabel : ['Co 3d']

    caschk_fname = title + '_cas_chk.h5'
    if not os.path.isfile(caschk_fname):

        mf = scf.rohf.ROHF(mol).x2c()
        if chk is None:
            chk_fname = title + '_rohf.chk'
        else:
            chk_fname = chk

        mf.chkfile = chk_fname
        mf.init_guess = 'chk'
        mf.level_shift = .1
        mf.max_cycle = 1000
        mf.max_memory = 100000
        mf.kernel()

        if select == 'manual':
            with open(title+'_rohf_orbs.molden', 'w') as f1:
                molden.header(mol, f1)
                molden.orbital_coeff(mol, f1, mf.mo_coeff, ene=mf.mo_energy, occ=mf.mo_occ)

        if select == 'avas':
            ncasorb,ncaselec,casorbind = avas.avas(mf, aslabel, canonicalize=False)
            mc = mcscfsol_pt2.sacasscf_solve_imp(mf,mol,ncasorb,ncaselec,casorbind,statelis,avas=True,nevpt2_ene=nepvt2_ene)
            mcscfsol_pt2.sacasscf_dump_chk(mc,caschk_fname)
        elif select == 'manual':
            casinfo_fname = title + '_cas_info'
            if not os.path.isfile(casinfo_fname):
                logger.error(mf,'Failed to read CAS briefings.')
                exit()

            ncasorb,ncaselec,casorbind = ssdmet.read_cas_info(casinfo_fname)
            mc = mcscfsol_pt2.sacasscf_solve_imp(mf,mol,ncasorb,ncaselec,casorbind,statelis,nevpt2_ene=nepvt2_ene)
            mcscfsol_pt2.sacasscf_dump_chk(mc,caschk_fname)
            with open(title+'_cas_orbs.molden', 'w') as f1:
                molden.header(mol, f1)
                molden.orbital_coeff(mol, f1, mc.mo_coeff, ene=mc.mo_energy, occ=mc.mo_occ)

    else:
        mc = mcscfsol_pt2.sacasscf_load_chk(lib.StreamObject(),caschk_fname)

    Ha2cm = 219474.63
    np.savetxt(title+'_opt.txt',(mc.e_states-np.min(mc.e_states))*Ha2cm,fmt='%.6f')

    return 0
