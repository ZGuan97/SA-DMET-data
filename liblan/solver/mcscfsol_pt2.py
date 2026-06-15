# MCSCF solvers for DMET impurity 

from pyscf import gto, scf, mcscf, fci,mrpt
from pyscf.lib import logger

import h5py
import numpy as np

def casscf_solve_imp(solver_base,mol,ncasorb,ncaselec,casorbind,state,avas=False,nevpt2_ene=False):
    solver = mcscf.CASSCF(solver_base,ncasorb,ncaselec).state_specific_(state)

    if avas:
        mo = casorbind
    else:
        mo = solver.sort_mo(casorbind)  
    logger.info(solver,'CASSCF for excited state %s'%state)
    solver.run(mo,verbose = mol.verbose)

    return solver

def sacasscf_solve_imp(solver_base,mol,ncasorb,ncaselec,casorbind,statelis,avas=False,nevpt2_ene=False,
                       frozen=None, max_cycle=50):
    solver = mcscf.CASSCF(solver_base,ncasorb,ncaselec)

    if avas:
        mo = casorbind
    else:
        mo = solver.sort_mo(casorbind)
        
    solvers = []
    logger.info(solver,'Attempting SA-CASSCF with')
    for i in range(len(statelis)):
        if i == 0 and statelis[0]:
            newsolver = fci.direct_spin0.FCI(mol)
            newsolver.spin = 0
            fix_spin_shift = 0.5
            newsolver = fci.addons.fix_spin(newsolver,ss=(i/2)*(i/2+1),shift=fix_spin_shift)
            print('fix_spin parameter', fix_spin_shift, 'on spin multiplicity', 1)
            newsolver.nroots = statelis[0]
            solvers.append(newsolver)
            logger.info(solver,'%s states with spin multiplicity %s',statelis[0],0+1)
        elif statelis[i]:
            newsolver = fci.direct_spin1.FCI(mol)
            newsolver.spin = i
            # newsolver = fci.addons.fix_spin(newsolver,ss=(i/2)*(i/2+1),shift=.1)
            fix_spin_shift = 0.5
            newsolver = fci.addons.fix_spin(newsolver,ss=(i/2)*(i/2+1),shift=fix_spin_shift)
            print('fix_spin parameter', fix_spin_shift, 'on spin multiplicity', i+1)
            newsolver.nroots = statelis[i]
            solvers.append(newsolver)
            logger.info(solver,'%s states with spin multiplicity %s',statelis[i],i+1)

    statetot = sum(statelis)
    mcscf.state_average_mix_(solver, solvers, np.ones(statetot)/statetot)
    solver.chkfile = 'sacasscf.chk'
    solver.max_cycle = max_cycle
    print('casscf max_cycle', solver.max_cycle)
    solver.frozen = frozen
    solver.run(mo,verbose = mol.verbose)

    # if avas:
    #     solver.analyze()

    pre_soc_energies = np.sort(solver.e_states - np.min(solver.e_states))
    print('Pre SOC energies', pre_soc_energies)
    np.savetxt('Pre_SOC_energies', pre_soc_energies)

    logger.info(solver, 'NEVPT2 energy used %r', nevpt2_ene)
    if nevpt2_ene:
        for i in range(len(statelis)):
            if statelis[i]:
                e_corr = np.zeros(statelis[i])
                orbital = solver.mo_coeff
                nelecas = fci.addons._unpack_nelec(solver.nelecas, i)
                mc_ci = mcscf.CASCI(solver._scf, solver.ncas, solver.nelecas)
                print('CASCI fixed_spin_', (i/2)*(i/2+1))
                mc_ci.fcisolver.spin = i
                fix_spin_shift = 0.5
                mc_ci.fix_spin_(shift=fix_spin_shift, ss=(i/2)*(i/2+1))
                mc_ci.fcisolver.nroots = statelis[i]
                mc_ci.kernel(orbital)
                print('mc_ci.nelecas', mc_ci.nelecas)
                mc_ci.nelecas = fci.addons._unpack_nelec(solver.nelecas, i)
                print('mc_ci.nelecas', mc_ci.nelecas)
                for iroot in range(statelis[i]):
                    e_corr[iroot] = mrpt.NEVPT(mc_ci, root=iroot).kernel()
                # mc_ci.e_states[int(np.sum(statelis[:i])):int(np.sum(statelis[:Slis[i]+1]))] += e_corr
                try:
                    solver.e_states[int(np.sum(statelis[:i])):int(np.sum(statelis[:i+1]))] += e_corr
                except IndexError:
                    solver.e_states[int(np.sum(statelis[:i])):int(np.sum(statelis))] += e_corr
        print('NEVPT2 e_states', solver.e_states)
        nev_energies = np.sort(solver.e_states - np.min(solver.e_states))
        print('NEVPT2 e_states', nev_energies)
        np.savetxt('NEVPT2_e_states', nev_energies)

    return solver

def sacasscf_dump_chk(solver,sav):
    # saving properties for SISO
    with h5py.File(sav, 'w') as fh5:
        fh5['ncore'] = np.asarray(solver.ncore)
        fh5['ncas'] = np.asarray(solver.ncas)
        fh5['nelecas'] = np.asarray(solver.nelecas)
        fh5['mo_coeff'] = solver.mo_coeff
        fh5['rdm1'] = solver.make_rdm1()

        for i in range(len(solver.ci)):
            fh5['ci'+str(i)] = solver.ci[i]
        fh5['e_states'] = solver.e_states

def sacasscf_load_chk(solver,sav):
    with h5py.File(sav, 'r') as fh5:
        solver.ncore = fh5['ncore'][()]
        solver.ncas = fh5['ncas'][()]
        solver.nelecas = fh5['nelecas'][:]

        solver.mo_coeff = fh5['mo_coeff'][:]
        rdm1 = fh5['rdm1'][:]
        solver.make_rdm1 = lambda *args: rdm1

        solver.e_states = fh5['e_states'][:]
        solver.ci = [fh5['ci'+str(i)][:] for i in range(len(solver.e_states))]
    return solver
