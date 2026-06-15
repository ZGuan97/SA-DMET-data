import numpy as np
from pyscf import gto, scf
from embed_sim import rdiis, ssdmet, sacasscf_mixer, siso, myavas
import time

title = 'FeL2OH'

mol = gto.M(atom='FeL2OH.xyz',
        basis={'default':'ccpvtz'}, symmetry=0 ,spin = 1 ,charge = 0,verbose= 4)

mf = scf.rohf.ROHF(mol).x2c()
mf.diis = rdiis.RDIIS(rdiis_prop='dS',imp_idx=mol.search_ao_label(['Fe.*d']),power=0.2)

rohf_start = time.time()
mf.chkfile = title+'_rohf.chk'
mf.init_guess = 'chk'
mf.max_cycle=1000
mf.level_shift = 1.0
mf.kernel()
rohf_end = time.time()
print('rohf time', rohf_end - rohf_start)

cas_start = time.time()
ncas, nelec, mo = myavas.avas(mf, ['Fe 3d'], threshold=0.2, openshell_option = 3)
ae_cas = sacasscf_mixer.sacasscf_mixer(mf, ncas, nelec, statelis=[0, 1, 0, 1, 0, 1])

from pyscf import lib
mo = lib.chkfile.load('FeL2OH_cas.chk', 'mcscf/mo_coeff')
ae_cas.chkfile = title + '_cas.chk'
ae_cas.kernel(mo)
ae_cas.analyze()
print('CASSCF excitation_ene')
print((ae_cas.e_states - np.min(np.array(ae_cas.e_states)))*27.2114)
cas_end = time.time()
print('CASSCF time', cas_end - cas_start)

np.save('AE-CAS_mo_coeff', ae_cas.mo_coeff)

nevpt2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(ae_cas)
ae_cas.fcisolver.e_states = ae_cas.fcisolver.e_states + e_corr
print('NEVPT2 excitation_ene')
print((ae_cas.e_states - np.min(np.array(ae_cas.e_states)))*27.2114)
dmet_nevpt2_end = time.time()
print('NEVPT2 time', dmet_nevpt2_end - nevpt2_start)