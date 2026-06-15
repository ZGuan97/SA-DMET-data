import numpy as np
from pyscf import gto, scf
from embed_sim import rdiis, ssdmet, sacasscf_mixer, siso, myavas
import time

title = 'Vddpd2'

mol = gto.M(atom='Vddpd2.xyz',
        basis={'default':'ccpvdz', 'V':'ccpvtz'}, symmetry=0 ,spin = 2 ,charge = +3,verbose= 4)

mf = scf.rohf.ROHF(mol).x2c()
mf.diis = rdiis.RDIIS(rdiis_prop='dS',imp_idx=mol.search_ao_label(['V.*d']),power=0.2)

rohf_start = time.time()
mf.chkfile = title+'_rohf.chk'
mf.init_guess = 'chk'
mf.max_cycle=1000
mf.level_shift = 1.0
mf.kernel()
rohf_end = time.time()
print('rohf time', rohf_end - rohf_start)

cas_start = time.time()
ncas, nelec, mo = myavas.avas(mf, ['V 3p', 'V 3d'], threshold=0.5, openshell_option = 3)
ae_cas = sacasscf_mixer.sacasscf_mixer(mf, ncas, nelec, statelis=[3, 0, 3])

from pyscf import lib
# mo = lib.chkfile.load('Vddpd2.chk', 'mcscf/mo_coeff')
ae_cas.chkfile = title + '_cas.chk'
ae_cas.kernel(mo)
ae_cas.analyze()
excitation_ene = ae_cas.e_states - np.min(ae_cas.e_states)
np.savetxt('CASSCF_ex_ene', excitation_ene)
np.savetxt('CASSCF_total_ene', np.array(ae_cas.e_states))
print('CASSCF excitation_ene')
print('in Ha', (ae_cas.e_states - np.min(np.array(ae_cas.e_states))))
print('in eV', (ae_cas.e_states - np.min(np.array(ae_cas.e_states)))*27.2114)
cas_end = time.time()
print('CASSCF time', cas_end - cas_start)

nevpt2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(ae_cas)
ae_cas.fcisolver.e_states = ae_cas.fcisolver.e_states + e_corr
print('NEVPT2 excitation_ene')
print('in Ha', (ae_cas.e_states - np.min(np.array(ae_cas.e_states))))
print('in eV', (ae_cas.e_states - np.min(np.array(ae_cas.e_states)))*27.2114)
dmet_nevpt2_end = time.time()
print('NEVPT2 time', dmet_nevpt2_end - nevpt2_start)
