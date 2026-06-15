import numpy as np
from pyscf import gto, scf
from embed_sim import rdiis, ssdmet, sacasscf_mixer, siso, myavas
import time

title = 'Neale2020-Co6'

mol = gto.M(atom='Neale2020-Co6.xyz',
        basis={'default':'ccpvtz'}, symmetry=0 ,spin = 0 ,charge = +3,verbose= 4)

mf = scf.rohf.ROHF(mol).x2c()
# mf.diis = rdiis.RDIIS(rdiis_prop='dS',imp_idx=mol.search_ao_label(['Co.*d']),power=0.2)

rohf_start = time.time()
mf.chkfile = title+'_rohf.chk'
mf.init_guess = 'chk'
mf.max_cycle=1000
mf.level_shift = 1.0
mf.kernel()
rohf_end = time.time()
print('rohf time', rohf_end - rohf_start)

cas_start = time.time()
ncas, nelec, mo = myavas.avas(mf, ['Co 3d'], threshold=0.2)
ae_cas = sacasscf_mixer.sacasscf_mixer(mf, ncas, nelec, statelis = [1, 0, 3])
ae_cas.chkfile = title+'_10e7o.chk'
ae_cas.max_cycle = 200
ae_cas.kernel(mo)
ae_cas.analyze()

excitation_ene = ae_cas.e_states - np.min(ae_cas.e_states)
print('CASSCF excitation_ene')
print(excitation_ene*27.2114)
np.savetxt('CASSCF_ex_ene', excitation_ene * 27.2114)
np.savetxt('CASSCF_total_ene', np.array(ae_cas.e_states))
cas_end = time.time()
print('CASSCF time', cas_end - cas_start)

np.save('Neale2020-Co6_cas_mo.npy', ae_cas.mo_coeff)

nevpt2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(ae_cas)
ae_cas.fcisolver.e_states = ae_cas.fcisolver.e_states + e_corr
excitation_ene = ae_cas.e_states - np.min(ae_cas.e_states)
print('NEVPT2 excitation_ene')
print(excitation_ene*27.2114)

nevpt2_end = time.time()
print('NEVPT2 time', nevpt2_end - nevpt2_start)
