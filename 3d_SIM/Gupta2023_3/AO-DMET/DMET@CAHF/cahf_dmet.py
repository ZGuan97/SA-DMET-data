import numpy as np
from pyscf import gto, scf
from embed_sim import cahf, rdiis, ssdmet, sacasscf_mixer, siso, myavas, aodmet
import time

title = 'Gupta2023_3'
mol = gto.M(atom='Gupta2023_3.xyz',
        basis={'default':'def2tzvp','C':'6-31G*','H':'6-31G*','F':'6-31G*'}, symmetry=0 ,spin = 3,charge = -2,verbose= 4)

mf = cahf.CAHF(mol, ncas=5, nelecas=7, spin=1).x2c()
mf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=mol.search_ao_label(['Co.*d']), power=0.2)

cahf_start = time.time()
mf.chkfile = title+'_cahf.chk'
mf.init_guess = 'chk'
mf.max_cycle=1000
mf.level_shift = 5.0
mf.kernel()
cahf_end = time.time()
print('CAHF time', cahf_end - cahf_start)

dmet_start = time.time()
cahf_dmet = aodmet.AODMET(mf, title='CAHF', imp_idx=['Co *'])
cahf_dmet.build()
dmet_end = time.time()
print('DMET time', dmet_end - dmet_start)

dmet_cas_start = time.time()
ncas, nelec, mo = cahf_dmet.avas(['Co 3d'], minao='def2tzvp', threshold=0.5, openshell_option = 3)
es_cas = sacasscf_mixer.sacasscf_mixer(cahf_dmet.es_mf, ncas, nelec)
es_cas.kernel(mo)
excitation_ene = es_cas.e_states - np.min(es_cas.e_states)
np.savetxt('DMET_CASSCF_total_ene', np.array(es_cas.e_states))
print('DMET-CASSCF excitation energy', excitation_ene)
dmet_cas_end = time.time()
print('DMET-CAS time', dmet_cas_end - dmet_cas_start)

dmet_nevpt2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(es_cas)
es_cas.fcisolver.e_states = es_cas.fcisolver.e_states + e_corr
excitation_ene = es_cas.e_states - np.min(es_cas.e_states)
np.savetxt('DMET_NEVPT2_total_ene', np.array(es_cas.e_states))
print('DMET-NEVPT2 excitation energy', excitation_ene)
dmet_nevpt2_end = time.time()
print('DMET-NEVPT2 time', dmet_nevpt2_end - dmet_nevpt2_start)

siso_start = time.time()
total_cas = cahf_dmet.total_cas(es_cas)
mysiso = siso.SISO(title, total_cas)
mysiso.kernel()
siso_end = time.time()
print('SISO time', siso_end - siso_start)