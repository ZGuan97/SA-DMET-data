import numpy as np
from pyscf import gto, scf
from embed_sim import rdiis, ssdmet, sacasscf_mixer, siso, myavas, cahf, aodmet
import time

title = 'Vddpd2'

mol = gto.M(atom='Vddpd2.xyz',
        basis={'default':'ccpvdz', 'V':'ccpvtz'}, symmetry=0 ,spin = 0 ,charge = +3,verbose= 4)

mf = cahf.CAHF(mol, ncas=5, nelecas=2, spin=0).x2c()
mf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=mol.search_ao_label(['V.*d']), power=0.2)

cahf_start = time.time()
mf.chkfile = title+'_cahf.chk'
mf.init_guess = 'chk'
mf.max_cycle=1000
mf.level_shift = 1.0
mf.kernel()
cahf_end = time.time()
print('CAHF time', cahf_end - cahf_start)

dmet_start = time.time()
cahf_dmet = aodmet.AODMET(mf, title='CAHF', imp_idx=['V *'])
cahf_dmet.build()
dmet_end = time.time()
print('DMET time', dmet_end - dmet_start)

dmet_cas_start = time.time()
ncas, nelec, mo = cahf_dmet.avas(['V 3p', 'V 3d'],  minao = 'ccpvtz', threshold=0.5, openshell_option = 3)
es_cas = sacasscf_mixer.sacasscf_mixer(cahf_dmet.es_mf, ncas, nelec, statelis=[3, 0, 3])
es_cas.max_cycle = 200
es_cas.kernel(mo)
print('CASSCF excitation_ene')
print((es_cas.e_states - np.min(np.array(es_cas.e_states)))*27.2114)
dmet_cas_end = time.time()
print('DMET-CAS time', dmet_cas_end - dmet_cas_start)

# ae_cas = cahf_dmet.total_cas(es_cas)
# from pyscf.tools import molden
# with open('Vddpd2_cahf_dmet_cas.molden', 'w') as f1:
#     molden.header(mol, f1)
#     molden.orbital_coeff(mol, f1, mo_coeff = ae_cas.mo_coeff, occ = ae_cas.mo_occ)

dmet_nevpt2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(es_cas)
es_cas.fcisolver.e_states = es_cas.fcisolver.e_states + e_corr
print('DMET-NEVPT2 excitation_ene')
print((es_cas.e_states - np.min(np.array(es_cas.e_states)))*27.2114)
dmet_nevpt2_end = time.time()
print('DMET-NEVPT2 time', dmet_nevpt2_end - dmet_nevpt2_start)
