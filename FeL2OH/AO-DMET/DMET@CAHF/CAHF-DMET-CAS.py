import numpy as np
from pyscf import gto, scf
from embed_sim import rdiis, ssdmet, sacasscf_mixer, siso, myavas, cahf, aodmet
import time

title = 'FeL2OH'

mol = gto.M(atom='FeL2OH.xyz',
        basis={'default':'ccpvtz'}, symmetry=0 ,spin = 1 ,charge = 0,verbose= 4)

mf = cahf.CAHF(mol, ncas=5, nelecas=5, spin=1).x2c()
mf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=mol.search_ao_label(['Fe.*d']), power=0.2)
mf.diis.ent_conv_tol = 0.2

cahf_start = time.time()
mf.chkfile = title+'_cahf.chk'
mf.init_guess = 'chk'
mf.max_cycle=1000
mf.level_shift = 1.0
mf.kernel()
cahf_end = time.time()
print('cahf time', cahf_end - cahf_start)

DMET_start = time.time()
mydmet = aodmet.AODMET(mf, title=title, imp_idx=['Fe *'])
mydmet.build()
DMET_end = time.time()
print('DMET time ', DMET_end - DMET_start)

ao_labels = ['Fe 3d']
norb, ne_act, orbs = mydmet.avas(ao_labels, openshell_option=3, threshold = 0.2)
CASSCF_start = time.time()
es_cas = sacasscf_mixer.sacasscf_mixer(mydmet.es_mf, norb, ne_act, statelis=[0, 1, 0, 1, 0, 1])
es_cas.max_cycle = 200
es_cas.kernel(orbs)
print('CASSCF excitation energy')
print((es_cas.fcisolver.e_states - np.min(es_cas.fcisolver.e_states)) * 27.2114)
CASSCF_end = time.time()
print('CASSCF time', CASSCF_end - CASSCF_start)

ae_cas = mydmet.total_cas(es_cas)
ae_cas.analyze()
np.save('AO-CAHF_mo_coeff', ae_cas.mo_coeff)

NEVPT2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(es_cas)
es_cas.fcisolver.e_states = es_cas.fcisolver.e_states + e_corr
print('NEVPT2 excitation energy')
print((es_cas.fcisolver.e_states - np.min(es_cas.fcisolver.e_states)) * 27.2114)
NEVPT2_end = time.time()
print('NEVPT2 time', NEVPT2_end - NEVPT2_start)
