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

from pyscf import lib
CASSCF_start = time.time()
ae_cas = sacasscf_mixer.sacasscf_mixer(mf, ncas=7, nelec=9, statelis=[0, 1, 0, 1, 0, 1])
mo = lib.chkfile.load(title + '_cas.chk', 'mcscf/mo_coeff')
ae_cas.kernel(mo)
print('CASSCF excitation energy')
print((ae_cas.fcisolver.e_states - np.min(ae_cas.fcisolver.e_states)) * 27.2107)
CASSCF_end = time.time()
print('CASSCF time', CASSCF_end - CASSCF_start)

DMET_start = time.time()
mydmet = ssdmet.SSDMET(ae_cas, title=title, imp_idx=['Fe *'])
mydmet.build()
DMET_end = time.time()
print('DMET time ', DMET_end - DMET_start)

dmet_cas_start = time.time()
ncas, nelec, mo = mydmet.avas(['Fe 3d'], threshold = 0.1, openshell_option = 3)
es_cas = sacasscf_mixer.sacasscf_mixer(mydmet.es_mf, ncas, nelec, statelis=[0, 1, 0, 1, 0, 1])
es_cas.kernel(mo)
print('CASSCF excitation_ene')
print((es_cas.e_states - np.min(np.array(es_cas.e_states))) * 27.2107)
dmet_cas_end = time.time()
print('DMET-CAS time', dmet_cas_end - dmet_cas_start)

ae_cas = mydmet.total_cas(es_cas)
ae_cas.analyze()
np.save('LO-CAS_mo_coeff', ae_cas.mo_coeff)

NEVPT2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(es_cas)
es_cas.fcisolver.e_states = es_cas.fcisolver.e_states + e_corr
print('NEVPT2 excitation energy')
print((es_cas.fcisolver.e_states - np.min(es_cas.fcisolver.e_states)) * 27.2107)
NEVPT2_end = time.time()
print('NEVPT2 time', NEVPT2_end - NEVPT2_start)
