import numpy as np
from pyscf import gto, scf
from embed_sim import rdiis, ssdmet, sacasscf_mixer, siso, myavas, aodmet
import time

title = 'Neale2020-Co6'

mol = gto.M(atom='Neale2020-Co6.xyz',
        basis={'default':'ccpvtz'}, symmetry=0 ,spin = 0 ,charge = +3,verbose= 4)

mf = scf.rohf.ROHF(mol).x2c()
mf.diis = rdiis.RDIIS(rdiis_prop='dS',imp_idx=mol.search_ao_label(['Co.*d']),power=0.2)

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
ae_cas = sacasscf_mixer.sacasscf_mixer(mf, ncas=7, nelec=10, statelis=[1, 0, 3])
mo = lib.chkfile.load(title + '_10e7o.chk', 'mcscf/mo_coeff')
ae_cas.kernel(mo)
print('CASSCF excitation energy')
print((ae_cas.fcisolver.e_states - np.min(ae_cas.fcisolver.e_states)) * 27.2114)
CASSCF_end = time.time()
print('CASSCF time', CASSCF_end - CASSCF_start)

DMET_start = time.time()
mydmet = aodmet.AODMET(ae_cas, title=title, imp_idx=['Co *'])
mydmet.build()
DMET_end = time.time()
print('DMET time ', DMET_end - DMET_start)

dmet_cas_start = time.time()
ncas, nelec, mo = mydmet.avas(['Co 3d'], threshold = 0.5, openshell_option = 3)
es_cas = sacasscf_mixer.sacasscf_mixer(mydmet.es_mf, ncas, nelec, statelis=[1, 0, 3])
es_cas.kernel(mo)
print('CASSCF excitation_ene')
print((es_cas.e_states - np.min(np.array(es_cas.e_states)))*27.2114)
dmet_cas_end = time.time()
print('DMET-CAS time', dmet_cas_end - dmet_cas_start)

NEVPT2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(es_cas)
es_cas.fcisolver.e_states = es_cas.fcisolver.e_states + e_corr
print('NEVPT2 excitation energy')
print((es_cas.fcisolver.e_states - np.min(es_cas.fcisolver.e_states))*27.2114)
NEVPT2_end = time.time()
print('NEVPT2 time', NEVPT2_end - NEVPT2_start)
