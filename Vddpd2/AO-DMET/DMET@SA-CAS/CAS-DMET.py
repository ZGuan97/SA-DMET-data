import numpy as np
from pyscf import gto, scf
from embed_sim import rdiis, ssdmet, sacasscf_mixer, siso, myavas, aodmet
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

from pyscf import lib
CASSCF_start = time.time()
ae_cas = sacasscf_mixer.sacasscf_mixer(mf, ncas=8, nelec=8, statelis=[3, 0, 3])
mo = lib.chkfile.load(title + '_cas.chk', 'mcscf/mo_coeff')
ae_cas.kernel(mo)
print('CASSCF excitation energy')
print((ae_cas.fcisolver.e_states - np.min(ae_cas.fcisolver.e_states)))
CASSCF_end = time.time()
print('CASSCF time', CASSCF_end - CASSCF_start)

DMET_start = time.time()
mydmet = aodmet.AODMET(ae_cas, title=title, imp_idx=['V *'])
mydmet.build()
DMET_end = time.time()
print('DMET time ', DMET_end - DMET_start)

dmet_cas_start = time.time()
ncas, nelec, mo = mydmet.avas(['V 3d', 'V 4d'], threshold = 0.5, openshell_option = 3)
es_cas = sacasscf_mixer.sacasscf_mixer(mydmet.es_mf, ncas, nelec, statelis=[3, 0, 3])
es_cas.kernel(mo)
print('CASSCF excitation_ene')
print((es_cas.e_states - np.min(np.array(es_cas.e_states)))*27.2114)
dmet_cas_end = time.time()
print('DMET-CAS time', dmet_cas_end - dmet_cas_start)

ae_cas = mydmet.total_cas(es_cas)
from pyscf.tools import molden
with open('Vddpd2_cahf_dmet_cas.molden', 'w') as f1:
    molden.header(mol, f1)
    molden.orbital_coeff(mol, f1, mo_coeff = ae_cas.mo_coeff, occ = ae_cas.mo_occ)

NEVPT2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(es_cas)
es_cas.fcisolver.e_states = es_cas.fcisolver.e_states + e_corr
print('NEVPT2 excitation energy')
print((es_cas.fcisolver.e_states - np.min(es_cas.fcisolver.e_states))*27.2114)
NEVPT2_end = time.time()
print('NEVPT2 time', NEVPT2_end - NEVPT2_start)
