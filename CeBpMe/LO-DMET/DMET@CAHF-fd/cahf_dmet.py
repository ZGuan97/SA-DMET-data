import numpy as np
from pyscf import gto, scf
from embed_sim import cahf, rdiis, ssdmet, sacasscf_mixer, siso, myavas
import time

basis_dir = '/lustre/home/1500017803/dmet/4f_SIM/basis/'
mol = gto.M(atom='CeBpMe.xyz',
        basis={ 'Ce' : gto.load(basis_dir+'ano-rcc-vtzp.nw','Ce'),
                'B'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'B'),
                'C'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'C'),
                'N'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'N'),
                'N1'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'N'),
                'H'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'H'),}, symmetry=0 ,spin = 1,charge = 0,verbose= 4)

title = 'CeBpMe'

mf = cahf.CAHF(mol, ncas=12, nelecas=1, spin=1).density_fit().x2c()
# mf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=mol.search_ao_label(['Ce.*f', 'Ce.*d']), power=0.2)

cahf_start = time.time()
mf.chkfile = title+'_cahf.chk'
mf.init_guess = 'chk'
mf.max_cycle=1000
mf.level_shift = 5.0
mf.kernel()
cahf_end = time.time()
print('CAHF time', cahf_end - cahf_start)

dmet_start = time.time()
cahf_dmet = ssdmet.SSDMET(mf, title='CAHF', imp_idx=['Ce *', 'N1 *'])
cahf_dmet.build()
dmet_end = time.time()
print('DMET time', dmet_end - dmet_start)

dmet_cas_start = time.time()
ncas, nelec, mo = cahf_dmet.avas(['Ce 4f', 'Ce 5d'], minao=gto.load(basis_dir+'ano-rcc-vtzp.nw','Ce'), threshold=0.5, openshell_option = 3)
es_cas = sacasscf_mixer.sacasscf_mixer(cahf_dmet.es_mf, ncas, nelec)
es_cas.kernel(mo)
print('CASSCF excitation_ene')
print(np.sort(es_cas.e_states) - np.min(np.array(es_cas.e_states)))
dmet_cas_end = time.time()
print('DMET-CAS time', dmet_cas_end - dmet_cas_start)

dmet_nevpt2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(es_cas)
es_cas.fcisolver.e_states = es_cas.fcisolver.e_states + e_corr
print('DMET-NEVPT2 excitation_ene')
print(np.sort(es_cas.e_states) - np.min(np.array(es_cas.e_states)))
dmet_nevpt2_end = time.time()
print('DMET-NEVPT2 time', dmet_nevpt2_end - dmet_nevpt2_start)

siso_start = time.time()
total_cas = cahf_dmet.total_cas(es_cas)
mysiso = siso.SISO(title, total_cas, verbose=4).density_fit()
mysiso.kernel()
siso_end = time.time()
print('SISO time', siso_end - siso_start)