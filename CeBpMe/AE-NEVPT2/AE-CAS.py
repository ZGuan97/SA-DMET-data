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
                'H'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'H'),}, symmetry=0 ,spin = 1,charge = 0,verbose= 4)
title = 'CeBpMe'

mf = scf.rohf.ROHF(mol).density_fit().x2c()
mf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=mol.search_ao_label(['Ce.*f']), power=0.2)

rohf_start = time.time()
mf.chkfile = title+'_rohf.chk'
mf.init_guess = 'chk'
mf.max_cycle=1000
mf.level_shift = 5.0
mf.kernel()
rohf_end = time.time()
print('ROHF time', rohf_end - rohf_start)

cas_start = time.time()
ncas, nelec, mo = myavas.avas(mf, ['Ce 4f', 'Ce 5d'], minao=gto.load(basis_dir+'ano-rcc-vtzp.nw','Ce'), threshold=0.5)
ae_cas = sacasscf_mixer.sacasscf_mixer(mf, ncas, nelec)
ae_cas.kernel(mo)
ae_cas.analyze()
excitation_ene = np.sort(ae_cas.e_states) - np.min(ae_cas.e_states)
np.savetxt('CASSCF_ex_ene', excitation_ene)
np.savetxt('CASSCF_total_ene', np.array(ae_cas.e_states))
cas_end = time.time()
print('CASSCF time', cas_end - cas_start)

nevpt2_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(ae_cas)
ae_cas.fcisolver.e_states = ae_cas.fcisolver.e_states + e_corr
print('NEVPT2 excitation_ene')
print(ae_cas.e_states - np.min(np.array(ae_cas.e_states)))
nevpt2_end = time.time()
print('DMET-NEVPT2 time', nevpt2_end - nevpt2_start)

siso_start = time.time()
mysiso = siso.SISO(title, ae_cas, verbose=4).density_fit()
mysiso.kernel()
siso_end = time.time()
print('SISO time', siso_end - siso_start)