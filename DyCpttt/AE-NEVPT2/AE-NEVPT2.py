import numpy as np
from pyscf import gto, scf
from embed_sim import cahf, rdiis, ssdmet, sacasscf_mixer, siso, myavas
import time

basis_dir = '/lustre/home/1500017803/dmet/4f_SIM/basis/'
mol = gto.M(atom='3Dy.xyz',
        basis={ 'Dy' : gto.load(basis_dir+'ano-rcc-vtzp.nw','Dy'),
                'C'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'C'),
                'C1'  : gto.load(basis_dir+'ano-rcc-vtzp.nw' ,'C'),
                'H'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'H'),}, symmetry=0 ,spin = 5,charge = 1,verbose= 4)

title = '3Dy'

mf = scf.rohf.ROHF(mol).x2c().density_fit()
mf.diis = rdiis.RDIIS(rdiis_prop='dS', imp_idx=mol.search_ao_label(['Dy.*f']), power=0.2)

mf.chkfile = title+'_rohf.chk'
mf.init_guess = 'chk'
mf.max_cycle=1000
mf.level_shift = 5.0
mf.kernel()

cas_start = time.time()
ncas, nelec, mo = myavas.avas(mf, ['Dy 4f'], minao=gto.load(basis_dir+'ano-rcc-vtzp.nw','Dy'), threshold=0.5, openshell_option = 3)
mycas = sacasscf_mixer.sacasscf_mixer(mf, ncas, nelec,statelis=[0,0,0,0,0,21])
mycas.kernel(mo)

excitation_ene = np.sort(mycas.e_states) - np.min(mycas.e_states)
np.set_printoptions(suppress=True)
print('CASSCF excitation_ene')
print(excitation_ene)
cas_end = time.time()
print('CASSCF time', cas_end - cas_start)

nev_start = time.time()
e_corr = sacasscf_mixer.sacasscf_nevpt2(mycas)
mycas.fcisolver.e_states = mycas.fcisolver.e_states + e_corr
dmet_nevpt2_end = time.time()
nev_end = time.time()
print('NEVPT2 time', nev_end - nev_start)

siso_start = time.time()
mysiso = siso.SISO(title, mycas)
mysiso.kernel()
siso_end = time.time()
print('SISO time', siso_end - siso_start)
