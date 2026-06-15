# from liblan.utils import rdiis_old as rdiis
from embed_sim import cahf, rdiis, ssdmet, sacasscf_mixer, siso, myavas
from pyscf import gto, scf
import numpy as np
import time

basis_dir = '/lustre/home/1500017803/dmet/4f_SIM/basis/'
mol = gto.M(atom='3Dy.xyz',
        basis={ 'Dy' : gto.load(basis_dir+'ano-rcc-vtzp.nw','Dy'),
                'C'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'C'),
                'C1'  : gto.load(basis_dir+'ano-rcc-vtzp.nw' ,'C'),
                'H'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'H'),}, symmetry=0 ,spin = 5,charge = 1,verbose= 4)

title = '3Dy'

mf1 = scf.rohf.ROHF(mol).x2c()

cahf_start = time.time()
mf1.chkfile = title+'_cahf_loose.chk'
mf1.init_guess = 'atom'
mf1.max_cycle=0
mf1.kernel()

ncas, nelec, mo = myavas.avas(mf1, 'Dy 4f', minao=gto.load(basis_dir+'ano-rcc-vtzp.nw','Dy'), threshold=0.5)
ncas, nelec = 7, 9
occ = cahf.CAHF_get_occ(ncas, nelec)(mf1)

mf2 = cahf.CAHF(mol, ncas=7, nelecas=9, spin=5).x2c().density_fit().newton()
mf2.chkfile = title+'_cahf.chk'
mf2.max_cycle=1000
mf2.level_shift = 0.5
mf2.conv_tol = 1e-9
mf2.kernel(mo, occ)

cahf_end = time.time()
print('CAHF time', cahf_end - cahf_start)