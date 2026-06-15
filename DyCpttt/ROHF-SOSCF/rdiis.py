# from liblan.utils import rdiis_old as rdiis
from embed_sim import rdiis
from pyscf import gto, scf
import numpy as np

basis_dir = '/lustre/home/1500017803/dmet/4f_SIM/basis/'
mol = gto.M(atom='3Dy.xyz',
        basis={ 'Dy' : gto.load(basis_dir+'ano-rcc-vtzp.nw','Dy'),
                'C'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'C'),
                'C1'  : gto.load(basis_dir+'ano-rcc-vtzp.nw' ,'C'),
                'H'  : gto.load(basis_dir+'ano-rcc-vdzp.nw' ,'H'),}, symmetry=0 ,spin = 5,charge = 1,verbose= 4)

title = '3Dy'

mf = scf.rohf.ROHF(mol).x2c().density_fit().newton()
# mf.diis = rdiis.RDIIS(rdiis_prop='dS',imp_idx=mol.search_ao_label(['Dy.*f']),power=0.2)

mf.chkfile = title+'_rohf.chk'
mf.init_guess = 'chk'
mf.level_shift = 5.0
mf.diis_space = 12
mf.max_cycle = 2000

# mf.conv_tol=1e-11

mf.kernel()