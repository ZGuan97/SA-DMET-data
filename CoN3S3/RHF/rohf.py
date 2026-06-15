import numpy as np
from pyscf import scf, gto
from embed_sim import rdiis
import time

start = time.time()
title = 'Neale2020-Co6'

mol = gto.M(atom='Neale2020-Co6.xyz',
        basis={'default':'ccpvtz'}, symmetry=0 ,spin = 0 ,charge = +3,verbose= 4)

mf = scf.rohf.ROHF(mol).x2c()
# mf.diis = rdiis.RDIIS(rdiis_prop='dS',imp_idx=mol.search_ao_label(['Co.*d']),power=0.2)

chk_fname = title + '_rohf.chk'

mf.chkfile = chk_fname
mf.init_guess = 'atom'
mf.level_shift = .1
mf.max_cycle = 1000
mf.conv_tol = 1e-9
mf.kernel()
mf_end_time = time.time()
print('mf_time', mf_end_time - start)
