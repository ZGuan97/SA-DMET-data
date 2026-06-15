from liblan.helper import siso_helper_pt2
from pyscf import gto

mol = gto.M(atom='Rechkemmer2016_1.xyz',
        basis={'default':'def2tzvp','C':'6-31G*','H':'6-31G*'}, symmetry=0 ,spin = 3,charge = -2,verbose= 4)

siso_helper_pt2.cassi_so(mol,[0,40,0,10],['Co 3d'],'Rechkemmer2016_1',select='avas',nevpt2_ene=True)
