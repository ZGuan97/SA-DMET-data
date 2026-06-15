from liblan.helper import siso_helper_pt2
from pyscf import gto

mol = gto.M(atom='Zein2008_3.xyz',
        basis={'default':'def2tzvp','C':'6-31G*','H':'6-31G*'}, symmetry=0 ,spin = 5,charge = 0,verbose= 4)

siso_helper_pt2.cassi_so(mol,[0,75,0,24,0,1],['Mn 3d'],'Zein2008_3',select='avas',nevpt2_ene=True)
