from liblan.helper import siso_helper_pt2
from pyscf import gto


mol = gto.M(atom='Duboc2010_1.xyz',
        basis={'default':'def2tzvp','C':'6-31G*','H':'6-31G*'}, symmetry=0 ,spin = 4,charge = 0,verbose= 4)

siso_helper_pt2.cassi_so(mol,[50,0,45,0,5],['Mn 3d'],'Duboc2010_1',select='manual',nevpt2_ene=True)
