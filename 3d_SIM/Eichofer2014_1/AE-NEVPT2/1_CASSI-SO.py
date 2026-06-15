from liblan.helper import siso_helper_pt2
from pyscf import gto

mol = gto.M(atom='Eichofer2014_1.xyz',
        basis={'default':'def2tzvp','C':'6-31G*','H':'6-31G*'}, symmetry=0 ,spin = 4,charge = -1,verbose= 4)

siso_helper_pt2.cassi_so(mol,[50,0,45,0,5],['Fe 3d'],'Eichofer2014_1',select='avas',nevpt2_ene=True)
