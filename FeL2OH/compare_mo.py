import numpy as np
from scipy.linalg import svd

def calculate_orbital_similarity(A, B, S):
    M = A.T @ S @ B
    
    U, sigma, Vh = svd(M, full_matrices=False)
    min_dim = min(A.shape[1], B.shape[1])
    
    results = {}
    
    results['singular_values'] = sigma
    
    results['mean_overlap'] = np.mean(sigma)
    
    results['mean_squared_overlap'] = np.mean(sigma**2)
    
    fro_norm = np.linalg.norm(M, 'fro')
    results['frobenius_norm'] = fro_norm
    results['frobenius_similarity'] = fro_norm / np.sqrt(min_dim)
    
    results['max_singular_value'] = sigma[0] if len(sigma) > 0 else 0
    results['min_singular_value'] = sigma[-1] if len(sigma) > 0 else 0
    
    results['dimensions'] = (A.shape[1], B.shape[1])
    
    return results

def orthogonalize_orbitals(C, S):
    O = C.T @ S @ C
    
    eigvals, eigvecs = np.linalg.eigh(O)
    
    eigvals = np.maximum(eigvals, 1e-12)
    
    O_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    
    C_orth = C @ O_inv_sqrt
    
    return C_orth

from pyscf.lo.orth import lowdin
def lowdin_orth(mol, ovlp=None):
    # lowdin orthonormalize
    if ovlp is None:
        s = mol.intor_symmetric('int1e_ovlp')
    else:
        s = ovlp
    caolo, cloao = lowdin(s), lowdin(s) @ s # caolo=lowdin(s)=s^-1/2, cloao=lowdin(s)@s=s^1/2
    return caolo, cloao

def print_similarity_report(results):
    print(f"dim A: {results['dimensions'][0]}, dim B: {results['dimensions'][1]}")
    print(f"\nsingular values (σ): {np.array2string(results['singular_values'], precision=8)}")
    print(f"\nreports:")
    print(f"  mean overlap: {results['mean_overlap']:.8f}")
    print(f"  mean squared overlap: {results['mean_squared_overlap']:.8f}")
    print(f"  max singular value: {results['max_singular_value']:.8f}")
    print(f"  min singular value: {results['min_singular_value']:.8f}")

if __name__ == "__main__":
    from pyscf import scf, gto
    import os
    mol = gto.M(atom='FeL2OH.xyz',
        basis={'default':'ccpvtz'}, symmetry=0 ,spin = 1 ,charge = 0,verbose= 4)

    overlap_file = "overlap.npy"
    if os.path.exists(overlap_file):
        S = np.load(overlap_file)
        print(f"Loaded overlap matrix from {overlap_file}")
    else:
        S = mol.intor("int1e_ovlp")
        np.save(overlap_file, S)
        print(f"{overlap_file} not found. Computed and saved overlap matrix.")
    
    # all-electron active space
    AE_act = np.load('AE-NEVPT2/AE-CAS_mo_coeff.npy')
    ncore = 50
    nact = 7
    AE_act = AE_act[:, ncore:ncore+nact]

    # LO
    caolo_file = "caolo.npy"
    try:
        LOs = np.load(caolo_file)
        print(f"Loaded LOs from {caolo_file}")
    except FileNotFoundError:
        LOs, cloao = lowdin_orth(np.eye(mol.nao_nr()), S)
        np.save(caolo_file, LOs)
        print(f"{caolo_file} not found. Computed and saved LOs.")
        
    LOs = LOs[:, mol.search_ao_label(['Fe.*'])]

    # LO-DMET
    LO_dmet_subspace = np.load('LO-DMET/DMET@CAHF/LO-CAHF_mo_coeff.npy')
    LO_dmet_subspace = LO_dmet_subspace[:, 0: 125]

    # AO-DMET
    AO_dmet_subspace = np.load('AO-DMET/DMET@CAHF/AO-CAHF_mo_coeff.npy')
    AO_dmet_subspace = AO_dmet_subspace[:, 0: 125]

    # AO
    AOs = np.eye(mol.nao_nr())[:, mol.search_ao_label(['Fe.3d', 'Fe.4d', 'Fe.5d'])]
    orth_AOs = orthogonalize_orbitals(AOs, S)

    # 计算相似性
    print(np.shape(AE_act), np.shape(orth_AOs), np.shape(S))
    results = calculate_orbital_similarity(AE_act, AO_dmet_subspace, S)
    
    # 打印报告
    print_similarity_report(results)