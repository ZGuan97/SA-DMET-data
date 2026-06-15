import numpy as np
import sys
import subprocess
from pathlib import Path

S = 5

jobid = sys.argv[1]

h_file_dir = Path(subprocess.check_output(['find', '-name', '*'+jobid+'*']).decode())
h_file = h_file_dir.parent/'myHmat'

print(h_file)

h = np.loadtxt(h_file, dtype=complex)

mag_energy, mag_coeffs = np.linalg.eigh(h)

if S == 2:
    statelis = np.array([15, 0, 10])
elif S == 3:
    statelis = np.array([0, 40, 0, 10])
elif S == 4:
    statelis = np.array([50, 0, 45, 0, 5])
elif S == 5:
    statelis = np.array([0, 75, 0, 24, 0, 1])

Slis = np.nonzero(statelis)[0]

if S == 2:
    gs_manifold = np.array([15, 25, 35], dtype=int) 
elif S == 3:
    # gs_manifold = np.array([80, 81, 82, 83], dtype=int) 
    gs_manifold = np.array([80, 90, 100, 110], dtype=int) 
elif S == 4:
    gs_manifold = np.array([185, 190, 195, 200, 205], dtype=int)
elif S == 5:
    gs_manifold = np.array([246, 247, 248, 249, 150, 251], dtype=int) 

# energy = np.diag(h)
# arg = np.argsort(energy)
# print(arg[:8])
# print(energy[:8])
# print('gs', arg[0], energy[arg[0]], energy[arg[1]], energy[arg[2]], energy[arg[3]])
# print('ex1', arg[4], energy[arg[4]], energy[arg[5]], energy[arg[6]], energy[arg[7]])
# print('ex2', arg[8], energy[arg[8]], energy[arg[9]], energy[arg[10]], energy[arg[11]])
# print(h[np.ix_(gs_manifold, gs_manifold)])

# ex1_manifold = np.array([84, 85, 86, 87], dtype=int) 
# ex2_manifold = np.array([88, 89, 90, 91], dtype=int) 
# print(h[np.ix_(gs_manifold, ex1_manifold)] * 10 ** 5)
# print(h[np.ix_(gs_manifold, ex2_manifold)] * 10 ** 5)

# sum_contribution = 0
# for S in Slis:
#     for idx in range(0, statelis[S]):
#     # for idx in range(statelis[S]-1, -1, -1):
#         ex_manifold = np.arange((S+1)*idx, (S+1)*(idx+1), dtype=int) + np.sum((np.arange(0, S)+1)*statelis[0: S])

#         trucated_h = np.diag(np.diag(h))
#         trucated_h[np.ix_(ex_manifold, gs_manifold)] = h[np.ix_(ex_manifold, gs_manifold)]
#         trucated_h[np.ix_(gs_manifold, ex_manifold)] = h[np.ix_(gs_manifold, ex_manifold)]
#         mag_energy, mag_coeffs = np.linalg.eigh(trucated_h)
#         print('mag_energy trunc_h')
#         print((mag_energy[:4]-min(mag_energy))*219474.63)
#         sum_contribution += (mag_energy[2]-min(mag_energy))*219474.63
# print(sum_contribution)
# raise


N_spin_state = np.sum([(i+1)*(x) for i,x in enumerate(statelis)])
spin_state = np.zeros((N_spin_state, 2)) #index 0 for S, index 1 for S_z
spin_state_counter=0
for iS in range(0, len(Slis)):
    spin_2 = Slis[iS] # 2S
    spin = Slis[iS] / 2
    for istate in range(0, statelis[spin_2]):
        for Sz in np.arange(-spin, spin+0.1):
            spin_state[spin_state_counter]=[spin, Sz]
            spin_state_counter +=1
# print('number of spin states correct', spin_state_counter==N_spin_state)
# print(spin_state)

energy_zero = min(mag_energy)
for i in range(0, S+1):
    coeff = mag_coeffs[:, i]
    # print('state', i, 'energy', (mag_energy[i]-energy_zero)*219474.63)
    arg_sort_coeff = np.argsort(-np.abs(coeff)) #sort in descending order
    # for i in range(0, np.min((10, N_spin_state))): # print 10 biggest coefficients and corresponding spin states
    #     print('arg', arg_sort_coeff[i], 'spin state (S, Sz)', spin_state[arg_sort_coeff[i]], 'coeff_norm**2', np.linalg.norm(coeff[arg_sort_coeff[i]])**2)
    #     print('coeff', coeff[arg_sort_coeff[i]])
    # print(' ')

# print('Selected mag energies (cm^-1):')
# print((mag_energy[:10]-min(mag_energy))*219474.63)


wf = mag_coeffs[np.ix_(gs_manifold, np.arange(0, S+1, dtype=int))]
# assert np.allclose(abs(wf[:, 0]), np.flip(abs(wf[:, 1])))
# assert np.allclose(abs(wf[:, 2]), np.flip(abs(wf[:, 3])))

# print(wf)

ovlp_mat = wf.T.conj() @ wf
energy, eig_vec = np.linalg.eigh(ovlp_mat)
# print(ovlp_mat)
# print(eig_vec)

# print('wf')
# print(wf)
X = eig_vec @ np.diag(1 / np.sqrt(energy)) @ eig_vec.T.conj()
# print('S_inv_sqrt')
# print(X)

orth_norm_wf = wf @ X
# print('orth_norm_wf')
# print(orth_norm_wf)

# print('mag energy', (mag_energy[:4]-min(mag_energy))*219474.63)
energy = np.diag((mag_energy[:S+1]-min(mag_energy))*219474.63)

print('energy', energy)

Heff = orth_norm_wf @ energy @ orth_norm_wf.T.conj()
print('Heff')
print(Heff)

if S == 3:
    mat = np.array([[3/4, 3/4, 9/4],
                    [7/4, 7/4, 1/4],
                    [np.sqrt(3)/2, -np.sqrt(3)/2, 0]])
    D_mat = np.diag(np.linalg.solve(mat, np.array([Heff[0, 0].real, Heff[1, 1].real, Heff[0, 2].real])))
    D_mat[0, 1] = D_mat[1, 0] = Heff[0, 2].imag / np.sqrt(3)
    D_mat[0, 2] = D_mat[2, 0] = -Heff[0, 1].real  / np.sqrt(3)
    D_mat[1, 2] = D_mat[2, 1] = -Heff[0, 1].imag  / np.sqrt(3)
elif S == 2:
    mat = np.array([[1/2, 1/2, 1],
                    [1, 1, 0],
                    [1/2, -1/2, 0]])
    D_mat = np.diag(np.linalg.solve(mat, np.array([Heff[0, 0].real, Heff[1, 1].real, Heff[0, 2].real])))
    D_mat[0, 1] = D_mat[1, 0] = Heff[0, 2].imag
    D_mat[0, 2] = D_mat[2, 0] = -Heff[0, 1].real * np.sqrt(2)
    D_mat[1, 2] = D_mat[2, 1] = -Heff[0, 1].imag * np.sqrt(2)
elif S == 4:
    mat = np.array([[1, 1, 4],
                    [5/2, 5/2, 1],
                    [np.sqrt(6)/2, -np.sqrt(6)/2, 0]])
    D_mat = np.diag(np.linalg.solve(mat, np.array([Heff[0, 0].real, Heff[1, 1].real, Heff[0, 2].real])))
    D_mat[0, 1] = D_mat[1, 0] = Heff[0, 2].imag / np.sqrt(6)
    D_mat[0, 2] = D_mat[2, 0] = Heff[0, 1].real / 3
    D_mat[1, 2] = D_mat[2, 1] = Heff[0, 1].imag / 3
    # D_mat[0, 2] = D_mat[2, 0] = - Heff[1, 2].real / np.sqrt(6) * 2
    # D_mat[1, 2] = D_mat[2, 1] = Heff[1, 2].imag / np.sqrt(6) * 2
elif S == 5:
    mat = np.array([[5/4, 5/4, 25/4],
                    [13/2, 13/2, 9/4],
                    [np.sqrt(10)/2, -np.sqrt(10)/2, 0]])
    D_mat = np.diag(np.linalg.solve(mat, np.array([Heff[0, 0].real, Heff[1, 1].real, Heff[0, 2].real])))
    D_mat[0, 1] = D_mat[1, 0] = - Heff[0, 2].imag / np.sqrt(10)
    D_mat[0, 2] = D_mat[2, 0] = Heff[0, 1].real / (np.sqrt(5) * 2)
    D_mat[1, 2] = D_mat[2, 1] = - Heff[0, 1].imag / (np.sqrt(5) * 2)
    # D_mat[0, 2] = D_mat[2, 0] = - Heff[1, 2].real / np.sqrt(6) * 2
    # D_mat[1, 2] = D_mat[2, 1] = Heff[1, 2].imag / np.sqrt(6) * 2

print('D_mat')
print(D_mat)
Dvec, eig_vec = np.linalg.eigh(D_mat)
Dvec = -np.sort(-Dvec)
print(Dvec)

if 2*Dvec[1] > Dvec[0] + Dvec[2]:
    Dx, Dy, Dz = Dvec[0], Dvec[1], Dvec[2]
else:
    Dx, Dy, Dz = Dvec[1], Dvec[2], Dvec[0]

np.set_printoptions(suppress = True)
D = Dz - 1/2*(Dx+Dy)
print('D', D)
E = 1/2*(Dx-Dy)
print('E/D', E/D)
print('mag_energy', (mag_energy[0:S+1] - mag_energy[0])*219474.63)
