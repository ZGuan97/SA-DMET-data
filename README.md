# State-Averaged Density Matrix Embedding Theory for Local Excitations

Computational data for the manuscript **"State-Averaged Density Matrix Embedding
Theory for Local Excitations"**.

Manuscript tracking number: `ct-2026-01158r`.

## Overview

This repository contains the input files, representative output files, checkpoint
files, and analysis scripts used for the quantum-chemical calculations reported in
the manuscript. The calculations include all-electron reference calculations and
state-averaged density matrix embedding theory (SA-DMET) calculations using
different orbital bases and mean-field references.

The `embed_sim/` directory contains the in-house Python package used to perform
the DMET calculations for single-ion magnets. The package is built on
[PySCF](https://github.com/pyscf/pyscf).

For the `3d_SIM/` benchmark set, the `AE-NEVPT2/` data were taken from our
previous work, DOI:
[10.1063/5.0269968](https://doi.org/10.1063/5.0269968). Those calculations were
performed with the `liblan/` package included in this repository.

## Directory Layout

- `3d_SIM/`: Benchmark calculations for the 13 3d single-ion magnets discussed in
  the main text. The `AE-NEVPT2/` data in these folders are from the previous
  publication with DOI
  [10.1063/5.0269968](https://doi.org/10.1063/5.0269968).
- `DyCpttt/`: Calculations for
  $[\mathrm{(Cp^{iPr5})Dy(Cp^*)}]^+$.
- `CeBpMe/`: Calculations for $\mathrm{Ce\text{-}Bp^{Me}}$.
- `FeL2OH/`: Calculations for $\mathrm{Fe^{III}L_2(OH)}$.
- `Vddpd2/`: Calculations for $\mathrm{[V^{III}(ddpd)_2]^{3+}}$.
- `CoN3S3/`: Calculations for
  $\mathrm{[Co^{III}(N_3S_3)]^{3+}}$.
- `embed_sim/`: In-house Python package for the embedding calculations.
- `liblan/`: Python package used for the all-electron 3d-SIM calculations
  reported in DOI
  [10.1063/5.0269968](https://doi.org/10.1063/5.0269968).
- `plot_svd.py`: Plotting script used to generate Figure 3.

For each molecular system, the calculation folders are organized by method or
embedding setup. Common subdirectories include:

- `AE-NEVPT2/`: All-electron CASSCF/NEVPT2 reference calculations.
  For `3d_SIM/`, these data are from DOI
  [10.1063/5.0269968](https://doi.org/10.1063/5.0269968) and were generated with
  `liblan/`.
- `AO-DMET/`: DMET calculations using atomic-orbital-based embedding spaces.
- `LO-DMET/`: DMET calculations using localized-orbital-based embedding spaces.

Individual calculation directories typically contain the Python input script
(`*.py`), job script (`run.sh`), molecular geometry (`*.xyz`), PySCF checkpoint
files (`*.chk`), NumPy arrays (`*.npy`), and scheduler output files (`*.out`)
needed to inspect or reproduce the reported results.

## Order of Systems in the Manuscript

The systems appear in the manuscript in the following order:

1. `3d_SIM`
2. `DyCpttt`:
   $[\mathrm{(Cp^{iPr5})Dy(Cp^*)}]^+$
3. `CeBpMe`: $\mathrm{Ce\text{-}Bp^{Me}}$
4. `FeL2OH`: $\mathrm{Fe^{III}L_2(OH)}$
5. `Vddpd2`: $\mathrm{[V^{III}(ddpd)_2]^{3+}}$
6. `CoN3S3`: $\mathrm{[Co^{III}(N_3S_3)]^{3+}}$

The `3d_SIM/` benchmark set contains the following complexes, indexed as in the
main text:

| Index | Directory |
| ---: | --- |
| 1 | `Chen2014_1` |
| 2 | `Darmanovic2019_1` |
| 3 | `Rigamonti2018_1` |
| 4 | `Novikov2015_2` |
| 5 | `Fataftah2014_1` |
| 6 | `Jurca2011_3` |
| 7 | `Rechkemmer2016_1` |
| 8 | `Gupta2023_3` |
| 9 | `Eichofer2014_1` |
| 10 | `Ruamps2013_1` |
| 11 | `Duboc2010_1` |
| 12 | `Ye2010_4` |
| 13 | `Zein2008_3` |

## Figure 3

`plot_svd.py` generates the singular-value plot shown in Figure 3. Running

```bash
python plot_svd.py
```

writes `svd_singular_values.png` to the repository root and prints the RMS
singular values used in the plot.

## Software Notes

The calculation scripts were written for Python workflows based on PySCF and the
in-house `embed_sim` package. To rerun a calculation, install the dependencies
required by the corresponding script, make `embed_sim` importable, and execute the
local `run.sh` or Python input file from the relevant calculation directory.
