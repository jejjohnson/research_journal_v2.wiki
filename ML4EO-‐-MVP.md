

## Interpolation

**Ideas**
* Patch-Based GPR
* EOF Priors with Probabilistic PCA
* GP Priors with Conditional Flows
* L2 Data Priors with Conditional Flows
* L3 Data Priors with Conditional Flows
* Deep Equilibrium Models
* Dynamical Emulators

***
### Gaussian Process


***
### EOF

> We use a the classic DINEOF algorithm to perform gap-filling on missing data.

***
**Missing Data Challenges**
* Losses with masks
* Initialization with missing data
* Land-Ocean Masks - [ xeofs - nan types](https://xeofs.readthedocs.io/en/latest/overview_2_features.html#handling-missing-values) | [xeofs - Sanitizer](https://github.com/xarray-contrib/xeofs/blob/main/xeofs/preprocessing/sanitizer.py)

***
**Baseline**
* Classic DINEOF algorithm 
* Iterative Updates
* Scalable Iterative Eigenvalue Decomposition
* Covariance Matrix Regularizers (Laplacian)
* Equilibrium Model Formulation

***
**Stategy**
1. Parameter Estimation w/ Probabilistic PCA
2. State Estimation w/ PPCA AutoEncoder
3. Latent State Estimation w/ PPCA Decoder

***
**Field Initialization**

* Mean
* Partial Convolutions

**Weight Initialization**
* scikit-learn - PCA 