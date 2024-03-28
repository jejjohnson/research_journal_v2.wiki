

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
**Resources**
* [EUMETSAT Training](https://training.eumetsat.int/course/view.php?id=424)
* Computational Linear Algebra - [FastAI](https://github.com/fastai/numerical-linear-algebra)
* Randomized SVD - [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.utils.extmath.randomized_svd.html) | [Cola - TBD](https://github.com/wilson-labs/cola/tree/main/cola/linalg/tbd) | [rSVD - JAX](https://github.com/secretflow/spu/blob/main/sml/utils/extmath.py)
* Truncated SVD - [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)
* PCA - [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
* Many Matrix Factorization & Decomposition Algorithms - [scikit-learn](https://scikit-learn.org/stable/modules/classes.html#module-sklearn.decomposition)
* Scalable Eigenvalue Decomposition on GPU - [Cola - Docs](https://cola.readthedocs.io/en/stable/package/cola.linalg.html#eigenvalues-and-eigenvectors)
* Adjoint Matrix Linear Operator - [Cola - Adjoint](https://cola.readthedocs.io/en/stable/package/cola.ops.html) | [Cola - Linear Operator Method](https://cola.readthedocs.io/en/stable/package/cola.linear_operators.html)

***
### Gaussian Process


***
### EOF

> We use a the classic DINEOF algorithm to perform gap-filling on missing data.

***
**Missing Data Challenges**
* Losses with masks - [MVN - BayesNewton](https://github.com/AaltoML/BayesNewton/blob/main/bayesnewton/utils.py#L376) | [numpyro](https://num.pyro.ai/en/latest/distributions.html#numpyro.distributions.distribution.Distribution.mask)
* Initialization with missing data
* Land-Ocean Masks - [ xeofs - nan types](https://xeofs.readthedocs.io/en/latest/overview_2_features.html#handling-missing-values) | [xeofs - Sanitizer](https://github.com/xarray-contrib/xeofs/blob/main/xeofs/preprocessing/sanitizer.py)

***
**Baseline**
* Classic DINEOF algorithm 
* Iterative Updates
* Scalable Iterative Eigenvalue Decomposition
* Covariance Matrix Regularizers (Laplacian)
* Equilibrium Model Formulation

**Examples**
* Simplest Example (no fast eigenvalue solver) - [tieof](https://github.com/theleokul/tieof/blob/master/model/dineof.py)
* Simple Example (no fast eigenvalue solver) - [PyPlume](https://github.com/jerukan/PyPlume/blob/master/pyplume/gapfill_algs/eof_functions.py)

***
**Stategy**
1. Parameter Estimation w/ Probabilistic PCA
2. State Estimation w/ PPCA AutoEncoder
3. Latent State Estimation w/ PPCA Decoder

***
**Field Initialization**

* Mean
* Partial Convolutions - [Astropy](https://docs.astropy.org/en/stable/convolution/index.html)

**Weight Initialization**
* scikit-learn - PCA 


***
**Tutorials**
* PCA From Scratch - EOFs Perspective
* PCA w/ scikit-learn - API, Scale
* PCA as a minimization problem - 
* DINEOF w/ Missing Data
* AE with missing data - [CNN AE Denoiser - Keras](https://keras.io/examples/vision/autoencoder/) | [MAE - keras](https://keras.io/examples/vision/masked_image_modeling/)
* PPCA from scratch
* state estimation with PPCA AE
* latent state estimation with PPCA Decoder
* VAE from scratch
* VAE generalization - Conditional Flow Model w/ Stochastic Transformations
* state estimation w/ Conditional Flow
* Latent State Estimation w/ Conditional Flow
* Patch-Based Conditional Flow