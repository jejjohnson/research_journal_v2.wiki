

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

> The upside of interpolation methods is that they are physically consistent, i.e., things that are closer should be similar.
> The downside of this is that it isn’t causally consistent. Especially with respect to time.
> In addition, coordinate-based methods have trouble capturing multiscale activities because this requires many many samples which becomes expensive very fast.

***
### EOF

> We use a the classic DINEOF algorithm to perform gap-filling on missing data.

* **
**Resources**
* [EUMETSAT Training](https://training.eumetsat.int/course/view.php?id=424)
* Linear Algebra with xarray - [einstats](https://einstats.python.arviz.org/en/latest/index.html)
* Computational Linear Algebra - [FastAI](https://github.com/fastai/numerical-linear-algebra)
* Randomized SVD - [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.utils.extmath.randomized_svd.html) | [Cola - TBD](https://github.com/wilson-labs/cola/tree/main/cola/linalg/tbd) | [rSVD - JAX](https://github.com/secretflow/spu/blob/main/sml/utils/extmath.py)
* Truncated SVD - [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html)
* PCA - [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
* Many Matrix Factorization & Decomposition Algorithms - [scikit-learn](https://scikit-learn.org/stable/modules/classes.html#module-sklearn.decomposition)
* Scalable Eigenvalue Decomposition on GPU - [Cola - Docs](https://cola.readthedocs.io/en/stable/package/cola.linalg.html#eigenvalues-and-eigenvectors)
* Adjoint Matrix Linear Operator - [Cola - Adjoint](https://cola.readthedocs.io/en/stable/package/cola.ops.html) | [Cola - Linear Operator Method](https://cola.readthedocs.io/en/stable/package/cola.linear_operators.html)
* Overview - POD, DMD, etc - [libROM](https://www.librom.net/features.html#proper-orthogonal-decomposition)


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
**Tutorials** - GP

* Locality - K-Nearest Neighbours (Unstructured, Semantic) vs Radius Neighbours (Structured)
* Weighted Distances - Inverse, RBF
* Scale - Algorithm (KD-Tree, Ball-Tree, [R-Tree](https://towardsdatascience.com/speed-up-your-geospatial-data-analysis-with-r-trees-4f75abdc6025), [PyNNDescent](https://github.com/lmcinnes/pynndescent))
* Scale - Hardware (Parallel CPU, GPU)
* Kernel Density Estimation
* GPs from scratch
* GPs with a PPL
* Scale - Algorithm (Subset, Approximate Kernel - inversion, logdet), Hardware (GPU)
* Reduced Points - Sparse GP (Fixed vs Variable)
* Locality at Scale - Patches - Split-Apply-Combine (Patch Size, Stride, DataLoader, Weighted Stitching)
* MegaScale Patching from the cloud
* Patches - MegaScale Combination with memory issues
* Patches vs Neighbours
* Patch-Based - GP & SparseGP Interpolation
* Linear Regression
* Basis Function - Polynomial, RBF, Spherical Harmonics
* Neural Fields

***
**Tutorials**

> In this tutorial, we will look at feature extractors as a way to fill in the gaps.
> we will start with the simplest method: PCA/EOFs/POD which is a parametric linear method.
> We will apply this method to missing data.
> Afterwards, we will enhance this method by using more non-linear representations.


* PCA From Scratch - EOFs Perspective - [SVD or Eigs](http://comp6237.ecs.soton.ac.uk/lectures/pdf/04_covariance_HO_jh.pdf) | [A Tutorial on the Proper Orthogonal  Decomposition](https://depositonce.tu-berlin.de/bitstream/11303/9456/5/podnotes_aiaa2019.pdf)
* Scalable PCA From Scratch - [Jax + GPU + Randomized PCA](https://github.com/alonfnt/pcax/blob/main/pcax/pca.py) | [Randomized Eigs](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/utils/extmath.py#L562)
* PCA w/ scikit-learn - API, Scale
* PCA as a minimization problem - 
* PCA w/ Observation Operator (Missing Data) - [DEQ vs BiLevelOpt](https://arxiv.org/abs/2206.13193) | [Amortization Tutorial](https://arxiv.org/abs/2202.00665)
* DINEOF w/ Missing Data
* AE with missing data - [CNN AE Denoiser - Keras](https://keras.io/examples/vision/autoencoder/) | [MAE - keras](https://keras.io/examples/vision/masked_image_modeling/)
* PPCA from scratch - [PPCA w/ EM](https://github.com/ctgk/PRML/tree/main/prml/dimreduction) | has [PPCA w/ EM - Tipping](https://github.com/zzaym/Probabilistic-and-Bayesian-PCA/blob/master/ppca.py) | [PPCA w/ EM (clear)](https://github.com/ctgk/PRML/blob/main/prml/dimreduction/pca.py)
* PPCA w/ Missing Data - [PPCA + EM](https://github.com/allentran/pca-magic/blob/master/ppca/_ppca.py)
* PPCA with Numpyro - MLE, MAP, VI, MCMC
* state estimation with PPCA AE
* latent state estimation with PPCA Decoder
* VAE from scratch
* VAE generalization - Conditional Flow Model w/ Stochastic Transformations
* state estimation w/ Conditional Flow
* Latent State Estimation w/ Conditional Flow
* Patch-Based Conditional Flow


***
**Tutorials** - Dynamical Models

> In this tutorial, we will work with dynamical models.
> We will look at the anatomy of a state space model to understand all of the pieces.
> Then we will look at the Dynamic Mode Decomposition as the simplest start.
> Then we will look at some more non-linear structures taking inspiration from Numerical methods. 

* Anatomy of a State Space Model - Initial Condition, Dynamical Model, Measurement Model
* DMD From Scratch - [Video](https://youtu.be/-VENSFxJstU?si=xHft8s9FAnU0lI24)
* Scaling -> Randomized SVD, Scalable Eigenvalue Decomposition
* DMD as a Minimization Problem - OptDMD
* DMD w/ Missing Observations
* Markovian Gaussian Process
* Conditional Flows
