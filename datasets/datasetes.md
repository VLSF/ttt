This documents is for tracing available datasets for operator learning on structured grid in simple domains. Ideally, we also want to report known results here and a link on a backup copy of each dataset.

# PDEBench: An Extensive Benchmark for Scientific Machine Learning

https://arxiv.org/abs/2210.07182

## Datasets

|Dataset|$d$|
|:---|:---:|
|advection|$1+1$|
|Burgers|$1+1$|
|diffusion-reaction|$1+1$, $2+1$|
|diffusion-sorption|$1+1$|
|compressible Navier-Stokes|$1+1$, $2+1$, $3+1$|
|incompressible Navier-Stokes|$2+1$|
|Darcy flow|$2$|
|shallow-water|$2+1$|

## Reported results

The main variable of interest is normalised root-mean-squared-error

```math
\text{nRMSE} = \frac{\left\| u_\text{pred} - u_\text{true}\right\|}{\left\|u_\text{true}\right\|}.
```

Below are selected reported results for FNO

|Dataset|nRMSE|
|:---|:---:|
|diffusion-sorption|$1.7\times10^{-3}$|
|diffusion-reaction $2+1$|$1.2\times10^{-1}$|
|shallow-water equation|$4.4\times10^{-3}$|
|advection $\beta=0.1$|$9.3\times10^{-3}$|
|advection $\beta=4.0$|$1.0\times10^{-2}$|
|Burgers $\nu=0.001$|$4.2\times10^{-2}$|
|Burgers $\nu=1.0$|$3.1\times10^{-3}$|
|Darcy flow $\beta=0.01$|$2.5\times10^{0}$|
|Darcy flow $\beta=100.0$|$6.4\times10^{-3}$|
|diffusion-reaction $2+1$, $\nu=0.5,\,\rho=1.0$|$1.4\times10^{-3}$|
|compressible Navier-Stokes, $1+1$, $\nu=\eta=0.01$, Rand, periodic|$9.5\times10^{-2}$|
|compressible Navier-Stokes, $2+1$, $\nu=\eta=0.01$, Rand, periodic|$1.7\times10^{-1}$|
|compressible Navier-Stokes, $3+1$, $M=1.0$, inviscid, Rand, periodic|$3.7\times10^{-1}$|

## Downloading and processing datasets

Data is available in https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/darus-2986. All data is in the format HDF5 https://docs.h5py.org/en/stable/quick.html. Working with this data is straightforward. Below is an example how this can be done for [Burgers dataset](https://darus.uni-stuttgart.de/file.xhtml?fileId=281365&version=8.0)

```python
import numpy as np
import h5py

data = h5py.File('1D_Burgers_Sols_Nu1.0.hdf5', 'r')
f = np.array(data['tensor'])
t = np.array(data['t-coordinate'])
x = np.array(data['x-coordinate'])

targets = np.expand_dims(np.transpose(f[:, :, ::8], (0, 2, 1)), 1)
features = np.zeros_like(targets) + targets[:, :, :, :1]
coordinates = np.stack(np.meshgrid(x[::8], t[:-1], indexing="ij"))

np.savez("Burgers_nu_1.0.npz", targets=targets, features=features, coordinates=coordinates)
```

# Factorized Fourier Neural Operators

https://arxiv.org/abs/2111.13802

**to do**
