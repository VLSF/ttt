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
|diffusion-reaction $1+1$, $\nu=0.5$, $\rho=1.0$|$1.4\times10^{-3}$|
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

I downloaded selected datasets and processed them (see [this notebook](https://github.com/VLSF/ttt/blob/main/datasets/processing_data/processing%20PDE%20bench.ipynb)). Table below contain links to the original and processed datasets.

|Dataset|PDEBench link|Yandex Disk link|
|:---|:---:|:---:|
|diffusion-sorption|[1D_diff-sorp_NA_NA.h5](https://darus.uni-stuttgart.de/file.xhtml?fileId=133020&version=8.0)|[1D_diff-sorp_NA_NA.npz](https://disk.yandex.ru/d/AtU0U3XaZYgLwg)|
|diffusion-reaction $2+1$|[2D_diff-react_NA_NA.h5](https://darus.uni-stuttgart.de/file.xhtml?fileId=133017&version=8.0)|[2D_diff-react_NA_NA.npz](https://disk.yandex.ru/d/ODW8NKG2cjzB4w)|
|shallow-water equation|[2D_rdb_NA_NA.h5](https://darus.uni-stuttgart.de/file.xhtml?fileId=133021&version=8.0)|[2D_rdb_NA_NA.npz](https://disk.yandex.ru/d/TQoL4RuuklWpew)|
|advection $\beta=0.1$|[1D_Advection_Sols_beta0.1.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=255672&version=8.0)|[1D_Advection_Sols_beta0.1.npz](https://disk.yandex.ru/d/XvniRi0zVCBnfA)|
|advection $\beta=4.0$|[1D_Advection_Sols_beta4.0.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=255676&version=8.0)|[1D_Advection_Sols_beta4.0.npz](https://disk.yandex.ru/d/6Ly82WU1qTrLTg)|
|Burgers $\nu=0.001$|[1D_Burgers_Sols_Nu0.001.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=268190&version=8.0)|[1D_Burgers_Sols_Nu0.001.npz](https://disk.yandex.ru/d/45uLA4lXS6myZQ)|
|Burgers $\nu=1.0$|[1D_Burgers_Sols_Nu1.0.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=281365&version=8.0)|[1D_Burgers_Sols_Nu1.0.npz](https://disk.yandex.ru/d/SBierWKpH7CcZg)|
|Darcy flow $\beta=0.01$|[2D_DarcyFlow_beta0.01_Train.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=133217&version=8.0)|[2D_DarcyFlow_beta0.01_Train.npz](https://disk.yandex.ru/d/uaG9ZlnedwoeTg)|
|Darcy flow $\beta=100.0$|[2D_DarcyFlow_beta100.0_Train.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=133221&version=8.0)|[2D_DarcyFlow_beta100.0_Train.npz](https://disk.yandex.ru/d/7XkIfN8hJ2a2RA)|
|diffusion-reaction $1+1$, $\nu=0.5$, $\rho=1.0$|[ReacDiff_Nu0.5_Rho1.0.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=133177&version=8.0)|[ReacDiff_Nu0.5_Rho1.0.npz](https://disk.yandex.ru/d/BGkrhI41nC5LRQ)|
|compressible Navier-Stokes, $1+1$, $\nu=\eta=0.01$, Rand, periodic|[1D_CFD_Rand_Eta0.01_Zeta0.01_periodic_Train.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=164672&version=8.0)|[1D_CFD_Rand_Eta0.01_Zeta0.01_periodic_Train.npz](https://disk.yandex.ru/d/luLjOaYOwUZpHg)|
|compressible Navier-Stokes, $2+1$, $\nu=\eta=0.01$, Rand, periodic|[2D_CFD_Rand_M1.0_Eta0.01_Zeta0.01_periodic_128_Train.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=164690&version=8.0)|[2D_CFD_Rand_M1.0_Eta0.01_Zeta0.01_periodic_128_Train_train_1.npz](https://disk.yandex.ru/d/7zrawseVX2bDJA), [2D_CFD_Rand_M1.0_Eta0.01_Zeta0.01_periodic_128_Train_train_2.npz](https://disk.yandex.ru/d/_XjqwynBgi_ivQ), [2D_CFD_Rand_M1.0_Eta0.01_Zeta0.01_periodic_128_Train_test.npz](https://disk.yandex.ru/d/gqXZDyFZ4jg5mg)|
|compressible Navier-Stokes, $3+1$, $M=1.0$, inviscid, Turb, periodic|[3D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_Train.hdf5](https://darus.uni-stuttgart.de/file.xhtml?fileId=164694&version=8.0)|[3D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_Train_train_1.npz](https://disk.yandex.ru/d/FHGKNN0di-JL6A), [3D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_Train_train_2.npz](https://disk.yandex.ru/d/A89jJPz_Ncxf5w), [3D_CFD_Turb_M1.0_Eta1e-08_Zeta1e-08_periodic_Train_test.npz](https://disk.yandex.ru/d/2mdqpsZvaIPZgg)|

# Factorized Fourier Neural Operators

https://arxiv.org/abs/2111.13802

**to do**
