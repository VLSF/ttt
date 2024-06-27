This page describes several simple datasets for operator learning in high dimensions. All datasets are for PDEs with analytic solutions, so one only needs to represent known solutions in compressed form using only $O(d)$ memory.

# Convection equation

Consider equation
```math
\frac{\partial u(x, t)}{\partial t} + v\cdot\nabla u(x, t) = 0,\,u(x, 0) = u_0(x),
```
with solution $u(x, t) = u_0(x - vt)$.

To use this in high dimensions I assume that initial conditions are given in a separable form
```math
u_0(x) = \sum_{j=1}^{R} \prod_{i=1}^{d} \phi^{j}_{i}(x_i).
```
After that the representation of solution at any particular time $T$ is straightforward to compute and represent in a tensor train format. Code that is doing just that can be found here https://github.com/VLSF/ttt/blob/main/datasets/tt_datasets/convection.py.

For elementary functions $\phi^{j}_{i}(x_i)$ I consider three options:
1. Haar -- box functions of variable width.
2. Gauss -- unnormalized densities of normal distribution with different variance.
3. Laplace -- functions from $\left(z - \min z\right)\big/\left(\max z - \min z\right)$ where $z\sim\mathcal{N}\left(0, \left(I-\Delta\right)^{-1}\right).$

To encode $v$ I use scalar field $\phi = v^\top x$, so $v = \nabla \phi.$

# Diffusion equation

Consider equation
```math
-\Delta u(x) = f(x),\,\left.u(x)\right|_{x\in\partial\Gamma} = 0, \Gamma = \left(0, 1\right)^{d}.
```

To find the solution, we consider eigenproblem
```math
-\Delta u_k = \lambda_k u_k,\,\left.u_k\right|_{x\in\partial\Gamma} = 0,
```
with straightforward solution
```math
u_k = \prod_{i=1}^{d} \sin\left(\pi k_i x_i\right),\,\lambda_k = \sum_{i=1}^{d} \left(\pi k_i\right)^2.
```

Now for $f(x)$ is given in the basis of eigenfunctions, the solution reads
```math
f(x) = \sum_{k} f_k u_k(x) \Rightarrow u(x) = \sum_{k} \frac{1}{\lambda_k} f_k u_k(x).
```

Unfortunately, the expression above is not immediately useful even if $f(x)$ has separable form. The reason for that is $\sum_{k}$ has exponential number of terms and fails to factorise on individual sums because of unfortunate factor $\frac{1}{\lambda_k}$ that tangles different indices.

It is possible to resolve this problem considering exponential sums. I mostly follow [book of Khoromskij](https://books.google.ru/books?id=bIxsDwAAQBAJ&printsec=frontcover&dq=khoromski+tensor+numerical+methods&hl=en&newbks=1&newbks_redir=0&sa=X&redir_esc=y#v=onepage&q&f=false).

More specifically, suppose we somehow constructed the following approximation (this can be done constructivelly with Laplace transformation and sinc approximation, see section 2.4.3. of Khoromskij book)
```math
\frac{1}{x} = \sum_{i=1}^{N} w_{i} \exp(\alpha_i x),
```
and that it is accurate for sufficiently small $N$. This would allows us to write
```math
\frac{1}{\lambda_k} = \sum_{i=1}^{N} w_{i} \prod_{k=1}^{d}\exp(\alpha_i \lambda_k),
```
so for separable $f(x)$ the sum $\sum_{k}$ will factorise on independent sums.

It is easy to show that with exponential series we can write the following rank-$N$ solution for separable right-hand side
```math
f(x) = \prod_{j=1}^{d} \left(\sum_{k_j=1}^{M_{j}}f_{k_j}\sin(\pi k_j x_{j})\right) \Longrightarrow u(x) = \sum_{r=1}^{N} w_{r}\prod_{j=1}^{d} \left(\sum_{k_j=1}^{M_{j}}u^{r}_{k_j}\sin(\pi k_j x_{j})\right),
```
with coefficients $u^{r}_{k_j}$ given by
```math
u^{r}_{k_j} = f_{k_j}\exp(a_r (\pi k_{j})^2).
```

This mean by linearity for each rank-$1$ term in $f(x)$ we get rank-$N$ approximate solution in separable form. This is implemented in https://github.com/VLSF/ttt/blob/main/datasets/tt_datasets/diffusion.py with additional tt compression to prevent rank of the solution to grow beyond reasonable limits.

# Convection-diffusion equation

**To do**