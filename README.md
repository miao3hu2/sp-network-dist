# sp-network-dist

A package for obtaining the spectrum of a random series-parallel network. Theory comes from my paper at [arXiv:2506.23894](https://arxiv.org/abs/2506.23894).

![Test network: two parallel pairs of Gaussian tensors in series](figures/test_network.svg)

## Introduction

A series-parallel network is a network constructed from a sequence of series and parallel compositions on a set of node tensors. A neural network is a typical example of a series-parallel network. This package computes the distribution of an arbitrary series-parallel network with random independent Gaussian tensors on the nodes (or random *neurons*) in the asymptotic region, i.e. $d\to\infty$, using method from free probability theory. This package is a direct numerical implementation of the theory in my paper, where we have proved that the asymptotic spectrum of a random series-parallel network can be obtained by a sequence of free and classicial multiplicative convolutions of the asymptotic spectra of the node tensors.

## Quick start

The main module is `sp_network_dist.py`. It provides with two ways to build a series-parallel network. 

### Infer the network from a canonical algebraic form

For every series-parallel network, one can describe the network as an algebraic equation of an abstract neuron `u`, using `Series(...)` and `Parallel(...)`. Then a network is constructed by calling `infer` with the edge dimension `d`:

```python
from sp_network_dist import infer, Series, Parallel
import numpy as np

net = infer(lambda u: Series(Parallel(u, u), Parallel(u, u)), d=6)

x = np.geomspace(1e-3, 10, 200)
p = net.dist.pdf(x)          # density of the eigenvalues of M^T M
print(net.dist.atom)         # point mass at 0
```

### Building the network by hand

On the other hand, one can specify the input and output dimensions for each neurons manually, and then contract these neurons using `Series(...)` and `Parallel(...)` to get the network: 

```python
from sp_network_dist import Neuron, Series, Parallel
import numpy as np

d = 6

W1 = Neuron(d, d**2)        
W2 = Neuron(d, d**2)
W3 = Neuron(d**2, d)
W4 = Neuron(d**2, d)
left = Parallel(W1, W2)
right = Parallel(W3, W4)
net = Series(left, right) # Here has a dimension check.

x = np.geomspace(1e-3, 10, 200)
p = net.dist.pdf(x)
```

This method is more flexible compared with the first one, as one can put other types of random tensors on the nodes instead of only Gaussian tensors. However, one has to be very careful about the dimensions. 

A series junction is checked when it is built. Every neuron on the left side has the same output dimension as the other left neurons, every neuron on the right side has the same input dimension as the other right neurons, and the left block's total output dimension must equal the right block's total input dimension. Otherwise
`ValueError: interface dim mismatch ...` is raised.

## Validation

`test.ipynb` samples the network above with real Gaussian tensors ($d = 6$, 2000 samples) and
compares the eigenvalues of $M^\top M$ with the package's prediction:

![Empirical vs. predicted spectrum of Series(Parallel(u, u), Parallel(u, u))](figures/spectrum_comparison.png)

The prediction matches the histogram of the eigenvalues of the example. Running the
notebook regenerates `figures/spectrum_comparison.png`.

Note that the discontinuity of the theoretical curve comes from nonideal numerical methods using for integrations and suppressions of extremal behaviors. It is a numerical artifact not a flaw of the theory. 

## Caveats

I am using mostly brutal force methods to compute Cauchy transform, Stieltjes inversion, and S transformation, so running the package for a large series-parallel network would require large memory and take long time. An optimization of this package will be considered if I find my package useful in practice. Feel free to leave comments.