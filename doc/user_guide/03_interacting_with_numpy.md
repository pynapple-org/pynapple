---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.16.4
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

Interaction with numpy
======================

This tutorial shows how pynapple objects interact with numpy.

```{code-cell} ipython3
:tags: [hide-cell]
import numpy as np
import pynapple as nap
import pandas as pd
```

Several time series objects are available, depending on the shape of the data.

- `TsdTensor` : for data with more than 2 dimensions, typically movies.
- `TsdFrame` : for column-based data. It can easily be converted to a `pandas.DataFrame`. Columns can be labelled and selected as in pandas.
- `Tsd` : for one-dimensional time series. It can be converted to a `pandas.Series`.
- `Ts` : for timestamps only.


```{contents}
:local:
:depth: 2
```



+++

Initialization
--------------


```{code-cell} ipython3
tsdtensor = nap.TsdTensor(t=np.arange(100), d=np.random.rand(100, 5, 5), time_units="s")
tsdframe = nap.TsdFrame(t=np.arange(100), d=np.random.rand(100, 3), columns = ['a', 'b', 'c'])
tsd = nap.Tsd(t=np.arange(100), d=np.random.rand(100))
ts = nap.Ts(t=np.arange(100))

print(tsdtensor)
```

`Tsd` and `Ts` can be converted to a `pandas.Series`.


```{code-cell} ipython3
print(tsd.as_series())
```

`TsdFrame` can be converted to a `pandas.DataFrame`.


```{code-cell} ipython3
print(tsdframe.as_dataframe())
```

Attributes
----------
The numpy array is accessible through the attributes `.values` and `.d`, and through the functions [`as_array()`](pynapple.Tsd.as_array) and [`to_numpy()`](pynapple.Tsd.to_numpy).
The time index is a `TsIndex` object, accessible through `.index` or `.t`.
The attributes `.shape` and `.ndim` are also available.


```{code-cell} ipython3
print(tsdtensor.ndim)
print(tsdframe.shape)
print(len(tsd))
```

Slicing
-------
Slicing works as it does for a numpy array. The first dimension is always time, and the time support is passed on whenever a pynapple object is returned.

Slicing the first 10 elements returns a `TsdTensor`.


```{code-cell} ipython3
print(tsdtensor[0:10])
```

Selecting the first column returns a `Tsd`.


```{code-cell} ipython3
print(tsdframe[:,0])
```

Selecting the first element returns a numpy ndarray.


```{code-cell} ipython3
print(tsdtensor[0])
```

`None` (also called `np.newaxis`) inserts a dimension of length one. Adding a
dimension before time returns the underlying array, because time is no longer
the first dimension. These two expressions have the same result:

```{code-cell} ipython3
print(tsdtensor[None].shape)
print(tsdtensor[None, ...].shape)
```

Adding a dimension after time keeps the timestamps and time support:

```{code-cell} ipython3
print(type(tsd[:, None]))  # TsdFrame
print(type(tsdframe[..., None]))  # TsdTensor
```

Indexing with `None` or an ellipsis follows NumPy's output shape, including for
empty and single-sample series. Selecting a single time
point with an integer removes the time dimension, so `tsdtensor[0, None]`
returns an array. Advanced indexing may also move or combine dimensions; a
time-series object is returned only when a one-dimensional time selection
remains the first output dimension. Column metadata is retained only when
the output's column dimension still represents the original frame columns.
For example, `tsdframe[:, 0, None]` creates a new column dimension and does not
inherit the original column labels or metadata. The source object is unchanged.

An empty selection such as `tsdframe[[]]` keeps the original columns and metadata
but selects no timestamps. Scalar Boolean indices and multidimensional Boolean
masks return the underlying array's result, since they insert a selection
dimension or combine multiple input dimensions.

Slicing along time never changes the time support.


```{code-cell} ipython3
print(tsd.time_support)
print(tsd[0:20].time_support)
```

`TsdFrame` offers special slicing similar to `pandas.DataFrame`.

Only `TsdFrame` supports column labels and indexing by column label.


```{code-cell} ipython3
print(tsdframe.loc['a'])
print(tsdframe.loc[['a', 'c']])
```

Arithmetic
----------
Arithmetic operations work as they do in numpy.


```{code-cell} ipython3
tsd = nap.Tsd(t=np.arange(5), d=np.ones(5))
print(tsd + 1)
```

Array operations on a time series are possible, provided that the dimensions match.
The output is still a time series object.


```{code-cell} ipython3
print(tsd - np.ones(5))
```

However, operations like this one are not permitted:


```{code-cell} ipython3
try:
	tsd + tsd
except Exception as error:
	print(error)
```

Array operations
----------------
The most common numpy functions return a time series if the first dimension of the output matches the length of the time index.

Here the `TsdTensor` is averaged along the time axis. The output is a numpy array.


```{code-cell} ipython3
print(np.mean(tsdtensor, 0))
```

Here averaging across the second dimension returns a `TsdFrame`.


```{code-cell} ipython3
print(np.mean(tsdtensor, 1))
```

This is not the case for FFT functions.


```{code-cell} ipython3
try:
	np.fft.fft(tsd)
except Exception as error:
	print(error)
```

Concatenating
-------------
Time series can be concatenated, provided that they do not overlap: the time indexes must already be sorted across all the time series to concatenate.


```{code-cell} ipython3
tsd1 = nap.Tsd(t=np.arange(5), d=np.ones(5))
tsd2 = nap.Tsd(t=np.arange(5)+10, d=np.ones(5)*2)
tsd3 = nap.Tsd(t=np.arange(5)+20, d=np.ones(5)*3)

print(np.concatenate((tsd1, tsd2, tsd3)))
```

It is also possible to concatenate along another axis if the time indexes match up to pynapple's float precision.


```{code-cell} ipython3
tsdframe = nap.TsdFrame(t=np.arange(5), d=np.random.randn(5, 3))

print(np.concatenate((tsdframe, tsdframe), 1))
```

Splitting
---------
Array split functions are also implemented.


```{code-cell} ipython3
print(np.array_split(tsdtensor[0:10], 2))
```

Modifying
---------
It is possible to modify a time series element-wise.


```{code-cell} ipython3
print(tsd1)

tsd1[0] = np.pi

print(tsd1)
```

It is also possible to modify a time series with a Boolean mask.


```{code-cell} ipython3
tsd[tsd.values>0.5] = 0.0

print(tsd)
```

Sorting
---------
It is not possible to sort along the first dimension, as it would break the order of the time index.


```{code-cell} ipython3
tsd = nap.Tsd(t=np.arange(100), d=np.random.rand(100))

try:
	np.sort(tsd)
except Exception as error:
	print(error)
```
