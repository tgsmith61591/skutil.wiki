Transformers
============
All transformers in skutil will take the arg `cols=None` (None being the default, which will automatically use all columns), which allows transformers to operate only on a subset of columns rather than the entire matrix. See `SelectiveMixin` for more information on the selective nature of some transformers.

Currently implemented `TransformerMixin` classes:
- `BoxCoxTransformer`
  - Estimate lambda parameters to perform the (BoxCox transformation)[https://en.wikipedia.org/wiki/Power_transform#Box.E2.80.93Cox_transformation]
- `YeoJohnsonTransformer`
  - Estimate lambda parameters to perform the (YeoJohnson transformation)[https://www.stat.umn.edu/arc/yjpower.pdf]
- `SpatialSignTransformer`
  - Estimate the parameters for the (Spatial Sign transformation)[http://www.ncbi.nlm.nih.gov/pubmed/16711760]
- `SelectiveImputer`
  - Impute a select set of features, leaving the others as they are
- `SelectiveScaler`
  - Scale a select set of features, leaving the others as they are
- `FunctionMapper`
  - Map a function to a set of features (useful for extremely messy incoming data).
  - Imagine we have the following dataframe in pandas (stored in `df`):

| country | some_pct | some_currency |
|---------|----------|---------------|
| USA     | 56%      | $75,000       |
| MEX     | 62%      | $42,000       |
| FRA     | 75%      | $68,000       |

```python
import pandas as pd
from skutil.preprocessing import FunctionMapper

def fun(x):
    return x.replace('[\$,%]', '', regex=True).astype(float)

transformer = FunctionMapper(cols=['some_pct','some_currency'], fun=fun).fit(df)
>>> transformer.transform(df)
```

...will yield:

| country | some_pct | some_currency |
|---------|----------|---------------|
| USA     | 56.0     | 75000.0       |
| MEX     | 62.0     | 42000.0       |
| FRA     | 75.0     | 68000.0       |

This can easily be put into a sklearn `Pipeline`, for example:

```python
from sklearn.pipeline import Pipeline
pipe = Pipeline([
    ('function_1', FunctionMapper(cols=['some_pct','some_currency'], fun=fun)), # the function mapper
    ('encoder',    OneHotCategoricalEncoder()), # maybe we want the next step to encode the categorical feature
    ('bc',         BoxCoxTransformer(cols=['some_pct','some_currency'])) # maybe now we want to transform these
])

>>> pipe.fit_transform(df)
```

| some_pct | some_currency |country.FRA|country.MEX|country.USA|country.NA|
|----------|---------------|---------|---------|---------|----------|
| 0.396543 | 2.964437e+13  | 0.0     | 0.0     | 1.0     | 0.0      |
| 0.396547 | 5.656215e+12  | 0.0     | 1.0     | 0.0     | 0.0      |
| 0.396551 | 2.240639e+13  | 1.0     | 0.0     | 0.0     | 0.0      |

      

#### Example of BoxCox transformation results:

```python
## Example using BoxCoxTransformer
import pandas as pd
from skutil.preprocessing import BoxCoxTransformer
from scipy import stats

## Create a matrix of two-columns
X = np.array([stats.loggamma.rvs(5, size=500) + 5,
              stats.loggamma.rvs(5, size=500) + 5]).transpose()

fig = plt.figure()
ax1 = fig.add_subplot(211)
prob = stats.probplot(X[:,0], dist=stats.norm, plot=ax1)
ax1.set_xlabel('')
ax1.set_title('Probplot against normal distribution')

Xdf = pd.DataFrame.from_records(data=X)
transformer = BoxCoxTransformer(as_df=False).fit(Xdf)
ax2 = fig.add_subplot(212)
prob = stats.probplot(transformer.transform(Xdf)[:,0], dist=stats.norm, plot=ax2)
ax2.set_title('Probplot after Box-Cox transformation')
```

![Transformed vs. Non-transformed](https://raw.githubusercontent.com/tgsmith61591/skutil/master/doc/images/bc_ex1.png)



Encoders
=========
Currently implemented encoders:
- `OneHotCategoricalEncoder`:
  - Should be the first phase in your `Pipeline` object. Takes a Pandas dataframe, imputes missing categorical data with a provided string and dummies out the object (string) columns. Finally, returns a `numpy.ndarray` transformed array.
- `SafeLabelEncoder`:
  - Wraps sklearn's `LabelEncoder`, but encodes unseen data in your test set as a default factor-level value (99999).

```python
## Example use of OneHotCategoricalEncoder
import numpy as np
from skutil.preprocessing import SafeLabelEncoder, OneHotCategoricalEncoder
import pandas as pd

## An array of strings
X = np.array([['USA','RED','a'],
              ['MEX','GRN','b'],
              ['FRA','RED','b']])
x = pd.DataFrame.from_records(data = X, columns = ['A','B','C'])

## Tack on a numeric col:
x['n'] = np.array([5,6,7])

## Fit the encoder -- default return is pandas DataFrame
o = OneHotCategoricalEncoder(as_df=False).fit(x)

## Notice that the numeric data is now BEFORE the dummies
>>> o.transform(x)
[[ 5.,  0.,  0.,  1.,  0.,  0.,  1.,  0.,  1.,  0.,  0.],
 [ 6.,  0.,  1.,  0.,  0.,  1.,  0.,  0.,  0.,  1.,  0.],
 [ 7.,  1.,  0.,  0.,  0.,  0.,  1.,  0.,  0.,  1.,  0.]]

## We can extract the new names:
>>> o.trans_nms_
['n', 'A.FRA', 'A.MEX', 'A.USA', 'A.NA', 'B.GRN', 'B.RED', 'B.NA', 'C.a', 'C.b', 'C.NA']

## Notice we have one extra factor level for each column (i.e., 'A.NA').
## This is to hold factor levels in testing that we didn't see in training.
## Most sklearn algorithms will shrink that coefficient to zero in training,
## or completely ignore it so it's merely a placeholder for elegant handling
## of new data. Let's test what happens on unseen data:
Y = np.array([['CAN','BLU','c']])
y = pd.DataFrame.from_records(data = Y, columns = ['A','B','C'])

## Add the numeric var in at the end
y['n'] = np.array([7])
>>> o.transform(y)
[[ 7.,  0.,  0.,  0.,  1.,  0.,  0.,  1.,  0.,  0.,  1.]]

## Notice only the 'x.NA' features are populated!
```