# linear-regression-from-scratch
In this repository, I explore different types of linear regression and hand-derive the math needed for them from scratch. So far, I have explored gradient descent, but there is more to come.

# linear-regression-from-scratch

Implementing linear regression from first principles: hand-deriving the
math, coding the algorithms in pure NumPy, and verifying against
scikit-learn. Part of a self-directed AI/ML study plan.

---

## Linear Regression — Theory Notes

Notes from working through the model: what is being fit, what the
residuals represent, and why we minimize squared error.

![Linear regression notes, page 1](linreg1.png)
![Linear regression notes, page 2](linreg2.png)
![Linear regression notes, page 3](linreg3.png)

---

## Deriving the MSE Gradients

The loss function:

$$L = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - (mx_i + b)\right)^2$$

Hand-derived partial derivatives with respect to the slope and intercept:

![MSE derivation, page 1](msederiv1.png)
![MSE derivation, page 2](msederiv2.png)

Results:

$$\frac{\partial L}{\partial m} = -\frac{2}{n}\sum_{i=1}^{n} x_i\left(y_i - \hat{y}_i\right)
\qquad
\frac{\partial L}{\partial b} = -\frac{2}{n}\sum_{i=1}^{n}\left(y_i - \hat{y}_i\right)$$

These two expressions are what gradient descent evaluates at each step to
decide which direction to move the parameters.

---

## Implementation

`Gradient Descent From Scratch (1).ipynb` contains a `LinearRegressionGd` class
written in pure NumPy (no scikit-learn):

- `__init__` — stores the learning rate and epoch count, initializes m and b to 0
- `predict` — applies the current line to the input
- `fit` — runs the training loop: predict, compute residuals, record MSE,
  evaluate both gradients, step both parameters against them

Tested on synthetic data generated as `y = 3x + 7 + noise`, so the true
parameters are known in advance. The model recovers m ≈ 3.0 and b ≈ 7.0.

## Ordinary Least Squares (OLS) — Closed Form

Gradient descent *approximates* the best-fit line by stepping downhill over
many epochs. OLS skips the stepping and solves for the answer directly.

The key idea: the loss surface over all (m, b) is a bowl, and its lowest point
is the single spot where the gradient is zero. Instead of walking there, I set
the partial derivatives above to zero and solve the resulting equations.

Hand-derived on paper:

![OLS derivation, page 1](olsderiv1.png)

Setting $\partial L/\partial b = 0$ forces the line through the data's center
$(\bar{x}, \bar{y})$. Setting $\partial L/\partial m = 0$ gives the slope as the
ratio of covariance to variance:

$$m = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2} = \frac{\mathrm{Cov}(x, y)}{\mathrm{Var}(x)}
\qquad
b = \bar{y} - m\bar{x}$$

**Intuition.** The slope is covariance (how much x and y move together) divided
by the variance of x (how much x spreads on its own) — co-movement converted
into rise-over-run. It is precisely the slope that leaves no linear relationship
between x and the residuals: once this m is set, x carries no further
information about the leftover error. The intercept then slides the line
vertically so it passes through $(\bar{x}, \bar{y})$.

---

## Implementation — OLS

`ols_from_scratch.ipynb` contains a `LinearRegressionOLS` class in pure NumPy:

- `__init__` — initializes m and b to `None` (no learning rate or epochs needed)
- `fit` — computes the means of X and y, builds the covariance-style numerator
  and the variance denominator from the paired deviations, and sets m and b
  directly from the closed form. No loop.
- `predict` — applies the learned line to the input, identical to the GD version

Because OLS is exact rather than iterative, it needs no training loop and no
convergence tuning — the entire `fit` is a handful of lines.

### Verification

Tested on the same synthetic data, `y = 3x + 7 + noise`:

| Method   | Slope (m) | Intercept (b) |
|----------|-----------|---------------|
| True     | 3.0000    | 7.0000        |
| OLS      | 3.0004    | 6.9330        |
| sklearn  | 3.0004    | 6.9330        |

The OLS output matches scikit-learn's `LinearRegression` to within
`rtol=1e-6` (asserted) — confirming the closed form is exact. The gradient
descent model, run on the same data, agrees only within `rtol=1e-2`, which is
the expected signature of an approximate method versus an exact one.

GD and OLS reach the same bottom of the same bowl — one by walking, one by
solving.
