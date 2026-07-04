# Parametric Curve Fitting — Flam R&D/AI Assignment

## Problem
Find the unknown parameters `θ`, `M`, `X` of the parametric curve:

```
x(t) = t*cos(θ) - e^(M|t|)*sin(0.3t)*sin(θ) + X
y(t) = 42 + t*sin(θ) + e^(M|t|)*sin(0.3t)*cos(θ)
```

for `6 ≤ t ≤ 60`, given 1500 unlabeled `(x, y)` points sampled from the curve
(`xy_data.csv`), and bounds:

- `0° < θ < 50°`
- `-0.05 < M < 0.05`
- `0 < X < 100`

## Approach

### 1. Forward model
Implemented `parametric_curve(theta_deg, M, X, t)` directly from the given
equations, converting `θ` from degrees to radians before applying trig
functions (numpy expects radians).

### 2. Sanity check
Before fitting, plotted the forward model with an arbitrary guess
(`θ=20°, M=0.01, X=50`) against the real data as a scatter overlay. The
guessed curve landed in a similar region and shape as the real data,
confirming the forward model was implemented correctly.

### 3. Loss function — nearest point on a dense curve
Since individual `t` values are not given for each data point, this is
treated as a curve-fitting problem rather than direct regression. For any
candidate `(θ, M, X)`:

1. Generate a dense set of curve points (5000 samples over `t ∈ [6, 60]`).
2. For every real data point, compute the distance to every point on the
   dense curve and take the minimum (nearest point on the candidate curve).
3. Average these minimum distances across all data points → the loss.

Squared Euclidean distance was used during optimization (smoother gradient,
faster convergence) rather than L1, since the assignment's grading metric
(L1) is non-smooth and harder for gradient-based optimizers to work with
directly.

### 4. Optimization
Used `scipy.optimize.minimize` with `method="L-BFGS-B"`, which supports the
given parameter bounds directly. 

### 5. Multi-start verification
Ran the optimizer from 5 very different random starting guesses across the
parameter space. All five runs converged to the same result
(`θ≈30°, M≈0.03, X≈55`), confirming this is the true global optimum and not
a local-minimum artifact from a lucky initial guess.

### 6. Final evaluation metric (L1)
Since the assignment scores using L1 distance between sampled points, wrote
a second function `total_l1_loss` — same nearest-point logic as the fitting
loss, but using `|dx| + |dy|` instead of squared distance — and evaluated it
at the final fitted parameters to report a score consistent with the
grading criteria.

## Results

```
θ = 30°   (0.5236 rad)
M = 0.03
X = 55
Mean L1 loss ≈ 0.0041
```

The fitted curve overlaps the measured data almost perfectly (see
`fit_result.png`).

## Files
- `solve.py` — full pipeline: forward model, loss functions, multi-start
  optimization, L1 evaluation, and overlay plot.
- `xy_data.csv` — given data.
- `fit_result.png` — overlay plot of fitted curve vs. measured data.

## Desmos
Equation plotted at: `<PASTE YOUR SAVED DESMOS LINK HERE>`

```
(t*cos(0.5236)-e^{0.03|t|}·sin(0.3t)sin(0.5236)+55, 42+t*sin(0.5236)+e^{0.03|t|}·sin(0.3t)cos(0.5236))
```
with domain `6 ≤ t ≤ 60`.

## How to run
```bash
pip install numpy pandas matplotlib scipy
python solve.py
```
