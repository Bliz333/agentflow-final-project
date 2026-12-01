Use near-linear state feedback:
\[
u \approx 0.10x+3.30(\theta+0.001666667)+0.23\dot x+0.48\dot\theta.
\]
This stabilizes the pole while gently recentering the cart. The angle offset compensates for the pole geometry’s slight built-in lean. One hidden unit computes the feedback at reduced scale, keeping tanh nearly linear; the output restores its scale. All other hidden units remain unused. Constant log-standard-deviation −30 makes exploration negligible.

```edits
W1[0:4, 0] = [0.001, 0.033, 0.0023, 0.0048]
b1[0] = 0.000055
W2[0, 0] = 100
b2[1] = -30
```