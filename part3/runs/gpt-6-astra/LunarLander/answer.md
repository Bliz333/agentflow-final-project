I encode the supplied PD heuristic. Tanh banks approximate the clipped tilt target and absolute horizontal displacement; nearly linear units provide feedback. Contact gates disable steering and retain vertical braking.

The logits approximate \(1000[0.05,A,H,-A]\), where
\(A=\tfrac12\operatorname{clip}(0.5x+v_x,-0.4,0.4)-0.5\theta-\omega\) and \(H=0.275|x|-0.5y-0.5v_y\). This makes action sampling nearly deterministic. Performance is untested.

```edits
# Clipped tilt target: 40 tanh units.
W1[0, 0:40] = 40
W1[2, 0:40] = 80
b1[0:40] = [
  31.2, 29.6, 28, 26.4, 24.8, 23.2, 21.6, 20,
  18.4, 16.8, 15.2, 13.6, 12, 10.4, 8.8, 7.2,
  5.6, 4, 2.4, 0.8, -0.8, -2.4, -4, -5.6,
  -7.2, -8.8, -10.4, -12, -13.6, -15.2, -16.8, -18.4,
  -20, -21.6, -23.2, -24.8, -26.4, -28, -29.6, -31.2
]
W2[0:40, 1] = 5
W2[0:40, 3] = -5

# Absolute horizontal displacement: 42 paired thresholds.
W1[0, 40:124] = 60
b1[40:82] = [
  -0.75, -2.25, -3.75, -5.25, -6.75, -8.25, -9.75,
  -11.25, -12.75, -14.25, -15.75, -17.25, -18.75, -20.25,
  -21.75, -23.25, -24.75, -26.25, -27.75, -29.25, -30.75,
  -32.25, -33.75, -35.25, -36.75, -38.25, -39.75, -41.25,
  -42.75, -44.25, -45.75, -47.25, -48.75, -50.25, -51.75,
  -53.25, -54.75, -56.25, -57.75, -59.25, -60.75, -62.25
]
b1[82:124] = [
  0.75, 2.25, 3.75, 5.25, 6.75, 8.25, 9.75,
  11.25, 12.75, 14.25, 15.75, 17.25, 18.75, 20.25,
  21.75, 23.25, 24.75, 26.25, 27.75, 29.25, 30.75,
  32.25, 33.75, 35.25, 36.75, 38.25, 39.75, 41.25,
  42.75, 44.25, 45.75, 47.25, 48.75, 50.25, 51.75,
  53.25, 54.75, 56.25, 57.75, 59.25, 60.75, 62.25
]
W2[40:82, 2] = 3.4375
W2[82:124, 2] = -3.4375

# Attitude and angular-velocity feedback.
W1[4, 124] = 0.0005
W1[5, 124] = 0.001
W2[124, 1] = -1000000
W2[124, 3] = 1000000

# Altitude feedback, disabled upon contact.
W1[1, 125] = 0.001
W2[125, 2] = -500000

# Vertical-velocity feedback, active even upon contact.
W1[3, 126] = 0.001
W2[126, 2] = -500000

# Either leg contacting saturates all airborne-only features.
W1[6:8, 0:126] = 1000
W1[6:8, 127] = 1000

# Cancel saturated features and their constant offsets at contact.
W2[127, :] = [0, 999800, 499711.25, -999800]

# Coast threshold and absolute-value reconstruction offset.
b2[:] = [50, 0, 288.75, 0]
```