I use a self-excited, alternating gait: differential hip motion supplies phase without a clock. Phase-leading units coordinate leg extension and swing clearance; other units provide spring compensation, damping, pitch stabilization, height-sensitive stance timing, and soft hip limits. Action noise is nearly suppressed. These hand-designed weights are untested.

```edits
# Hip oscillator
W1[2, 0] = -0.5
W1[5, 0] = 0.5
W1[11, 0] = 0.24
W1[14, 0] = -0.24
b1[0] = 0.1

# Rear stance, front stance, and front-foot phase features
W1[0, 1:4] = [-3, 3, 3]
W1[1, 1:4] = -1.2
W1[2, 1:4] = -2.4
W1[5, 1:4] = 2.4
W1[9, 1:4] = [-0.35, 0.35, 0.35]
W1[10, 1:4] = -0.12
W1[11, 1:4] = [0.12, 0.12, 0.10]
W1[14, 1:4] = [-0.12, -0.12, -0.10]
b1[1:4] = [0.65, 0.43, 0.43]

# Suppress common-mode hip motion
W1[2, 4] = 0.5
W1[5, 4] = 0.5
W1[11, 4] = 0.04
W1[14, 4] = 0.04

# Torso pitch feedback
W1[1, 5] = 2
W1[10, 5] = 0.25
b1[5] = -0.1

# Hip spring compensation
W1[2, 6] = 0.5
W1[5, 7] = 0.5

# Hip damping
W1[11, 8] = 0.04
W1[14, 9] = 0.04

# Shin feedback
W1[3, 10] = 0.5
W1[12, 10] = 0.07
W1[6, 11] = 0.5
W1[15, 11] = 0.07

# Foot feedback
W1[4, 12] = 0.5
W1[13, 12] = 0.06
W1[7, 13] = 0.5
W1[16, 13] = 0.067

# Additional extension when low or descending
W1[0, 14] = -3
W1[9, 14] = -0.25
b1[14] = -0.09

# Soft hip-limit feedback
W1[2, 15] = -10
b1[15] = -4.3
W1[5, 16] = 10
b1[16] = -5.5

# Opposed hip drive
W2[0, 0] = 0.85
W2[0, 3] = -0.65

# Phase-coordinated shins and feet
W2[1, 1] = -0.72
W2[1, 2] = 0.60
W2[2, 4] = -0.82
W2[3, 5] = -0.62

# Hip synchronization and torso stabilization
W2[4, 0] = -0.7
W2[4, 3] = -0.7
W2[5, 0] = 0.5
W2[5, 3] = 0.5

# Spring compensation and foot orientation
W2[6, 0] = 2
W2[6, 2] = -0.6
W2[7, 3] = 1.4
W2[7, 5] = -0.6

# Joint damping and local feedback
W2[8, 0] = -0.875
W2[9, 3] = -1.125
W2[10, 1] = -0.3
W2[11, 4] = -0.3
W2[12, 2] = -0.5
W2[13, 5] = -0.6

# Height support
W2[14, 1] = -0.12
W2[14, 2] = 0.08
W2[14, 4] = 0.12
W2[14, 5] = 0.08

# Soft-limit corrections
W2[15, 0] = 0.15
W2[16, 3] = -0.15

# Posture biases, including soft-limit offsets
b2[0:6] = [0.25, -0.06, 0.16, -0.23, 0.08, 0.12]

# Constant log standard deviations
b2[6:12] = -10
```