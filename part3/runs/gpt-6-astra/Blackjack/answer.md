Stick on **19–21**, hard **17–18**, hard **13–16 against 2–6**, hard **12 against 4–6**, and soft **18 against 2–8**. Hit otherwise.

Five tanh units detect these disjoint sticking cases. The output combines them with a ±50 logit margin, making action sampling effectively deterministic.

```edits
b1[0:5] = [-10, -30, -50, -50, -50]

# Unit 0: any 19–21
W1[19:22, 0] = 20

# Unit 1: hard 17–18
W1[17:19, 1] = 20
W1[43, 1] = 20

# Unit 2: hard 13–16 against dealer 2–6
W1[13:17, 2] = 20
W1[34:39, 2] = 20
W1[43, 2] = 20

# Unit 3: hard 12 against dealer 4–6
W1[12, 3] = 20
W1[36:39, 3] = 20
W1[43, 3] = 20

# Unit 4: soft 18 against dealer 2–8
W1[18, 4] = 20
W1[34:41, 4] = 20
W1[44, 4] = 20

# Stick if any detector activates; otherwise hit
W2[0:5, 0] = 50
b2[0] = 200
```