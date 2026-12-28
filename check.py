import numpy as np, onset_retention_full as m
rng = np.random.default_rng(0); k = 0
for i in range(500):
    h, th = m.make_fall(rng, i % 10)
    k += int(m.gate(h, th)[-1] == 0)
print(k / 500)   # harapan: sekitar 0.10
