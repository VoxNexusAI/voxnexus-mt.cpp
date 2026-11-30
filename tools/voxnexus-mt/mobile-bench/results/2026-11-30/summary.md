# Summary

4 sessions, 48 cells, 0 failed cells, 0 cells replaced after a connection failure.

## Generation rate (tokens/s), median over the inputs

| model | Pixel 10 (Tensor G5) | SM-A057G (SM6225) | SM-A346N (MT6877) | SM-S938U1 (SM8750) |
|---|---:|---:|---:|---:|
| voxnexus-mt 0.6B (ours) | 131.2 | 12.2 | 60.1 | 199.9 |

## Peak PSS (MiB), largest over the inputs

| model | Pixel 10 (Tensor G5) | SM-A057G (SM6225) | SM-A346N (MT6877) | SM-S938U1 (SM8750) |
|---|---:|---:|---:|---:|
| voxnexus-mt 0.6B (ours) | 506 | 439 | 519 | 517 |

## Output length relative to the FLORES reference (characters)

Wall time grows with the length of the output. A model that leaves out sentences finishes sooner; generation rate and time to first token do not depend on it.

| model | median | lowest | inputs below 0.7 |
|---|---:|---:|---:|
| voxnexus-mt 0.6B (ours) | 0.91 | 0.86 | 0 of 6 |

## Measured speed calls that ended with the frequency cap below 95% of the maximum

Every call starts on a cool core; a long call can still heat it until the kernel lowers the cap.

| model | Pixel 10 (Tensor G5) | SM-A057G (SM6225) | SM-A346N (MT6877) | SM-S938U1 (SM8750) |
|---|---:|---:|---:|---:|
| voxnexus-mt 0.6B (ours) | 0% | 0% | 0% | 0% |

## Model files

| model | runtime | file MiB | output / embedding tensor type |
|---|---|---:|---|
| voxnexus-mt 0.6B (ours) | voxnexus | 346 | token_embd.weight: Q4_0 |
