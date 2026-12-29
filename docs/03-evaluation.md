# 3. Knowing whether it works

## Do not test on what you trained on

Neighbouring pixels look almost identical. If overlapping tiles are split at
random, the test set contains near-copies of training tiles and the score is
inflated. Two stricter tests are used:

- **held-out blocks:** whole 6 km squares of the training regions.
- **held-out sites:** regions never used for training. This is the number that
  predicts how the model behaves somewhere new.

## Read more than accuracy

- **Precision:** of the pixels called farmland, how many are?
- **Recall:** of the true farmland pixels, how many were found?
- **IoU:** correct / (correct + false alarms + misses).
- **Mean IoU:** the average over classes, so small classes count equally.

A map that is 80% farmland gives 80% accuracy to a model that only ever says
"farmland". Its mean IoU exposes it.

## Always have a baseline

`evaluate` prints the per-pixel model beside the U-Net on the same pixels. The
gap is what spatial context is worth. Also look at the pictures: run `predict`.
