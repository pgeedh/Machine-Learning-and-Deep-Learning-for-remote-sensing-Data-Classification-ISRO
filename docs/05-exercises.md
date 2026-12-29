# 5. Try it yourself

Change one thing at a time, keep the seed, and compare held-out **site** scores.

1. Set `width` in `UNet` to 16, then 64. Where does more capacity stop helping?
2. Remove the class weights. Which classes suffer?
3. Turn off augmentation. Watch the gap between block and site scores.
4. Drop BAND5. How much was shortwave infrared contributing?
5. Train on winter only, then on all seasons. Compare with the seasons report.

If you tune many settings against the test sites, they stop being a fair test.
Keep one site that you look at only at the end.
