# 2. How the network learns

## From one pixel to its surroundings

The baseline in `baseline.py` looks at four numbers, one pixel, and draws
straight boundaries between classes. But a green pixel could be a wheat field or
a tree. What separates them is the neighbourhood: fields are smooth rectangles,
orchards and forest are textured.

A **convolution** slides a small window of weights over the image and computes a
weighted sum at each position. The weights are learned. Stacking convolutions,
with a non-linearity (ReLU) between them, builds edges into textures into shapes.

## The U-Net (`model.py`)

    64x64  down1 ───────────────────────► dec1  64x64   one label per pixel
     32x32   down2 ─────────────────► dec2  32x32
      16x16     down3 ───────────► dec3  16x16
        8x8          bottom: widest view

Going down, pooling halves the size so each window covers more ground. Going up,
resolution is restored. The sideways arrows (**skip connections**) return fine
detail, so field edges stay sharp.

## Training (`engine.py`)

For each batch of tiles:

1. **Forward:** the network scores every class for every pixel.
2. **Loss:** cross-entropy is large when the true class got a low probability.
3. **Backward:** back-propagation finds how each weight affected the loss.
4. **Step:** AdamW nudges the weights to reduce it.

One pass over all tiles is an **epoch**. The learning rate rises then falls
(`OneCycleLR`): big steps to travel, small ones to settle.

Two choices matter for this data. Farmland covers most of the map, so rare
classes get larger **class weights**; otherwise "everything is farmland" scores
well. Pixels with no label are marked 255 and ignored.

## Augmentation (`dataset.py`)

Flips, quarter turns and small brightness changes make new examples whose answer
is still known. The label is turned together with the image.
