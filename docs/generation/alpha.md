# Alpha


For the sprite model: a fourth channel. Done.

For the scene model, do **not** reach for LayerDiffuse. Pixel-art alpha is
binary, and `true_palette` is stored per image — so composite each training
image onto a flat background colour that is *not in that image's palette*, and
name the colour in the caption. After `clean` returns the output to native
resolution with a small palette, removing that background is a flood fill from
the corners.

Cheaper and more reliable than latent transparency, and only possible because
the palette was stored.
