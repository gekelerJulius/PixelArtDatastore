# Alpha


For the sprite model: a fourth channel, binarized at export only where it
is near-binary. Pixel-art alpha is not 1-bit: a quarter of the train tier's
lossless transparent files carry semi-transparent pixels, and the glows,
shadows and glass among them are drawn (`docs/measured/embedder.md § 14ep`).
But 0.0665 [0.0560, 0.0783] of them are *near-binary*: semi pixels on under
2% of the visible ones. Those are anti-aliased cut-out outlines and stray
pixels, not effects (`docs/measured/pixels-and-sheets.md § 14fj`). The
`gen_set_*` export thresholds those at 128 and copies every other file's
alpha as drawn. `clean` does not, because the store keeps what was drawn,
and `clean.restore` binarizes only lossy files.

For the scene model, do **not** reach for LayerDiffuse. Most cut-outs are
binary once the export has run the rule above, and `true_palette` is stored
per image — so composite each training image onto a flat background colour that is *not in that image's palette*, and
name the colour in the caption. After `clean` returns the output to native
resolution with a small palette, removing that background is a flood fill from
the corners. The quarter of transparent files with a drawn glow or shadow
composites into colours the fill will not take. Whether the scene sets drop
them or keep the blend is open until the scene export is built.

Cheaper and more reliable than latent transparency, and only possible because
the palette was stored.
