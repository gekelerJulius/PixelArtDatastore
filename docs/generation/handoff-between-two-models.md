# Handoff between the two models


The sprite model emits RGBA at native resolution. The scene model wants a
512 px reference. The bridge is nearest-neighbour upscale — and **the scale must
be part of the scene prompt**, or a 64×64-native character lands in a
16×16-native-looking tavern.

Condition the scene model on `pixel_scale` explicitly during training (the
features table has ground truth for every image) and it becomes a controllable
parameter at inference instead of a lottery.
