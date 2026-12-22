# Many references, and a vocabulary of artists' patches: the owner's two ideas, gated (2026-10-29)

The owner's response to [moonshots.md](moonshots.md):

* **R. Retrieve a set, not one image.** Take up to 8 nearest training images, or fewer when fewer are close enough
  to the prompt (a threshold decides), and give the model the whole set to draw a *new* image from. The worry: a
  combination can be a sensible mix of the references' concepts, or a blend that no artist would draw (an average
  of SigLIP vectors in no-man's-land). The same input serves a user who hands over a few reference images.
* **T. A vocabulary of image parts.** Learn the patches real artists draw and train a model to combine them. The
  open problem is M1's: patches from different images bring different palettes (greyscale, colour snap, palette
  matching?). Make it hierarchical, n-gram style, so two frequent small patches merge into one reusable bigger
  token and generation gets shorter.

This page reports what each idea had to clear first, what was measured, how each would be built, and a ranking.

One file per section:

1. [R. Many references](multiref-and-tokens/01-r-many-references.md)
2. [T. A vocabulary of artists' patches](multiref-and-tokens/02-t-a-vocabulary-of-artists-patches.md)
3. [The queue](multiref-and-tokens/03-the-queue.md)
