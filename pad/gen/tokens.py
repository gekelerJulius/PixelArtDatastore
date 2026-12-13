"""Palette-blind tokens (scratchpad/tok.py, shared by G1 and G2): token = (absolute Oklab L band, hue slot in the
band), so a token means the same lightness in every image whatever its colour count (owner: rank order would make
index 7 light brown in one image and black in another)."""
import numpy as np
NB, NS = 16, 4
NT = NB * NS


def tokens(rgb):
    """(token map uint8, {token: mean Oklab}, sqrt-area vector). Slots rank a band's colours by area; past NS they
    join the slot nearest in (a, b), so a slot is 'the n-th hue at this lightness', never a colour."""
    import torch
    from pad.gen.colour import oklab
    from pad.gen.finish import colours
    cols, inv, cnt = colours(rgb)
    lab = oklab(torch.from_numpy(cols / 127.5 - 1).float()).numpy()
    band = np.clip((lab[:, 0] * NB).astype(int), 0, NB - 1)
    tok = np.zeros(len(cols), int)
    for b in np.unique(band):
        j = np.where(band == b)[0]
        j = j[np.argsort(-cnt[j])]
        head = j[:NS]
        tok[head] = b * NS + np.arange(len(head))
        for c in j[NS:]:
            tok[c] = b * NS + np.argmin(((lab[head, 1:] - lab[c, 1:]) ** 2).sum(1))
    mean, area = {}, np.zeros(NT)
    for t in np.unique(tok):
        m = tok == t
        mean[t] = (lab[m] * cnt[m, None]).sum(0) / cnt[m].sum()
        area[t] = cnt[m].sum()
    return tok[inv].reshape(rgb.shape[:2]).astype(np.uint8), mean, np.sqrt(area / area.sum())


def to_rgb(lab):
    import torch
    from pad.gen.colour import from_oklab
    x = from_oklab(torch.from_numpy(np.asarray(lab, np.float32))).numpy()
    return np.clip((x + 1) * 127.5 + 0.5, 0, 255).astype(np.uint8)


def fill(tmap, donor):
    """Colour a token map from a donor's {token: Oklab}: the same (band, slot) if the donor has it, else its nearest
    token moved to the band's centre L - lightness from the drawing, hue and chroma from the donor."""
    dt = np.array(list(donor))
    db_, ds = np.divmod(dt, NS)
    lut = np.zeros((NT, 3), np.float32)
    for t in np.unique(tmap):
        b, s = divmod(int(t), NS)
        if t in donor:
            lut[t] = donor[t]
        else:
            c = donor[dt[np.argmin(np.abs(db_ - b) + 0.3 * np.abs(ds - s))]].copy()
            c[0] = (b + 0.5) / NB
            lut[t] = c
    return to_rgb(lut[tmap])
