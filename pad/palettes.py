"""Published pixel-art palettes, as hex values.

Every list is copied from the Lospec Palette List, the database pixel artists
publish to: the slug is named per palette so a value can be checked against
`https://lospec.com/palette-list/<slug>.hex`. Hardcoded on purpose - the match
pass runs over 7.9M rows offline, and a network read inside it is a failure
mode, not a feature.

The entry (58) asked for "PICO-8 (22)". PICO-8's published palette is 16: a
pixel is a 4-bit value, so the console has 16 colours (0-15) and a further 16
"secret" ones (128-143) that are not part of the palette. The 16 are here.

Names are Lospec's slugs, with the two DawnBringer lists also named by the
shorter name artists use (DB16, DB32).
"""

# slug -> hex values, in the order the source lists them. Order is not used by
# the matcher; it is kept so a list can be diffed against the source.
PALETTES = {
    # https://lospec.com/palette-list/pico-8 - Lexaloffle's PICO-8 fantasy console
    "pico-8": [
        "000000", "1d2b53", "7e2553", "008751", "ab5236", "5f574f",
        "c2c3c7", "fff1e8", "ff004d", "ffa300", "ffec27", "00e436",
        "29adff", "83769c", "ff77a8", "ffccaa",
    ],
    # https://lospec.com/palette-list/dawnbringer-16 - DB16, by DawnBringer
    "db16": [
        "140c1c", "442434", "30346d", "4e4a4e", "854c30", "346524",
        "d04648", "757161", "597dce", "d27d2c", "8595a1", "6daa2c",
        "d2aa99", "6dc2ca", "dad45e", "deeed6",
    ],
    # https://lospec.com/palette-list/dawnbringer-32 - DB32, by DawnBringer
    "db32": [
        "000000", "222034", "45283c", "663931", "8f563b", "df7126",
        "d9a066", "eec39a", "fbf236", "99e550", "6abe30", "37946e",
        "4b692f", "524b24", "323c39", "3f3f74", "306082", "5b6ee1",
        "639bff", "5fcde4", "cbdbfc", "ffffff", "9badb7", "847e87",
        "696a6a", "595652", "76428a", "ac3232", "d95763", "d77bba",
        "8f974a", "8a6f30",
    ],
    # https://lospec.com/palette-list/endesga-32 - E32, by ENDESGA
    "endesga-32": [
        "be4a2f", "d77643", "ead4aa", "e4a672", "b86f50", "733e39",
        "3e2731", "a22633", "e43b44", "f77622", "feae34", "fee761",
        "63c74d", "3e8948", "265c42", "193c3e", "124e89", "0099db",
        "2ce8f5", "ffffff", "c0cbdc", "8b9bb4", "5a6988", "3a4466",
        "262b44", "181425", "ff0044", "68386c", "b55088", "f6757a",
        "e8b796", "c28569",
    ],
    # https://lospec.com/palette-list/endesga-64 - E64, by ENDESGA
    "endesga-64": [
        "ff0040", "131313", "1b1b1b", "272727", "3d3d3d", "5d5d5d",
        "858585", "b4b4b4", "ffffff", "c7cfdd", "92a1b9", "657392",
        "424c6e", "2a2f4e", "1a1932", "0e071b", "1c121c", "391f21",
        "5d2c28", "8a4836", "bf6f4a", "e69c69", "f6ca9f", "f9e6cf",
        "edab50", "e07438", "c64524", "8e251d", "ff5000", "ed7614",
        "ffa214", "ffc825", "ffeb57", "d3fc7e", "99e65f", "5ac54f",
        "33984b", "1e6f50", "134c4c", "0c2e44", "00396d", "0069aa",
        "0098dc", "00cdf9", "0cf1ff", "94fdff", "fdd2ed", "f389f5",
        "db3ffd", "7a09fa", "3003d9", "0c0293", "03193f", "3b1443",
        "622461", "93388f", "ca52c9", "c85086", "f68187", "f5555d",
        "ea323c", "c42430", "891e2b", "571c27",
    ],
    # https://lospec.com/palette-list/aap-64 - AAP-64, by carloslep
    "aap-64": [
        "060608", "141013", "3b1725", "73172d", "b4202a", "df3e23",
        "fa6a0a", "f9a31b", "ffd541", "fffc40", "d6f264", "9cdb43",
        "59c135", "14a02e", "1a7a3e", "24523b", "122020", "143464",
        "285cc4", "249fde", "20d6c7", "a6fcdb", "ffffff", "fef3c0",
        "fad6b8", "f5a097", "e86a73", "bc4a9b", "793a80", "403353",
        "242234", "221c1a", "322b28", "71413b", "bb7547", "dba463",
        "f4d29c", "dae0ea", "b3b9d1", "8b93af", "6d758d", "4a5462",
        "333941", "422433", "5b3138", "8e5252", "ba756a", "e9b5a3",
        "e3e6ff", "b9bffb", "849be4", "588dbe", "477d85", "23674e",
        "328464", "5daf8d", "92dcba", "cdf7e2", "e4d2aa", "c7b08b",
        "a08662", "796755", "5a4e44", "423934",
    ],
    # https://lospec.com/palette-list/resurrect-64 - by 7thAtlas
    "resurrect-64": [
        "2e222f", "3e3546", "625565", "966c6c", "ab947a", "694f62",
        "7f708a", "9babb2", "c7dcd0", "ffffff", "6e2727", "b33831",
        "ea4f36", "f57d4a", "ae2334", "e83b3b", "fb6b1d", "f79617",
        "f9c22b", "7a3045", "9e4539", "cd683d", "e6904e", "fbb954",
        "4c3e24", "676633", "a2a947", "d5e04b", "fbff86", "165a4c",
        "239063", "1ebc73", "91db69", "cddf6c", "313638", "374e4a",
        "547e64", "92a984", "b2ba90", "0b5e65", "0b8a8f", "0eaf9b",
        "30e1b9", "8ff8e2", "323353", "484a77", "4d65b4", "4d9be6",
        "8fd3ff", "45293f", "6b3e75", "905ea9", "a884f3", "eaaded",
        "753c54", "a24b6f", "cf657f", "ed8099", "831c5d", "c32454",
        "f04f78", "f68181", "fca790", "fdcbb0",
    ],
    # https://lospec.com/palette-list/nintendo-entertainment-system - the NES
    # 2C02 palette as artists publish it (55 entries; the hardware's 64-index
    # table repeats colours, which this list drops)
    "nes": [
        "000000", "fcfcfc", "f8f8f8", "bcbcbc", "7c7c7c", "a4e4fc",
        "3cbcfc", "0078f8", "0000fc", "b8b8f8", "6888fc", "0058f8",
        "0000bc", "d8b8f8", "9878f8", "6844fc", "4428bc", "f8b8f8",
        "f878f8", "d800cc", "940084", "f8a4c0", "f85898", "e40058",
        "a80020", "f0d0b0", "f87858", "f83800", "a81000", "fce0a8",
        "fca044", "e45c10", "881400", "f8d878", "f8b800", "ac7c00",
        "503000", "d8f878", "b8f818", "00b800", "007800", "b8f8b8",
        "58d854", "00a800", "006800", "b8f8d8", "58f898", "00a844",
        "005800", "00fcfc", "00e8d8", "008888", "004058", "f8d8f8",
        "787878",
    ],
    # https://lospec.com/palette-list/gameboy - the original DMG screen's four
    # greens, the values every emulator and shader uses
    "gameboy": [
        "0f380f", "306230", "8bac0f", "9bbc0f",
    ],
    # https://lospec.com/palette-list/pocketgb - the Pocket's four greys
    "gameboy-pocket": [
        "4e3f2a", "605444", "887b6a", "aea691",
    ],
    # https://lospec.com/palette-list/fourbit - the four-bit palette, by Lospec
    "fourbit": [
        "000000", "960503", "2d6605", "be6908", "042d71", "993374",
        "309074", "c09377", "4e809c", "dc819c", "76dc9e", "ffdc9e",
        "4fa5ff", "dda7ff", "76ffff", "ffffff",
    ],
    # https://lospec.com/palette-list/2x2x2 - two levels per channel: the eight
    # colours a 1-bit-per-channel image has. Generated, not copied: there is no
    # value to get wrong.
    "2x2x2": [
        "000000", "0000ff", "00ff00", "00ffff", "ff0000", "ff00ff",
        "ffff00", "ffffff",
    ],
    # https://lospec.com/palette-list/zx-spectrum - the ZX Spectrum's 15 colours
    "zx-spectrum": [
        "000000", "0000d8", "0000ff", "d80000", "ff0000", "d800d8",
        "ff00ff", "00d800", "00ff00", "00d8d8", "00ffff", "d8d800",
        "ffff00", "d8d8d8", "ffffff",
    ],
}


def rgb(name):
    """`name` as an (n, 3) float32 array of 0-255 channel values.

    Imported inside: this module is read by the browse views, which must not
    pay for numpy at import, and by the probe, which wants it.
    """
    import numpy as np

    hexes = PALETTES[name]
    return np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in hexes],
                    np.float32)
