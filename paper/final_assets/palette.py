# -*- coding: utf-8 -*-
"""Three publication palettes for final_assets.

Selection is driven by the FIG_PALETTE environment variable so a whole figure
set can be rebuilt in another scheme without touching code:

    FIG_PALETTE=muted python build.py            # default
    FIG_PALETTE=steel python build.py
    FIG_PALETTE=earth python build.py

Every scheme keeps the SAME semantic roles, so nothing but colour changes:

    super   supervised methods          (cool, first group)
    unsup   unsupervised methods        (warm, second group)
    cac     criterion validity          (green/teal family, paper-wide)
    acc     task accuracy               (brick/terracotta, paper-wide)
    ref     neutral accent for reference markers (purple family)
    task    classification / regression / clustering, used ONLY where the
            task itself is the encoded variable (main-fig4, ed-fig1 rows,
            ed-fig2 region bands); chosen to stay clear of cac/acc hues.
    factor  the eight variance-decomposition factors (main-fig6/7)
    cmap_cac  sequential ramp for |rho| style heat maps
    cmap_div  diverging ramp for the CAC matrix (zero is meaningful)

All colours are deliberately desaturated (grey mixed in, chroma held at
mid-low) following the publishing practice of Nature/Cell figures: colour
carries data, grey carries structure.
"""
from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

SCHEMES = {
    # ------------------------------------------------------------------
    # A. Muted / balanced (Tableau-muted family): blue vs amber, teal vs
    #    brick.  Closest to the old look but with chroma pulled back.
    # ------------------------------------------------------------------
    "muted": dict(
        super="#4E79A7", unsup="#D08B3E", cac="#3F8E7B", acc="#BF6357",
        ref="#7B6A9B", ink="#232323", mute="#7A7A7A", grey="#909090",
        grid="#E6E6E6",
        task=("#4A4E8C", "#B08A3E", "#96496B"),
        tints=("#ECECF3", "#F4EFE0", "#F3E9ED"),
        factor=("#2F5D8A", "#6C9BC4", "#3F8E7B", "#8FA83E",
                "#D08B3E", "#E3BC72", "#B4655E", "#D9D9D9"),
        cmap_cac=["#F7FAF9", "#DCEDE7", "#B4D8CD", "#7FBBAB",
                  "#4B9683", "#2A7059", "#174F3F"],
        # diverging ramp kept deliberately mid-tone: ed-fig2 prints a number in
        # every cell, so both tails must stay light enough for dark ink.
        cmap_div=["#C08C82", "#DCB6AC", "#EFDFD8", "#F8F5F2",
                  "#DDE7F1", "#B7CBE0", "#7E9FC3"],
    ),
    # ------------------------------------------------------------------
    # B. Steel / deep-cool (Nature-subfamily look): navy + burnt orange,
    #    deep teal + dark brick.  Highest value contrast of the three,
    #    safest for greyscale printing.
    # ------------------------------------------------------------------
    "steel": dict(
        super="#2C58A3", unsup="#C97B2E", cac="#2F7F6E", acc="#A6433C",
        ref="#7A5195", ink="#1F1F1F", mute="#6F6F6F", grey="#8A8A8A",
        grid="#E4E4E4",
        task=("#3F4076", "#9C7A32", "#7E3D59"),
        tints=("#EAEAF1", "#F2ECDD", "#F1E7EB"),
        factor=("#1F4E79", "#4F81BD", "#2F7F6E", "#7F9A3F",
                "#C97B2E", "#E0B45F", "#A6433C", "#CFCFCF"),
        cmap_cac=["#F6F9F8", "#D5E7E2", "#A8CEC3", "#6FAF9C",
                  "#3C8A75", "#21634F", "#123F35"],
        cmap_div=["#BF877D", "#D9B3A9", "#EDDCD5", "#F8F5F2",
                  "#D6E2EE", "#A9C1D8", "#6C90B8"],
    ),
    # ------------------------------------------------------------------
    # C. Earth / sage: steel-grey blue + clay, sage + terracotta.  Softest
    #    of the three; reads as warm-neutral on white paper.
    # ------------------------------------------------------------------
    "earth": dict(
        super="#5B7C99", unsup="#C08552", cac="#6B8E6E", acc="#A45A52",
        ref="#8A6A8F", ink="#262626", mute="#7C7C7C", grey="#949494",
        grid="#E8E6E2",
        task=("#52567F", "#A98A4E", "#8E4E68"),
        tints=("#EFEEF2", "#F3EEDF", "#F2E9EC"),
        factor=("#4A6C85", "#8AA6BB", "#6B8E6E", "#A8A25E",
                "#C08552", "#DDB98A", "#A45A52", "#DCD8D2"),
        cmap_cac=["#F8F9F6", "#E1EADF", "#C0D4BA", "#97B58C",
                  "#6F9268", "#4C6F46", "#2F4B2C"],
        cmap_div=["#C08A7C", "#D9B4A6", "#EDDBD1", "#F8F5F2",
                  "#DCE3D6", "#B3C4AE", "#7C9A83"],
    ),
    # ------------------------------------------------------------------
    # D. BrBG (ColorBrewer brown <-> blue-green, 11 classes).  A two-family
    #    ramp: every role is taken from an END of the ramp so that two
    #    colours in one panel are always far apart in hue and lightness
    #    (never two neighbouring tints).  Groups use the mid-dark pair
    #    (deep teal vs ochre); CAC/ACC use the two darkest ends (near-black
    #    teal vs dark brown); heat maps use the full 11-class diverging ramp.
    #    Task colours stay outside the ramp: they encode a third axis and
    #    must not be read as CAC/ACC.
    # ------------------------------------------------------------------
    "brbg": dict(
        super="#01665e", unsup="#bf812d", cac="#003c30", acc="#8c510a",
        ref="#4A5568", ink="#1F1F1F", mute="#6F6F6F", grey="#8A8A8A",
        grid="#E8E6E1", cell_text="auto",
        # Tasks are taken from the SAME BrBG card (reuse across roles is fine:
        # groups and task marks never share a panel).  The three positions are
        # chosen for mutual separation: deep teal, ochre, espresso - hue and
        # lightness both differ, so no two sit next to each other on the ramp.
        task=("#01665e", "#bf812d", "#543005"),
        tints=("#DFEDE9", "#F3E7D4", "#E2DCD6"),
        factor=("#003c30", "#80cdc1", "#8c510a", "#dfc27d",
                "#01665e", "#c7eae5", "#543005", "#D9D6CF"),
        cmap_cac=["#f5f5f5", "#c7eae5", "#80cdc1", "#35978f",
                  "#01665e", "#003c30"],
        cmap_div=["#543005", "#8c510a", "#bf812d", "#dfc27d", "#f6e8c3",
                  "#f5f5f5", "#c7eae5", "#80cdc1", "#35978f", "#01665e",
                  "#003c30"],
    ),
}

DEFAULT = "brbg"


def scheme(name: str | None = None) -> dict:
    return SCHEMES.get(name or DEFAULT, SCHEMES[DEFAULT])


def build_cmap(hexes, name: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(name, list(hexes), N=256)


def luminance(hex_colour: str) -> float:
    """Relative luminance (WCAG) of '#RRGGBB'; used to pick label ink."""
    h = hex_colour.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
           for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def ramp_points(hexes, n=7):
    """n colours sampled at equal spacing along a ramp (both ends included)."""
    cm = build_cmap(hexes, "interp")
    out = []
    for k in range(n):
        r, g, b, _ = cm(k / float(n - 1))
        out.append("#%02X%02X%02X" % (round(r * 255), round(g * 255),
                                      round(b * 255)))
    return out


# BrBG variance factors: both darkest ends plus five equally spaced interior
# points (interpolated, the card has no exact stops for them).  The eight
# factors then READ in the order 1-5-2-6-3-7-4-grey so that neighbouring
# stacked segments always jump between the two halves of the ramp instead of
# stepping through neighbouring tints.
# Position 1 is the DARK TEAL end and position 7 the DARK BROWN end, so the
# ramp is sampled on the reversed stop list.  Index order 1-5-2-6-3-7-4 keeps
# neighbouring stacked segments on opposite halves of the ramp.
_p = ramp_points(list(reversed(SCHEMES["brbg"]["cmap_div"])), 7)
SCHEMES["brbg"]["factor"] = (_p[0], _p[4], _p[1], _p[5],
                             _p[2], _p[6], _p[3], "#BFB9AE")
