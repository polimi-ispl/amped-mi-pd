"""
Perturbation grid of the robustness analysis: the single source of truth shared by
    - run_perturbations.sh          (lists what to run:  python -m src.perturbation_grid)
    - 2__analyze_space.py           (names the output files of a run)
    - 6__analyze_perturbations.py   (finds the outputs, orders and labels them in the figures)

Dependency-free on purpose (no torch / audio libraries), so the analysis can run anywhere.
"""

import argparse

# Parameters are key=value strings, exactly as passed to --perturbation_params.
# Within a family the settings go from the most to the least severe, which is the order used in the figures.
PERTURBATION_GRID = {
    "aac":           [[f"bitrate={b}"] for b in ("16k", "32k", "64k", "128k")],
    "mp3":           [[f"bitrate={b}"] for b in ("16k", "32k", "64k", "128k")],
    "opus":          [[f"bitrate={b}"] for b in ("16k", "32k", "64k", "128k")],
    "white-noise":   [[f"snr-db={s}"] for s in (5, 10, 20)],
    "colored-noise": [[f"color={c}", f"snr-db={s}"] for c in ("brown", "pink") for s in (5, 10, 20)],
    "bandpass":      [["lowcut=700", "highcut=2800", "order=5"],
                      ["lowcut=500", "highcut=3000", "order=5"],
                      ["lowcut=300", "highcut=3400", "order=5"]],
    # Not part of the paper's grid. Cutoffs must lie below the Nyquist frequency (8 kHz at 16 kHz sampling).
    "lowpass":       [["cutoff=3400", "order=5"]],
    "highpass":      [[f"cutoff={c}", "order=5"] for c in (100, 300, 1000)],
}

CODEC_NAMES = {"mp3": "MP3", "aac": "AAC", "opus": "Opus"}

# Families run by default (the conditions of the paper); the others are opt-in.
DEFAULT_FAMILIES = ["aac", "mp3", "opus", "white-noise", "colored-noise", "bandpass"]


# ---------------------------------- Tags ---------------------------------- #

def params_to_dict(params):
    return {key: value for item in params for key, value in [item.split("=")]}


def params_to_str(params_dict):
    return "&".join(f"{key}={value}" for key, value in params_dict.items())


def perturbation_tag(perturbation, params):
    """'none', or e.g. 'white-noise_snr-db=10': the suffix of every output file of a run."""
    if perturbation == "none":
        return "none"
    return f"{perturbation}_{params_to_str(params_to_dict(params))}"


def grid_tags(families=None):
    """Tags of the given families (default: the paper's), in plotting order. 'none' (clean) is not included."""
    families = DEFAULT_FAMILIES if families is None else families
    return [perturbation_tag(name, params) for name in families for params in PERTURBATION_GRID[name]]


# The three strengths of each family used in the paper, from weak to strong (the 128k bitrate is not used).
PERTURBATION_FAMILIES = {
    "MP3 compression":      [perturbation_tag("mp3", [f"bitrate={b}"]) for b in ("64k", "32k", "16k")],
    "AAC compression":      [perturbation_tag("aac", [f"bitrate={b}"]) for b in ("64k", "32k", "16k")],
    "Opus compression":     [perturbation_tag("opus", [f"bitrate={b}"]) for b in ("64k", "32k", "16k")],
    "Additive white noise": [perturbation_tag("white-noise", [f"snr-db={s}"]) for s in (20, 10, 5)],
    "Additive pink noise":  [perturbation_tag("colored-noise", ["color=pink", f"snr-db={s}"]) for s in (20, 10, 5)],
    "Additive brown noise": [perturbation_tag("colored-noise", ["color=brown", f"snr-db={s}"]) for s in (20, 10, 5)],
    "Bandpass filtering":   [perturbation_tag("bandpass", [f"lowcut={lo}", f"highcut={hi}", "order=5"])
                             for lo, hi in ((300, 3400), (500, 3000), (700, 2800))],
}
STRENGTHS = ("Weak", "Medium", "Strong")


def sort_tags(tags):
    """Known tags in grid order, then any other tag alphabetically."""
    order = {t: i for i, t in enumerate(grid_tags(list(PERTURBATION_GRID)))}
    return sorted(tags, key=lambda t: (order.get(t, len(order)), t))


# ---------------------------------- Labels ---------------------------------- #

def perturbation_label(tag):
    """Display label for figures, e.g. 'mp3_bitrate=32k' -> 'MP3\\nBitrate: 32k'."""
    if tag == "none":
        return "Clean"
    name, params = tag.split("_", 1)
    p = params_to_dict(params.split("&"))

    if name in CODEC_NAMES:
        return f"{CODEC_NAMES[name]}\nBitrate: {p['bitrate']}"
    if name == "white-noise":
        return f"Add. White Noise\n SNR {p['snr-db']}dB"
    if name == "colored-noise":
        return f"Add. {p['color'].capitalize()} Noise\n SNR {p['snr-db']}dB"
    if name == "bandpass":
        return f"Bandpass\n[{p['lowcut']},{p['highcut']}] Hz"
    if name in ("lowpass", "highpass"):
        return f"{name.capitalize()}\n{p['cutoff']} Hz"
    return tag


# ---------------------------------- CLI ---------------------------------- #

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="List the perturbation runs, one per line: '<perturbation> <key=value> ...'")
    parser.add_argument("--families", nargs="+", default=["none"] + DEFAULT_FAMILIES,
                        choices=["none"] + list(PERTURBATION_GRID),
                        help="'none' is the clean baseline")
    args = parser.parse_args()

    for family in args.families:
        if family == "none":
            print("none")
            continue
        for params in PERTURBATION_GRID[family]:
            print(family, *params)
