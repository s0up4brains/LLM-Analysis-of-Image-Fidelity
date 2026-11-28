import numpy as np
from skimage.color import rgb2lab

from tools.colourcomapre import load_rgb  

NEUTRAL_BAND = 1.0 


def _direction(value: float, positive: str, negative: str) -> str:
    if value > NEUTRAL_BAND:
        return positive
    if value < -NEUTRAL_BAND:
        return negative
    return "neutral"


def colour_cast_arrays(ref_rgb: np.ndarray, edited_rgb: np.ndarray) -> dict:
    """Signed global colour shift, edited minus reference.

    delta_a: change in mean Lab a*  (+ = towards red/magenta, - = towards green)
    delta_b: change in mean Lab b*  (+ = towards yellow,      - = towards blue)
    rgb_mean_shift: change in mean 0-255 value of each channel.
    """
    ref_lab, ed_lab = rgb2lab(ref_rgb), rgb2lab(edited_rgb)
    da = float(ed_lab[..., 1].mean() - ref_lab[..., 1].mean())
    db = float(ed_lab[..., 2].mean() - ref_lab[..., 2].mean())

    rgb_shift = {
        name: float(edited_rgb[..., i].mean() - ref_rgb[..., i].mean())
        for i, name in enumerate(["red", "green", "blue"])
    }

    return {
        "delta_a": da,
        "delta_b": db,
        "chroma_shift": float(np.hypot(da, db)),
        "red_green": _direction(da, "towards red", "towards green"),
        "yellow_blue": _direction(db, "towards yellow", "towards blue"),
        "rgb_mean_shift": rgb_shift,
    }


def colour_cast_compare(reference_path: str, edited_path: str) -> dict:
    return colour_cast_arrays(load_rgb(reference_path), load_rgb(edited_path))