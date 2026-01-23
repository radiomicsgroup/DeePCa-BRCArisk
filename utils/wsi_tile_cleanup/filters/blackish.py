import numpy as np


def blackish_percent(bands, threshold=(30, 30, 30)):
    r, g, b = bands

    t = threshold
    mask = (r < t[0]) & (g < t[1]) & (b < t[2])

    percentage = mask.mean()
    # percentage = mask.avg() / 255.0
    # percentage = np.round(percentage, decimals=5) if percentage > 0 else 0

    return percentage
