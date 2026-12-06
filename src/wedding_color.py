"""Color evidence measured on likely garment regions."""
import cv2
import numpy as np


SIZE = 64
X, Y = np.meshgrid((np.arange(SIZE) + .5) / SIZE, (np.arange(SIZE) + .5) / SIZE)
REGIONS = np.stack([((Y > top) & (Y < bottom)) * np.exp(-.5 * ((X - .5) / width) ** 2)
                    for top, bottom, width in ((.29, .49, .17), (.42, .62, .17),
                                               (.53, .75, .20), (.68, .90, .22))])
CENTERS = np.array([-7, 0, 5, 11, 18, 26, 36, 54], np.float32)


def describe(crop):
    image = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype("f4") / 255
    lightness, red, yellow = cv2.cvtColor(image, cv2.COLOR_RGB2Lab).transpose(2, 0, 1)
    # De-emphasize dark hair and warm skin while retaining pale cloth and colored trim.
    cloth = np.clip((lightness - 35) / 30, 0, 1) * np.clip((.64 * red + 12 - yellow) / 11, .05, 1)
    weights = REGIONS * cloth
    totals = weights.sum(axis=(1, 2))
    bins = np.exp(-.5 * ((red[None] - CENTERS[:, None, None]) / 4.8) ** 2)
    bins /= np.maximum(bins.sum(axis=0, keepdims=True), 1.e-6)
    hist = weights.reshape(len(REGIONS), -1) @ bins.reshape(len(CENTERS), -1).T
    hist = np.sqrt(hist / np.maximum(totals[:, None], 1.e-6))
    trim = hist[:, 4:].sum(1)
    neutral = hist[:, :4].mean(1)
    return np.r_[hist.ravel(), trim, np.sort(trim), neutral]
