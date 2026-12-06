"""Local fabric evidence for the purple birthday outfit."""
import cv2
import numpy as np


SIZE = 64
X, Y = np.meshgrid((np.arange(SIZE) + .5) / SIZE, (np.arange(SIZE) + .5) / SIZE)
BANDS = ((.20, .45), (.32, .56), (.44, .68), (.55, .81), (.65, .93), (.30, .85))
REGIONS = np.stack([((Y >= top) & (Y < bottom)) * np.exp(-.5 * ((X - .5) / width) ** 2)
                    for top, bottom in BANDS for width in (.18, .31)]).astype("f4").reshape(12, -1)
TOTALS = REGIONS.sum(axis=1, keepdims=True)


def describe(crop):
    image = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    hue, saturation, value = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype("f4").transpose(2, 0, 1)
    saturation /= 255
    value /= 255
    chroma = np.clip((saturation - .12) / .30, 0, 1)
    cues = []
    for center in np.arange(0, 180, 10):
        distance = (hue - center + 90) % 180 - 90
        weight = np.exp(-.5 * (distance / 7.5) ** 2) * chroma
        for light in (.24, .52, .78):
            cues.append(weight * np.clip(1 - abs(value - light) / .28, 0, 1))
    neutral = np.clip((.33 - saturation) / .24, 0, 1)
    for light in (.12, .32, .55, .75, .92):
        cues.append(neutral * np.clip(1 - abs(value - light) / .19, 0, 1))
    dark = cv2.blur((value < .42).astype("f4"), (7, 7))
    gold = np.exp(-.5 * ((hue - 18.) / 9.) ** 2) * np.clip((saturation - .27) / .28, 0, 1)
    gold *= np.clip((value - .25) / .35, 0, 1)
    saturated = np.clip((saturation - .14) / .40, 0, 1)
    violet = np.exp(-.5 * ((hue - 138.) / 12.) ** 2) * saturated
    indigo = np.exp(-.5 * ((hue - 118.) / 9.) ** 2) * saturated
    cues.extend((gold * dark, violet, violet * dark, indigo, indigo * dark))
    return ((REGIONS @ np.stack(cues).reshape(len(cues), -1).T) / TOTALS).ravel()
