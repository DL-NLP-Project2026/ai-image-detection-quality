"""Image degradations for the AI-generated image detection project (Table 1 of the proposal).

All functions take uint8 arrays of shape (N, H, W, 3) and return uint8 arrays of the same shape.
"""
import io, math
import numpy as np
from PIL import Image

JPEG_QUALITIES = [90, 70, 50, 30]
BLUR_SIGMAS = [0.5, 1.0, 1.5]
NOISE_SIGMAS = [0.01, 0.03, 0.05]
RES_SIZES = [24, 16, 8]
MEDIUM = {"jpeg": 50, "blur": 1.0, "noise": 0.03, "res": 16}

LEVELS = {"jpeg": JPEG_QUALITIES, "blur": BLUR_SIGMAS, "noise": NOISE_SIGMAS, "res": RES_SIZES}

def name_of(kind, level):
    return {"jpeg": f"jpeg_q{level}", "blur": f"blur_s{level}",
            "noise": f"noise_s{level}", "res": f"res_{level}"}[kind]

PARSE = {name_of(k, l): (k, l) for k in LEVELS for l in LEVELS[k]}
ALL_CONDITIONS = ["clean"] + list(PARSE.keys())
MEDIUM_CONDITIONS = ["clean"] + [name_of(k, l) for k, l in MEDIUM.items()]


def jpeg(X, quality):
    """Save as JPEG at the given quality and reload (Pillow defaults: 4:2:0 subsampling, no optimization)."""
    out = np.empty_like(X)
    for i in range(len(X)):
        buf = io.BytesIO()
        Image.fromarray(X[i]).save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        out[i] = np.array(Image.open(buf).convert("RGB"))
    return out


def gaussian_kernel_1d(sigma):
    k = 2 * math.ceil(3 * sigma) + 1                      # kernel size = 2*ceil(3*sigma)+1
    x = np.linspace(-(k - 1) / 2, (k - 1) / 2, k)
    w = np.exp(-0.5 * (x / sigma) ** 2)
    return (w / w.sum()).astype(np.float32)


def blur(X, sigma):
    """Gaussian blur with reflect padding (same kernel and padding as torchvision's GaussianBlur)."""
    k1 = gaussian_kernel_1d(sigma)
    r = len(k1) // 2
    H, W = X.shape[1], X.shape[2]
    P = np.pad(X.astype(np.float32), ((0, 0), (r, r), (r, r), (0, 0)), mode="reflect")
    tmp = sum(k1[j] * P[:, :, j:j + W, :] for j in range(len(k1)))        # horizontal pass
    out = sum(k1[j] * tmp[:, j:j + H, :, :] for j in range(len(k1)))      # vertical pass
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _noise_one(img, sigma, rng):
    x = img.astype(np.float32) / 255.0                                    # pixel range 0-1
    x = x + rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return np.rint(np.clip(x, 0.0, 1.0) * 255.0).astype(np.uint8)


def noise(X, sigma, seed_base=42, ids=None):
    """Gaussian noise. Image i uses its own generator seeded with seed_base + ids[i], so results are reproducible."""
    if ids is None:
        ids = np.arange(len(X))
    out = np.empty_like(X)
    for i in range(len(X)):
        out[i] = _noise_one(X[i], sigma, np.random.default_rng(int(seed_base) + int(ids[i])))
    return out


def resolution(X, size):
    """Bicubic downscale to size x size, then bicubic upscale back to the original size."""
    h, w = X.shape[1], X.shape[2]
    out = np.empty_like(X)
    for i in range(len(X)):
        im = Image.fromarray(X[i]).resize((size, size), Image.Resampling.BICUBIC)
        out[i] = np.array(im.resize((w, h), Image.Resampling.BICUBIC))
    return out


def apply(X, name, seed_base=42, ids=None):
    if name == "clean":
        return X.copy()
    kind, level = PARSE[name]
    if kind == "jpeg":
        return jpeg(X, level)
    if kind == "blur":
        return blur(X, level)
    if kind == "noise":
        return noise(X, level, seed_base=seed_base, ids=ids)
    return resolution(X, level)


def random_degrade(img, rng, p=0.5):
    """For mixed-quality training: with probability p, apply one random degradation to a single HxWx3 image.
    The type is chosen uniformly (4 types), then the level uniformly. Real and fake images use the same rule."""
    if rng.random() >= p:
        return img
    kind = list(LEVELS)[int(rng.integers(len(LEVELS)))]
    level = LEVELS[kind][int(rng.integers(len(LEVELS[kind])))]
    if kind == "noise":
        return _noise_one(img, level, rng)
    return apply(img[None], name_of(kind, level))[0]
