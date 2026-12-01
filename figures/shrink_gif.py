"""Shrink a GIF: merge identical consecutive frames, keep every k-th frame
(durations summed so total play time is unchanged), resize, re-quantise.

    python figures/shrink_gif.py SRC DST K WIDTH COLOURS

The README GIFs were made with
    python figures/shrink_gif.py match_walk.gif figures/match_00_00036.gif 2 640 224
    python figures/shrink_gif.py ant_walk.gif figures/rim_walk_00_00036.gif 3 640 224
"""
import sys, os
import numpy as np
from PIL import Image, ImageSequence
src, dst, k, W, ncol = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
im = Image.open(src)
fr, du = [], []
for f in ImageSequence.Iterator(im):
    a = np.asarray(f.convert("RGB"))
    d = f.info.get("duration", 80)
    if fr and np.array_equal(a, fr[-1]):
        du[-1] += d
    else:
        fr.append(a); du.append(d)
n0 = len(fr)
# subsample, keep last frame, sum durations
keep, kd = [], []
for i in range(len(fr)):
    if i % k == 0 or i == len(fr) - 1:
        keep.append(fr[i]); kd.append(du[i])
    else:
        kd[-1] += du[i]
w, h = keep[0].shape[1], keep[0].shape[0]
H = round(h * W / w)
out = []
for a in keep:
    img = Image.fromarray(a).resize((W, H), Image.LANCZOS)
    out.append(img.quantize(colors=ncol, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
out[0].save(dst, save_all=True, append_images=out[1:], duration=kd, loop=0, optimize=True, disposal=1)
print(os.path.basename(dst), f"{n0} distinct of {im.n_frames} -> {len(out)} frames, {W}x{H}, "
      f"{sum(kd)/1000:.1f}s (src {im.n_frames*80/1000:.1f}s), {os.path.getsize(dst)/1e6:.2f} MB")
