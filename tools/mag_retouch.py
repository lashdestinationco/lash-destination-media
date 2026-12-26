#!/usr/bin/env python3
"""Magazine-quality retouch for Lash Destination model photos and videos.

  mag_retouch.py photo in.jpg out.jpg      full retouch for a bare photo (no text on it)
  mag_retouch.py post  in.jpg out.jpg      finished post with text: skin-only retouch,
                                           brand colours and text left untouched
  mag_retouch.py video in.mp4 out.mp4      skin-only retouch on every frame; audio copied

Every mode first removes small blemishes and evens out blotchy discoloration on the skin.
Full retouch: skin smoothing that keeps pore texture (frequency separation),
gentle S-curve contrast, highlight glow, lash and eye clarity, soft vignette.
Skin-only retouch: the smoothing, glow and lash clarity, applied only where the
mask finds skin, so graphics, text and the pink backgrounds stay as they are.
"""
import subprocess, sys, json
import numpy as np, cv2


def skin_mask(u8):
    ycc = cv2.cvtColor(u8, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(u8, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((ycc[..., 1] > 133) & (ycc[..., 1] < 180) & (ycc[..., 2] > 77) & (ycc[..., 2] < 130)
         & ((h < 25) | (h > 172)) & (s > 30) & (s < 200) & (v > 40))
    m = m.astype(np.float32)
    k = max(3, u8.shape[1] // 160)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return cv2.GaussianBlur(m, (0, 0), u8.shape[1] / 300)


def clean_skin(u8, sk):
    """Remove small blemishes and even out blotchy discoloration, inside skin only."""
    w = u8.shape[1]
    lab = cv2.cvtColor(u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0]
    # blemishes: small round spots darker than their surroundings, well inside the skin
    k = max(5, int(w / 90)) | 1
    med = cv2.medianBlur(u8, k)
    Lm = cv2.cvtColor(med, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    d = Lm - L
    cand = ((d > 7) & (d < 45) & (sk > 0.9)).astype(np.uint8)
    n, lab_i, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    spots = np.zeros_like(cand); amax = (w / 70) ** 2
    for i in range(1, n):
        x, y, ww, hh, a = st[i]
        if 2 <= a <= amax and max(ww, hh) <= 2.2 * min(ww, hh) and a >= 0.45 * ww * hh:
            spots[lab_i == i] = 255
    if spots.any():
        spots = cv2.dilate(spots, np.ones((3, 3), np.uint8), iterations=2)
        u8 = cv2.inpaint(u8, spots, max(3, w // 400), cv2.INPAINT_TELEA)
        lab = cv2.cvtColor(u8, cv2.COLOR_BGR2LAB).astype(np.float32)
    # discoloration: pull mid-scale colour/brightness blotches toward the local skin tone,
    # leaving big deviations (lips, brows, contour) alone
    base_s, mid_s = w / 40.0, w / 260.0
    for c, amt in ((0, 0.12), (1, 0.5), (2, 0.5)):
        ch = lab[..., c]
        dev = cv2.GaussianBlur(ch, (0, 0), mid_s) - cv2.GaussianBlur(ch, (0, 0), base_s)
        keep = np.clip(1 - (np.abs(dev) - 6) / 6, 0, 1)
        lab[..., c] = ch - dev * amt * keep * sk
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def retouch(u8, full):
    w = u8.shape[1]; sc = w / 2500.0
    sk0 = skin_mask(u8)
    u8 = clean_skin(u8, sk0)
    im = u8.astype(np.float32) / 255
    sk = sk0[..., None]
    # frequency separation: remove the bump-sized band (blemish texture, uneven patches),
    # keep the fine pores and the large shading that gives the face its shape
    hi = cv2.GaussianBlur(im, (0, 0), max(0.7, w / 1600.0))
    lo = cv2.GaussianBlur(im, (0, 0), w / 160.0)
    mid = hi - lo
    gx = cv2.Sobel(cv2.cvtColor(lo, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(cv2.cvtColor(lo, cv2.COLOR_BGR2GRAY), cv2.CV_32F, 0, 1)
    edge = np.clip(1 - np.sqrt(gx ** 2 + gy ** 2) * (w / 60.0), 0, 1)[..., None]
    lomid = cv2.GaussianBlur(im, (0, 0), w / 700.0) - lo
    x = im - (mid - lomid * 0.5) * 0.85 * sk * edge
    if full:
        # contrast on brightness only, so skin colour doesn't shift
        lab = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_BGR2LAB)
        l = lab[..., 0] / 100.0
        l = np.clip(l + (l - 0.5) * 0.10 - 0.35 * (l - 0.5) ** 3, 0, 1)
        lab[..., 0] = l * 100
        x = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    lum = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_BGR2GRAY)
    hl = np.clip((lum - 0.5) / 0.4, 0, 1)[..., None]
    glow = cv2.GaussianBlur(x * hl, (0, 0), 22 * sc + 2)
    g = 0.18 if full else 0.14 * sk
    x = 1 - (1 - x) * (1 - glow * g)
    det = x - cv2.GaussianBlur(x, (0, 0), max(0.8, 1.6 * sc))
    if full:
        x = x + det * (1.1 - 0.6 * sk)
        h, ww = x.shape[:2]; Y, X = np.ogrid[:h, :ww]
        dd = np.sqrt(((X - ww * 0.55) / (ww * 0.7)) ** 2 + ((Y - h * 0.45) / (h * 0.8)) ** 2)
        x = x * (1 - 0.18 * np.clip(dd - 0.55, 0, 1))[..., None]
    else:
        # lash/eye clarity only next to skin (eyes sit inside the face mask)
        near = cv2.GaussianBlur(cv2.dilate(sk[..., 0], np.ones((15, 15), np.uint8)), (0, 0), 6)[..., None]
        x = x + det * 0.7 * near * (1 - sk)
    return (np.clip(x, 0, 1) * 255).astype(np.uint8)


def video(src, dst):
    info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                                               'stream=width,height,r_frame_rate', '-of', 'json', src]))['streams'][0]
    W, H, fps = info['width'], info['height'], info['r_frame_rate']
    has_a = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index',
                            '-of', 'csv=p=0', src], capture_output=True, text=True).stdout.strip() != ''
    dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE)
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}', '-r', fps, '-i', '-']
    if has_a: cmd += ['-i', src, '-map', '0:v', '-map', '1:a', '-c:a', 'copy']
    cmd += ['-c:v', 'libx264', '-crf', '17', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', dst]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = W * H * 3
    while True:
        b = dec.stdout.read(n)
        if len(b) < n: break
        enc.stdin.write(retouch(np.frombuffer(b, np.uint8).reshape(H, W, 3).copy(), False).tobytes())
    enc.stdin.close(); enc.wait(); dec.wait()


if __name__ == '__main__':
    mode, src, dst = sys.argv[1:4]
    if mode == 'video':
        video(src, dst)
    else:
        u8 = cv2.imread(src)
        cv2.imwrite(dst, retouch(u8, mode == 'photo'), [cv2.IMWRITE_JPEG_QUALITY, 95])
