#!/usr/bin/env python3
"""Magazine-quality retouch for Lash Destination model photos and videos.

  mag_retouch.py photo in.jpg out.jpg      full retouch for a bare photo (no text on it)
  mag_retouch.py post  in.jpg out.jpg      finished post with text: skin-only retouch,
                                           brand colours and text left untouched
  mag_retouch.py video in.mp4 out.mp4      skin-only retouch on every frame; audio copied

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


def retouch(u8, full):
    w = u8.shape[1]; sc = w / 2500.0
    im = u8.astype(np.float32) / 255
    sk = skin_mask(u8)[..., None]
    d = max(5, int(9 * sc)) | 1
    bil = cv2.bilateralFilter(u8, d, 26, 9 * sc + 2)
    bil = cv2.bilateralFilter(bil, d, 20, 7 * sc + 2).astype(np.float32) / 255
    fine = im - cv2.GaussianBlur(im, (0, 0), max(0.8, 1.2 * sc))
    x = im * (1 - 0.55 * sk) + (bil + fine * 0.6) * (0.55 * sk)
    if full:
        x = np.clip(x + (x - 0.5) * 0.12 - 0.4 * (x - 0.5) ** 3, 0, 1)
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
