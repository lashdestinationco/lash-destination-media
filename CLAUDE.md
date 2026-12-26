# Lash Destination media: standing rules

## Audio
Every time an audio track is added to or replaced on any video, master it with `tools/master_audio.sh` before saving the video:
- `tools/master_audio.sh --video in.mp4 track.m4a out.mp4` puts the mastered track on the video (video stream copied untouched, audio trimmed to the video length with a 1.2 s fade-out).
- `tools/master_audio.sh track.m4a out.wav 15` masters a track to a set length for use in a longer ffmpeg build.

The chain repairs clipping, removes light hiss, trims mud (300 to 700 Hz), adds warmth (110 Hz), presence (3.2 kHz) and air (7 kHz shelf and exciter), compresses gently, and levels to -14 LUFS with -1.5 dB true peak. Music must never overpower a voice.

## Model photos and videos: magazine retouch
Every photo or video of a model goes through `tools/mag_retouch.py` before it is saved:
- `tools/mag_retouch.py photo in.jpg out.jpg` for a bare photo, before it goes into a post template (skin smoothing that keeps texture, S-curve contrast, highlight glow, lash and eye clarity, soft vignette).
- `tools/mag_retouch.py post in.jpg out.jpg` for a finished post that already has text on it (skin-only retouch, text and brand colours untouched).
- `tools/mag_retouch.py video in.mp4 out.mp4` for a reel (skin-only retouch on every frame, audio copied as is).

## After any edit
Update the calendar, the media file in `media/`, and `posting_brief_dec23_jan3.md` (add the item to "Updated items" and bump "Latest update"), so it is replaced on every platform and never posted twice.
