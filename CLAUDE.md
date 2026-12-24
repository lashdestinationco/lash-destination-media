# Lash Destination media: standing rules

## Audio
Every time an audio track is added to or replaced on any video, master it with `tools/master_audio.sh` before saving the video:
- `tools/master_audio.sh --video in.mp4 track.m4a out.mp4` puts the mastered track on the video (video stream copied untouched, audio trimmed to the video length with a 1.2 s fade-out).
- `tools/master_audio.sh track.m4a out.wav 15` masters a track to a set length for use in a longer ffmpeg build.

The chain repairs clipping, removes light hiss, trims mud (300 to 700 Hz), adds warmth (110 Hz), presence (3.2 kHz) and air (7 kHz shelf and exciter), compresses gently, and levels to -14 LUFS with -1.5 dB true peak. Music must never overpower a voice.

## After any edit
Update the calendar, the media file in `media/`, and `posting_brief_dec23_jan3.md` (add the item to "Updated items" and bump "Latest update"), so it is replaced on every platform and never posted twice.
