#!/usr/bin/env bash
# Master any audio track added to a Lash Destination video: crisp, balanced, social-ready.
# Usage:
#   tools/master_audio.sh in_audio out.wav [duration_seconds]        # master a track
#   tools/master_audio.sh --video in.mp4 in_audio out.mp4            # master a track and put it on a video (video copied untouched)
set -euo pipefail
chain(){ # $1 = duration
  local d=$1 fo; fo=$(python3 -c "print(max(0,$d-1.2))")
  echo "aformat=sample_fmts=fltp:sample_rates=48000,volume=-4dB,adeclip,afftdn=nf=-42:nr=8,highpass=f=40,equalizer=f=110:t=q:w=0.9:g=2.5,equalizer=f=320:t=q:w=1.2:g=-2,equalizer=f=650:t=q:w=1:g=-3,equalizer=f=3200:t=q:w=1:g=2.5,highshelf=f=7000:g=4,aexciter=amount=1.2:drive=6:blend=0:freq=6500:ceil=16000,acompressor=threshold=-18dB:ratio=2.5:attack=15:release=180:makeup=2,atrim=0:$d,aformat=channel_layouts=stereo,loudnorm=I=-14:TP=-1.5:LRA=7,afade=t=out:st=$fo:d=1.2"
}
if [[ "${1:-}" == "--video" ]]; then
  v=$2; a=$3; out=$4
  d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$v")
  ffmpeg -v error -y -i "$v" -i "$a" -map 0:v -map 1:a -af "$(chain "$d")" -c:v copy -c:a aac -b:a 256k -ar 48000 -t "$d" -movflags +faststart "$out"
else
  a=$1; out=$2; d=${3:-$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$a")}
  ffmpeg -v error -y -i "$a" -af "$(chain "$d")" -ar 48000 -c:a pcm_s16le "$out"
fi
ffmpeg -hide_banner -i "$out" -af ebur128 -f null - 2>&1 | grep -E "^\s+I:" | tail -1
