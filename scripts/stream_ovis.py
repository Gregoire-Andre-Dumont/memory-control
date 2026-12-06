"""Fetch OVIS's training frames and store each video as H.264, the way stream_videos.py stores MOSEv2.

The official site (songbai.site/ovis) is offline, so the frames come from the Hugging Face copy
QuanzhuNiu/OVIS_RGBD: the original frames as 4-channel PNGs with a monocular depth map in the fourth
channel. The depth channel is dropped; the RGB is piped to ffmpeg with stream_videos.py's settings.

Usage: stream_ovis.py <annotations_train.json> <out dir> [video workers]"""

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

BASE = "https://huggingface.co/datasets/QuanzhuNiu/OVIS_RGBD/resolve/main/train/"
FPS = "5"
annotations, OUT = sys.argv[1], sys.argv[2]
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 6
SCRATCH = os.environ.get("OVIS_SCRATCH")     # encode on a local disk, then move the finished video to <out dir>


PACE = 300.0 / 2900          # the host allows 3,000 files per 5 minutes; stay just under it, evenly
_slot, _slot_lock = [0.0], threading.Lock()


def wait_for_slot():
    """Space the requests evenly: bursting to the limit gets every thread refused for the rest of the window."""

    with _slot_lock:
        _slot[0] = max(_slot[0] + PACE, time.time())
        pause = _slot[0] - time.time()
    if pause > 0:
        time.sleep(pause)


def fetch(name):
    """One frame as BGR; retried with a growing pause."""

    for attempt in range(12):
        wait_for_slot()
        try:
            with urllib.request.urlopen(BASE + name, timeout=60) as response:
                image = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise IOError("undecodable " + name)
            return np.ascontiguousarray(image[..., :3])
        except Exception as error:      # refused, reset, or cut short mid-file (http.client.IncompleteRead)
            time.sleep(min(60, 2 ** attempt))
    raise IOError("gave up on " + name)


def encode(video):
    name = video["file_names"][0].split("/")[0]
    directory = os.path.join(OUT, name)
    if os.path.isfile(os.path.join(directory, "sequence")):
        return name, 0
    os.makedirs(directory, exist_ok=True)
    part = os.path.join(SCRATCH or directory, name + ".part.mp4")
    process = None
    with ThreadPoolExecutor(8) as pool:
        for frame in pool.map(fetch, video["file_names"]):
            if process is None:
                height, width = frame.shape[:2]
                process = subprocess.Popen(
                    ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-framerate", FPS, "-f", "rawvideo", "-pix_fmt", "bgr24",
                     "-s", f"{width}x{height}", "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "faster",
                     "-crf", "20", "-pix_fmt", "yuv420p", "-g", "60", "-movflags", "+faststart", part], stdin=subprocess.PIPE)
            process.stdin.write(frame.tobytes())
    process.stdin.close()
    if process.wait() != 0:
        raise IOError("ffmpeg failed on " + name)
    shutil.move(part, os.path.join(directory, "color.mp4"))
    with open(os.path.join(directory, "sequence"), "w") as handle:
        handle.write("name=%s\nvideo=color.mp4\nframes=%d\nwidth=%d\nheight=%d\nfps=%s\ncrf=20\n" % (name, len(video["file_names"]), width, height, FPS))
    return name, len(video["file_names"])


videos = json.load(open(annotations))["videos"]
os.makedirs(OUT, exist_ok=True)
if SCRATCH:
    os.makedirs(SCRATCH, exist_ok=True)
done = frames = 0
start = time.time()
with ThreadPoolExecutor(WORKERS) as pool:
    for name, count in pool.map(encode, videos):
        done += 1
        frames += count
        if done % 10 == 0 or done == len(videos):
            print(f"{done}/{len(videos)} videos, {frames} frames fetched, {time.time() - start:.0f}s", flush=True)
