#!/usr/bin/env python3
"""Raw RGB frames on stdin -> h264 mp4 (lerobot venv has PyAV; the Isaac Lab 3 venv has no video writer).

    <rgb24 bytes, W*H*3 per frame> | python mp4_pipe.py out.mp4 W H FPS
"""
import sys

import av
import numpy as np

out, W, H, fps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
n = W * H * 3
with av.open(out, "w") as c:
    s = c.add_stream("libx264", rate=fps)
    s.width, s.height, s.pix_fmt = W, H, "yuv420p"
    while len(buf := sys.stdin.buffer.read(n)) == n:
        for p in s.encode(av.VideoFrame.from_ndarray(np.frombuffer(buf, np.uint8).reshape(H, W, 3), format="rgb24")):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
