// What the headset shows. Pure functions: viewer.js uses them in the page, and
// tests/test_quest_view_mode.py loads this file through node.
//
// User 10.04: once the Quest is connected the wearer sees the Quest's own front view
// (passthrough); the head camera picture covers the view only from the neck start on.
"use strict";

// Passthrough (immersive-ar) first; a browser without it gets the old VR screen.
const SESSION_MODES = ["immersive-ar", "immersive-vr"];

// One XR frame: draw the head camera screen, and the clear colour behind it.
// Transparent clear in immersive-ar = the room through the Quest cameras.
// view (server): "passthrough" (10.12 user: watch the robot directly, the camera is only
// recorded), "camera" (the head camera picture covers the view once it has frames) or "pip"
// (11.02 user: the room for depth, the head camera as a small window, head-locked bottom right).
// mirror (11.03 user): the running neck pans mirrored for an operator facing the robot; the
// picture is then shown flipped left-right so it turns and sits like the room. Display only:
// the recorder takes the raw frames.
function frameLook(mode, hasImage, view = "camera", mirror = false) {
  const camera = (hasImage && view === "camera") || mode !== "immersive-ar";
  const pip = !camera && hasImage && view === "pip";
  return { camera, pip, flipX: mirror === true, clear: camera ? [0.02, 0.03, 0.05, 1.0] : [0.0, 0.0, 0.0, 0.0] };
}

if (typeof module !== "undefined") module.exports = { SESSION_MODES, frameLook };
