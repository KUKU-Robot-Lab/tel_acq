// motion_acq head view: head camera head-locked in the Quest, poses back to the PC.
// Websocket /ws: binary = latest JPEG of the head camera, text = {"type":"status",...};
// we send {"type":"pose", dt, hmd, left, right} every XR frame (see quest_view/convert.py).
"use strict";

const statusEl = document.getElementById("status");
const enterBtn = document.getElementById("enter");
const preview = document.getElementById("preview");
const previewCtx = preview.getContext("2d");

let ws = null;
let latestImage = null; // ImageBitmap
let imageSeq = 0;
let headStatus = null;
let headAge = null;
let frontStatus = null;  // the robot's front kept by the server (10.11)
let viewMode = "passthrough";  // the server's headset view (10.12)

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { statusEl.textContent = "서버 연결됨"; };
  ws.onclose = () => { statusEl.textContent = "서버 연결 끊김, 다시 연결 중..."; setTimeout(connect, 1000); };
  ws.onmessage = async (ev) => {
    if (typeof ev.data === "string") {
      const msg = JSON.parse(ev.data);
      if (msg.type === "status") {
        headStatus = msg.head; headAge = msg.head_age_s; frontStatus = msg.front || null;
        if (msg.view) viewMode = msg.view;
        if ((msg.camera_on === false || viewMode === "passthrough") && latestImage) {  // the camera closed: no stale picture
          latestImage.close(); latestImage = null; imageSeq += 1;
        }
        if (!xrSession) {  // page preview: keep the status visible even without camera frames
          if (!latestImage) { previewCtx.fillStyle = "#000"; previewCtx.fillRect(0, 0, preview.width, preview.height); }
          else previewCtx.drawImage(latestImage, 0, 0, preview.width, preview.height);
          drawStatus(previewCtx, 0, preview.height - 60, preview.width, 60);
        }
      }
      return;
    }
    const bitmap = await createImageBitmap(new Blob([ev.data], { type: "image/jpeg" }));
    if (latestImage) latestImage.close();
    latestImage = bitmap;
    imageSeq += 1;
    if (preview.width !== bitmap.width || preview.height !== bitmap.height) {  // preview follows the camera size
      preview.width = bitmap.width; preview.height = bitmap.height;
    }
    if (!xrSession) { previewCtx.drawImage(bitmap, 0, 0, preview.width, preview.height); drawStatus(previewCtx, 0, preview.height - 60, preview.width, 60); }
  };
}
connect();

// ---- status text: page preview only (11.02 user: no text in the headset, it covered the view) ----
function fmt(v) { return (v === null || v === undefined) ? "-" : (v >= 0 ? "+" : "") + v.toFixed(1); }

function statusLines() {
  const lines = headLines();
  // 10.11: no arm or neck starts before the operator set the robot's front
  if (frontStatus && !frontStatus.set) return ["정면 미설정: 로봇 정면을 보고 콘솔 [정면 맞추기]", lines[1]];
  return lines;
}

function headLines() {
  const h = headStatus;
  if (!h || headAge === null || headAge > 1.0) return ["목을 시작하면 영상이 나온다 (상황판: 목 [시작])", ""];
  const pan = h.meas_pan_deg === null ? null : h.meas_pan_deg - h.home_pan_deg;
  const tilt = h.meas_tilt_deg === null ? null : h.meas_tilt_deg - h.home_tilt_deg;
  const w = h.window_deg || [0, 0, 0, 0];  // pan right, pan left, tilt down, tilt up
  const cam = `카메라 home 대비 pan ${fmt(pan)}° / tilt ${fmt(tilt)}°  (좌 ${w[1]} 우 ${w[0]} · 위 ${w[3]} 아래 ${w[2]})`;
  if (h.locked && h.returning) return ["잠김: home 으로 돌아가는 중", cam];
  if (h.locked) return ["잠김: 보조자가 Space 를 누르면 지금 보는 방향에서 따라갑니다", cam];
  if (h.state === "hold") return ["멈춤: HMD 추적 끊김", cam];
  if (h.state === "idle") return ["기준 잡는 중...", cam];
  return [`따라가는 중   기준 대비 고개 yaw ${fmt(h.rel_yaw_deg)}°  pitch ${fmt(h.rel_pitch_deg)}°`, cam];
}

function drawStatus(ctx, x, y, w, hgt) {
  const lines = statusLines();
  const locked = headStatus && headStatus.locked;
  ctx.fillStyle = "rgba(15, 23, 42, 0.82)";
  ctx.fillRect(x, y, w, hgt);
  ctx.fillStyle = locked ? "#fbbf24" : "#4ade80";
  ctx.font = `${Math.round(hgt * 0.36)}px "Noto Sans KR", system-ui, sans-serif`;
  ctx.fillText(lines[0], x + hgt * 0.2, y + hgt * 0.42);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = `${Math.round(hgt * 0.3)}px "Noto Sans KR", system-ui, sans-serif`;
  ctx.fillText(lines[1], x + hgt * 0.2, y + hgt * 0.85);
}

// ---- WebXR ----
let xrSession = null;
let refSpace = null;
let gl = null;
let program = null;
let quadBuffer = null;
let videoTex = null;
let uploadedSeq = -1;
let lastTime = null;
// 10.11: one id per XR session and per recenter (the reference space moves at both); the server
// drops the robot's front when it changes
let xrSessionId = null;
let xrSessionCause = null;  // 10.12: "start" or "reset", so the PC logs why the front went away
const newSessionId = () => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

// Read-only state for the PC (scripts/quest_usb.sh vr --status over the browser devtools).
window.macqView = { xrSupported: null, xrActive: false, mode: null, posesSent: 0, lastError: null };
let xrMode = null;  // the SESSION_MODES entry that started (view_mode.js)

// The button is enabled whenever WebXR exists: on 10.04 the Quest Browser answered
// isSessionSupported() = false at page load (XR runtime not ready yet) and the button
// stayed disabled. The check only feeds the status now, and is retried.
function checkSupport() {
  if (!navigator.xr) return;
  Promise.all(SESSION_MODES.map((m) => navigator.xr.isSessionSupported(m)))
    .then((oks) => {
      const ok = oks.some(Boolean);
      window.macqView.xrSupported = ok;
      if (!ok) setTimeout(checkSupport, 2000);
    })
    .catch((e) => { window.macqView.lastError = String(e); setTimeout(checkSupport, 2000); });
}
if (navigator.xr) {
  enterBtn.disabled = false;
  checkSupport();
} else {
  statusEl.textContent += " (WebXR 없음: 미리보기만)";
}

// Starts the immersive session. Called by the button (headset) or by the PC through the
// browser devtools with userGesture (scripts/quest_usb.sh vr), so the assistant can do it.
let xrStarting = false;  // a start is in flight: a second tap or the PC must not start another
window.macqStartVr = async function () {
  if (xrSession) return "already";
  if (xrStarting) return "starting";
  if (!navigator.xr) return "no webxr";
  xrStarting = true;
  enterBtn.disabled = true;
  let session = null;
  try {
    // passthrough first; the first mode the browser grants wins
    const refused = [];
    let mode = null;
    for (const m of SESSION_MODES) {
      try {
        session = await navigator.xr.requestSession(m, { optionalFeatures: ["local-floor"] });
        mode = m;
        break;
      } catch (e) { refused.push(`${m}: ${e}`); }
    }
    if (!session) throw new Error(refused.join("; "));
    if (!gl) {  // one GL context for every session
      const canvas = document.createElement("canvas");
      gl = canvas.getContext("webgl", { xrCompatible: true });
      setupGl();
    } else if (gl.makeXRCompatible) {
      await gl.makeXRCompatible();
    }
    await session.updateRenderState({ baseLayer: new XRWebGLLayer(session, gl) });
    let space;
    try { space = await session.requestReferenceSpace("local-floor"); }
    catch (e) { space = await session.requestReferenceSpace("local"); }
    session.addEventListener("end", () => {
      if (xrSession === session) {
        xrSession = null; xrMode = null; xrSessionId = null; window.macqView.xrActive = false; window.macqView.mode = null;
      }
      enterBtn.disabled = false;
    });
    xrSession = session; xrMode = mode; refSpace = space;
    xrSessionId = newSessionId(); xrSessionCause = "start";
    if (typeof space.addEventListener === "function") {  // XRReferenceSpace "reset": a Quest recenter
      space.addEventListener("reset", () => { xrSessionId = newSessionId(); xrSessionCause = "reset"; });
    }
    uploadedSeq = -1;  // new session: upload the current picture again
    window.macqView.mode = mode;
    window.macqView.xrActive = true;
    window.macqView.lastError = null;
    session.requestAnimationFrame(onXRFrame);
    return "started";
  } catch (e) {
    if (session) { try { await session.end(); } catch (_) { /* already ended */ } }
    window.macqView.lastError = String(e);
    statusEl.textContent = `VR 시작 실패: ${e}`;
    enterBtn.disabled = false;
    return `error: ${e}`;
  } finally {
    xrStarting = false;
  }
};

enterBtn.addEventListener("click", () => { window.macqStartVr(); });

function setupGl() {
  const vs = `attribute vec2 a; uniform mat4 m; varying vec2 uv;
    void main() { uv = vec2(a.x * 0.5 + 0.5, 0.5 - a.y * 0.5); gl_Position = m * vec4(a, 0.0, 1.0); }`;
  const fs = `precision mediump float; uniform sampler2D t; varying vec2 uv;
    void main() { gl_FragColor = texture2D(t, uv); }`;
  const compile = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
  program = gl.createProgram();
  gl.attachShader(program, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(program, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(program);
  quadBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  videoTex = makeTexture();
  gl.enable(gl.BLEND);
  // alpha written as-is over the transparent passthrough clear
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
}

function makeTexture() {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
  return t;
}

// column-major 4x4: projection * translate(x, y, z) * scale(sx, sy)
function quadMatrix(proj, x, y, z, sx, sy) {
  const mdl = [sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, 1, 0, x, y, z, 1];
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) {
    let s = 0; for (let k = 0; k < 4; k++) s += proj[k * 4 + r] * mdl[c * 4 + k]; out[c * 4 + r] = s;
  }
  return out;
}

function drawQuad(tex, matrix) {
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, quadBuffer);
  const loc = gl.getAttribLocation(program, "a");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  gl.uniformMatrix4fv(gl.getUniformLocation(program, "m"), false, matrix);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.uniform1i(gl.getUniformLocation(program, "t"), 0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}

function poseOf(xrPose) {
  if (!xrPose) return null;
  const p = xrPose.transform.position, o = xrPose.transform.orientation;
  return { p: [p.x, p.y, p.z], q: [o.x, o.y, o.z, o.w] };
}

function onXRFrame(time, frame) {
  const session = frame.session;
  session.requestAnimationFrame(onXRFrame);
  const viewer = frame.getViewerPose(refSpace);

  // poses back to the PC, every frame
  const msg = { type: "pose", dt: lastTime === null ? 0 : (time - lastTime) / 1000, hmd: viewer ? poseOf(viewer) : null,
                left: null, right: null, session: xrSessionId, session_cause: xrSessionCause };
  lastTime = time;
  for (const src of session.inputSources) {
    if (!src.gripSpace || (src.handedness !== "left" && src.handedness !== "right")) continue;
    const pose = poseOf(frame.getPose(src.gripSpace, refSpace));
    if (!pose) continue;
    if (src.gamepad) {
      pose.buttons = Array.from(src.gamepad.buttons, (b) => b.pressed);
      pose.axes = Array.from(src.gamepad.axes);
    }
    msg[src.handedness] = pose;
  }
  if (ws && ws.readyState === WebSocket.OPEN) { ws.send(JSON.stringify(msg)); window.macqView.posesSent += 1; }

  // head camera head-locked 1.2 m ahead, status strip under it. Without camera frames
  // (neck not started) passthrough: only the status strip over the room.
  if (!viewer) return;
  const look = frameLook(xrMode, latestImage !== null, viewMode, !!(headStatus && headStatus.mirror));
  const layer = session.renderState.baseLayer;
  gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
  gl.clearColor(...look.clear);
  gl.clear(gl.COLOR_BUFFER_BIT);
  if (uploadedSeq !== imageSeq) {
    gl.bindTexture(gl.TEXTURE_2D, videoTex);
    if (latestImage) gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, latestImage);
    else gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
    uploadedSeq = imageSeq;
  }
  for (const view of viewer.views) {
    const vp = layer.getViewport(view);
    gl.viewport(vp.x, vp.y, vp.width, vp.height);
    // the video quad keeps the image aspect (848x480: 0.80 x 0.45 m at 1.2 m)
    const aspect = (latestImage ? latestImage.width / latestImage.height : 4 / 3) * (look.flipX ? -1 : 1);
    if (look.camera) drawQuad(videoTex, quadMatrix(view.projectionMatrix, 0, 0.05, -1.2, 0.45 * aspect, 0.45));
    // pip (11.02 user): the quad spans -1..1, so 0.60 x 0.34 m at 1.2 m (1/7 of the full screen),
    // bottom right (x 0.15..0.75, y -0.37..-0.03)
    else if (look.pip) drawQuad(videoTex, quadMatrix(view.projectionMatrix, 0.45, -0.2, -1.2, 0.17 * aspect, 0.17));
  }
}
