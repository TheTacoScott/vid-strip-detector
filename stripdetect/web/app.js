"use strict";

// The video is one side-by-side stream covering the whole diff timeline, fed
// to a <video> segment by segment through Media Source Extensions. Everything
// drawn over and around it follows from the frame currently on screen.

const AHEAD_SECONDS = 20;    // keep this much buffered beyond the playhead
const BEHIND_SECONDS = 30;   // and drop anything older than this
const LEAD_SECONDS = 2;      // jump to a difference this long before it starts
const MIN_SPAN_SECONDS = 2;  // the closest the timeline zooms in

const $ = (id) => document.getElementById(id);
const video = $("video");

let data;                    // timeline.json
let itemStarts;              // timeline frame at which each item begins
let totalFrames;
let source, buffer;
let loaded = new Set();      // segment numbers currently in the buffer
let wake = () => {};         // interrupts the loader's idle wait
let fetching = null;         // {number, abort}

const seconds = (frames) => frames / data.fps;
const clamp = (value, low, high) => Math.min(Math.max(value, low), high);

function timecode(value) {
  const ms = Math.round(value * 1000);
  const part = (n, width = 2) => String(Math.floor(n)).padStart(width, "0");
  return `${part(ms / 3600000)}:${part(ms / 60000 % 60)}:${part(ms / 1000 % 60)}.${part(ms % 1000, 3)}`;
}

/** Index of the last entry of an ascending list that is <= value. */
function lastAtOrBefore(list, value) {
  let low = 0, high = list.length - 1;
  while (low < high) {
    const middle = (low + high + 1) >> 1;
    if (list[middle] <= value) low = middle; else high = middle - 1;
  }
  return low;
}

const plays = (item, side) => item.kind === "common" || item.kind === `only_${side}`;

// ---------------------------------------------------------------- streaming

function segmentAt(time) {
  const frame = clamp(Math.floor(time * data.fps + 0.01), 0, totalFrames - 1);
  return lastAtOrBefore(data.segments.map((s) => s[0]), frame);
}

function updated(action) {
  return new Promise((resolve, reject) => {
    const done = () => { cleanup(); resolve(); };
    const failed = () => { cleanup(); reject(new Error("the browser rejected a segment")); };
    const cleanup = () => {
      buffer.removeEventListener("updateend", done);
      buffer.removeEventListener("error", failed);
    };
    buffer.addEventListener("updateend", done);
    buffer.addEventListener("error", failed);
    try { action(); } catch (error) { cleanup(); reject(error); }
  });
}

function isBuffered(number) {
  const [start, length] = data.segments[number];
  const from = seconds(start) + 0.05, to = seconds(start + length) - 0.05;
  const ranges = video.buffered;
  for (let i = 0; i < ranges.length; i++) {
    if (ranges.start(i) <= from && ranges.end(i) >= to) return true;
  }
  return false;
}

/** The first segment from the playhead onwards that still needs loading. */
function wanted() {
  const time = video.currentTime;
  for (let n = segmentAt(time); n < data.segments.length; n++) {
    if (seconds(data.segments[n][0]) > time + AHEAD_SECONDS) break;
    if (!loaded.has(n) || !isBuffered(n)) return n;
  }
  return null;
}

async function evict(everythingElse = false) {
  const time = video.currentTime;
  const keepFrom = time - (everythingElse ? 2 : BEHIND_SECONDS);
  const keepTo = time + AHEAD_SECONDS + (everythingElse ? 2 : 60);
  for (const [from, to] of [[0, keepFrom], [keepTo, source.duration]]) {
    if (to - from > 0.5) await updated(() => buffer.remove(from, to));
  }
  for (const n of loaded) if (!isBuffered(n)) loaded.delete(n);
}

async function append(number, bytes) {
  const [start, length] = data.segments[number];
  const from = seconds(start), to = seconds(start + length);
  // Each segment starts at zero: shift it into place, clipping any overhang so
  // that it cannot overwrite its neighbours.
  buffer.appendWindowStart = 0;
  buffer.appendWindowEnd = to + 0.002;
  buffer.appendWindowStart = Math.max(0, from - 0.002);
  buffer.timestampOffset = from;
  try {
    await updated(() => buffer.appendBuffer(bytes));
  } catch (error) {
    if (error.name !== "QuotaExceededError") throw error;
    await evict(true);
    await updated(() => buffer.appendBuffer(bytes));
  }
  loaded.add(number);
}

async function load() {
  let failures = 0;
  for (;;) {
    const number = wanted();
    if (number === null) {
      await new Promise((resolve) => { wake = resolve; setTimeout(resolve, 300); });
      continue;
    }
    const abort = new AbortController();
    fetching = { number, abort };
    const began = performance.now();
    try {
      const response = await fetch(`segment/${number}.mp4`, { signal: abort.signal });
      if (!response.ok) throw new Error(`server said ${response.status}`);
      if (response.headers.get("X-Instance") !== shown.instance) {
        // A restarted server: its segments may belong to other videos.
        await checkServer();
        await pause(1000);
        continue;
      }
      const bytes = await response.arrayBuffer();
      await evict();
      await append(number, bytes);
      $("status").textContent =
        `last segment ${((performance.now() - began) / 1000).toFixed(2)}s`;
      failures = 0;
    } catch (error) {
      if (error.name === "AbortError") continue;
      $("status").textContent = `loading failed: ${error.message}`;
      await new Promise((resolve) => setTimeout(resolve, Math.min(++failures, 5) * 1000));
    } finally {
      fetching = null;
    }
  }
}

function seek(time) {
  video.currentTime = clamp(time, 0, seconds(totalFrames) - 1 / data.fps);
}

function onSeeking() {
  if (!scrubbing) follow = justSought = true;
  // Give up on a download that no longer matters, so the new spot goes first.
  if (fetching) {
    const target = segmentAt(video.currentTime);
    if (fetching.number < target || fetching.number > target + 1) fetching.abort.abort();
  }
  wake();
  draw(video.currentTime);
}

// ---------------------------------------------------------------- overlays

let shownItem = -1;

function draw(time) {
  const frame = clamp(Math.floor(time * data.fps + 0.01), 0, totalFrames - 1);
  const index = lastAtOrBefore(itemStarts, frame);
  const item = data.items[index];
  if (index !== shownItem) showItem(index);
  // Fractional frames let the playheads glide between video frames.
  const into = clamp(time * data.fps - itemStarts[index], 0, item.length);
  for (const side of ["a", "b"]) {
    const start = item[`${side}_start`];
    const position = plays(item, side) ? start + into : start;
    const shown = plays(item, side) ? start + Math.floor(into + 0.01) : start;
    $(`clock-${side}`).textContent = timecode(seconds(shown));
    positions[side] = position;
  }
  keepInView(item);
  for (const side of ["a", "b"]) {
    const track = $(`track-${side}`);
    const x = (positions[side] - view[side]) / view.span * track.clientWidth;
    const head = track.querySelector(".head");
    head.hidden = x < -1 || x > track.clientWidth + 1;
    head.style.transform = `translateX(${x}px)`;
  }
}

const longest = () => Math.max(data.videos.a.frames, data.videos.b.frames);

function showItem(index) {
  shownItem = index;
  const item = data.items[index];
  const title = { common: "IN BOTH", only_a: "ONLY IN A", only_b: "ONLY IN B" }[item.kind];
  $("banner").className = item.kind;
  $("title").textContent = item.note ? `${title}  (${item.note})` : title;
  $("counter").textContent =
    `#${index + 1}/${data.items.length}   ${seconds(item.length).toFixed(2)}s`;
  for (const side of ["a", "b"]) {
    const playing = plays(item, side);
    const start = item[`${side}_start`];
    const pane = $(`pane-${side}`);
    pane.classList.toggle("held", !playing);
    pane.classList.toggle("solo", playing && item.kind !== "common");
    $(`range-${side}`).textContent = playing
      ? `strip ${timecode(seconds(start))} → ${timecode(seconds(start + item.length))}`
      : "held";
  }
  outline();
  for (const row of $("differences").children) {
    const current = Number(row.dataset.item) === index;
    row.classList.toggle("current", current);
    if (current) row.scrollIntoView({ block: "nearest" });
  }
}

const LIST_HEIGHT = 120;     // the least room to leave for the differences

/** Size the picture so that everything fits in the window. */
function fit() {
  const app = $("app");
  const aspect = data ? 2 * data.paneWidth / data.paneHeight : 32 / 9;
  let width = innerWidth;
  // Narrowing can rewrap the controls and change their height, so settle twice.
  for (let pass = 0; pass < 2; pass++) {
    app.style.setProperty("--fit", `${width}px`);
    let other = LIST_HEIGHT;
    for (const child of app.children) {
      if (child.id !== "stage" && child.id !== "differences") other += child.offsetHeight;
    }
    width = Math.floor(clamp((innerHeight - other) * aspect, 320, innerWidth));
  }
  app.style.setProperty("--fit", `${width}px`);
}

/** Outline the current strip on each bar that is playing it. */
function outline() {
  if (shownItem < 0) return;
  const item = data.items[shownItem];
  for (const side of ["a", "b"]) {
    const from = (item[`${side}_start`] - view[side]) / view.span;
    const to = from + item.length / view.span;
    const frame = $(`track-${side}`).querySelector(".frame");
    frame.hidden = !plays(item, side) || to < 0 || from > 1;
    frame.style.left = `${Math.max(from, 0) * 100}%`;
    frame.style.width = `${(Math.min(to, 1) - Math.max(from, 0)) * 100}%`;
  }
}

function sizedCanvas(element) {
  const canvas = element.querySelector("canvas");
  canvas.width = Math.round(canvas.clientWidth * devicePixelRatio);
  canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
  return canvas;
}

const colour = (name) => getComputedStyle(document.documentElement).getPropertyValue(name);

/** A good spacing, in seconds, for about one label every 140 pixels. */
function tickStep(spanSeconds, pixels) {
  const least = spanSeconds * 140 / pixels;
  return [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800, 3600]
    .find((step) => step >= least) ?? 3600;
}

function drawBar(side) {
  const canvas = sizedCanvas($(`track-${side}`));
  const { width, height } = canvas;
  const context = canvas.getContext("2d");
  const scale = width / view.span;
  const paint = (start, length, style, least = 1) => {
    const x = (start - view[side]) * scale;
    const w = Math.max(length * scale, least);
    if (x + w < 0 || x > width) return;
    context.fillStyle = style;
    context.fillRect(x, 0, w, height);
  };
  paint(0, data.videos[side].frames, "#2d2d32");
  for (const s of data.strips) {
    // A pixel short, so that neighbouring strips stay distinguishable.
    paint(s[`${side}_start`], s.length - Math.min(1, 1 / scale), colour("--common"));
  }
  for (const s of data.unique[side]) paint(s.start, s.end - s.start, colour(`--${side}`), 2);

  if (!zoomed()) return;
  const step = tickStep(seconds(view.span), canvas.clientWidth);
  context.font = `${11 * devicePixelRatio}px ui-monospace, Consolas, monospace`;
  context.textBaseline = "middle";
  const last = Math.min(seconds(view[side] + view.span), seconds(data.videos[side].frames));
  for (let n = Math.ceil(seconds(view[side]) / step - 1e-6); n * step <= last; n++) {
    const x = (n * step * data.fps - view[side]) * scale;
    context.fillStyle = "rgb(255 255 255 / 45%)";
    context.fillRect(x, 0, devicePixelRatio, height);
    context.fillStyle = "#fff";
    const label = timecode(n * step).slice(0, step < 1 ? 10 : 8);
    context.fillText(label, x + 4 * devicePixelRatio, height / 2);
  }
}

/** The whole of both videos, A above B, with the zoomed range marked. */
function drawMinimap() {
  const canvas = sizedCanvas($("minimap"));
  const { width, height } = canvas;
  const context = canvas.getContext("2d");
  ["a", "b"].forEach((side, row) => {
    const paint = (start, length, style, least) => {
      context.fillStyle = style;
      context.fillRect(start / longest() * width, row * height / 2,
        Math.max(length / longest() * width, least), height / 2);
    };
    paint(0, data.videos[side].frames, "#45454d", 1);
    for (const s of data.unique[side]) paint(s.start, s.end - s.start, colour(`--${side}`), 2);
  });
}

function drawBars() {
  fit();
  drawMinimap();
  shownItem = -1;
  applyView();
  draw(video.currentTime);
}

// ---------------------------------------------------------------- zoom

// Both bars share a scale (`span`, in frames) but each has its own left edge,
// so that matching footage can be lined up although A and B run on different
// clocks.
const view = { a: 0, b: 0, span: 1 };
const positions = { a: 0, b: 0 };   // playhead frame in each video
let follow = true;                  // scroll to keep the playheads visible
let justSought = false;
let scrubbing = false;

const zoomed = () => view.span < longest() - 0.5;

function applyView() {
  view.span = clamp(view.span, Math.min(MIN_SPAN_SECONDS * data.fps, longest()), longest());
  for (const side of ["a", "b"]) {
    view[side] = clamp(view[side], 0, longest() - view.span);
    drawBar(side);
  }
  const thumb = $("minimap").querySelector("i");
  thumb.hidden = !zoomed();
  thumb.style.left = `${view.b / longest() * 100}%`;
  thumb.style.width = `${view.span / longest() * 100}%`;
  $("zoom-level").textContent = zoomed()
    ? `${(longest() / view.span).toFixed(1)}× · ${seconds(view.span).toFixed(1)}s shown`
    : "whole video";
  outline();
}

function keepInView(item) {
  if (!zoomed() || !follow || scrubbing) { justSought = false; return; }
  const outside = (side) =>
    positions[side] < view[side] || positions[side] > view[side] + view.span;
  // While playing only a moving playhead can drag the view along; after a jump
  // both should be on screen.
  const lost = ["a", "b"].some((side) => (justSought || plays(item, side)) && outside(side));
  justSought = false;
  if (!lost) return;
  // Puts both playheads at the same place, which lines the footage up.
  for (const side of ["a", "b"]) view[side] = positions[side] - view.span * 0.2;
  applyView();
}

/** The frame of each video on screen at a timeline time. */
function framesAt(time) {
  const frame = clamp(Math.floor(time * data.fps + 0.01), 0, totalFrames - 1);
  const index = lastAtOrBefore(itemStarts, frame);
  const item = data.items[index];
  const at = (side) => item[`${side}_start`] + (plays(item, side) ? frame - itemStarts[index] : 0);
  return { a: at("a"), b: at("b") };
}

/** Zoom by `factor`, holding frame `frame` of `side` still at `fraction` across. */
function zoom(factor, side, frame, fraction) {
  const matching = framesAt(timelineTime(side, Math.floor(frame)));
  matching[side] = frame;
  view.span = clamp(view.span * factor,
    Math.min(MIN_SPAN_SECONDS * data.fps, longest()), longest());
  for (const each of ["a", "b"]) view[each] = matching[each] - fraction * view.span;
  follow = false;
  applyView();
}

/** Zoom about the playhead, as the buttons and keys do. */
function zoomHere(factor) {
  const item = data.items[shownItem];
  const side = plays(item, "b") ? "b" : "a";
  let fraction = (positions[side] - view[side]) / view.span;
  if (fraction < 0 || fraction > 1) fraction = 0.5;
  zoom(factor, side, positions[side], fraction);
  follow = true;
}

function zoomFit() {
  view.span = longest();
  follow = true;
  applyView();
}

function scrollView(frames) {
  // Stop both together, so that reaching an end does not skew their alignment.
  const room = longest() - view.span;
  const moved = clamp(frames, -Math.max(view.a, view.b), room - Math.min(view.a, view.b));
  view.a += moved;
  view.b += moved;
  follow = false;
  applyView();
}

/** Timeline time at which one video reaches one of its frames. */
function timelineTime(side, frame) {
  let best = 0, distance = Infinity;
  for (let i = 0; i < data.items.length; i++) {
    const item = data.items[i];
    if (!plays(item, side)) continue;
    const start = item[`${side}_start`];
    const nearest = clamp(frame, start, start + item.length - 1);
    if (Math.abs(nearest - frame) < distance) {
      distance = Math.abs(nearest - frame);
      best = itemStarts[i] + nearest - start;
    }
  }
  return seconds(best + 0.5);
}

function scrubbable(side) {
  const track = $(`track-${side}`);
  let resume = false;
  let pointer = 0;
  const across = () => {
    const box = track.getBoundingClientRect();
    return (pointer - box.left) / box.width;
  };
  const go = () => {
    const frame = view[side] + clamp(across(), 0, 1) * view.span;
    seek(timelineTime(side, Math.floor(clamp(frame, 0, longest() - 1))));
  };
  // Holding the pointer past either end of a zoomed bar scrolls it.
  const edge = () => {
    if (!scrubbing) return;
    const beyond = across() < 0 ? across() : Math.max(across() - 1, 0);
    if (beyond && zoomed()) {
      scrollView(clamp(beyond, -0.2, 0.2) * view.span * 0.25);
      go();
    }
    requestAnimationFrame(edge);
  };
  track.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    track.setPointerCapture(event.pointerId);
    resume = !video.paused;
    video.pause();
    pointer = event.clientX;
    scrubbing = true;
    go();
    requestAnimationFrame(edge);
  });
  track.addEventListener("pointermove", (event) => {
    pointer = event.clientX;
    if (scrubbing && track.hasPointerCapture(event.pointerId)) go();
  });
  const release = () => {
    if (!scrubbing) return;
    scrubbing = false;
    // Leave the view where the user put it until playback needs it to move.
    follow = true;
    if (resume) video.play();
  };
  track.addEventListener("pointerup", release);
  track.addEventListener("pointercancel", release);
  track.addEventListener("wheel", (event) => {
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 40 : 1;    // lines rather than pixels
    const sideways = event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY);
    if (sideways) {
      const delta = (event.deltaX || event.deltaY) * unit;
      scrollView(delta / track.clientWidth * view.span);
    } else {
      pointer = event.clientX;
      const fraction = clamp(across(), 0, 1);
      zoom(Math.exp(event.deltaY * unit * 0.002), side,
        view[side] + fraction * view.span, fraction);
    }
    draw(video.currentTime);
  }, { passive: false });
}

function minimap() {
  const map = $("minimap");
  let last = null;
  const frameAt = (x) => {
    const box = map.getBoundingClientRect();
    return (x - box.left) / box.width * longest();
  };
  map.addEventListener("pointerdown", (event) => {
    if (!zoomed()) return;
    map.setPointerCapture(event.pointerId);
    const frame = frameAt(event.clientX);
    // Clicking outside the marked range brings it there first.
    if (frame < view.b || frame > view.b + view.span) {
      scrollView(frame - view.span / 2 - view.b);
    }
    last = frameAt(event.clientX);
  });
  map.addEventListener("pointermove", (event) => {
    if (last === null || !map.hasPointerCapture(event.pointerId)) return;
    const frame = frameAt(event.clientX);
    scrollView(frame - last);
    last = frame;
  });
  map.addEventListener("lostpointercapture", () => { last = null; });
}

// ---------------------------------------------------------------- controls

const differences = () =>
  data.items.map((item, i) => i).filter((i) => data.items[i].kind !== "common");

const jumpTo = (index) => seek(seconds(itemStarts[index]) - LEAD_SECONDS);

function jump(direction) {
  // Measured from the point a jump lands, so repeated presses keep moving.
  const here = video.currentTime;
  const targets = differences().map((i) => Math.max(0, seconds(itemStarts[i]) - LEAD_SECONDS));
  const found = direction > 0
    ? targets.find((t) => t > here + 0.25)
    : targets.reverse().find((t) => t < here - 1);
  if (found !== undefined) seek(found);
}

const togglePlay = () => (video.paused ? video.play() : video.pause());

let audio = null;   // created on first use: browsers require a user gesture
let listening = "both";

function listen(choice) {
  listening = choice;
  for (const button of document.querySelectorAll("[data-audio]")) {
    button.classList.toggle("on", button.dataset.audio === choice);
  }
  if (!audio) {
    if (choice === "both") return;
    const context = new AudioContext();
    const split = context.createChannelSplitter(2);
    const merge = context.createChannelMerger(2);
    const gains = [context.createGain(), context.createGain()];
    context.createMediaElementSource(video).connect(split);
    gains.forEach((gain, channel) => { split.connect(gain, channel); gain.connect(merge, 0, channel); });
    merge.connect(context.destination);
    audio = { context, split, merge, gains };
  }
  audio.context.resume();
  // A single side plays in both ears; "both" keeps A left and B right.
  const [a, b] = audio.gains;
  a.disconnect(); b.disconnect();
  if (listening === "both") {
    a.connect(audio.merge, 0, 0); b.connect(audio.merge, 0, 1);
  } else {
    const only = listening === "a" ? a : b;
    only.connect(audio.merge, 0, 0); only.connect(audio.merge, 0, 1);
  }
}

function controls() {
  $("play").onclick = togglePlay;
  video.onclick = togglePlay;
  video.onplay = () => { follow = true; $("play").textContent = "❚❚ pause"; };
  video.onpause = () => { $("play").textContent = "▶ play"; };
  $("zoom-in").onclick = () => zoomHere(0.5);
  $("zoom-out").onclick = () => zoomHere(2);
  $("zoom-fit").onclick = zoomFit;
  minimap();
  $("previous").onclick = () => jump(-1);
  $("next").onclick = () => jump(1);
  $("speed").onchange = (event) => { video.playbackRate = Number(event.target.value); };
  $("fullscreen").onclick = () =>
    document.fullscreenElement ? document.exitFullscreen() : $("app").requestFullscreen();
  for (const button of document.querySelectorAll("[data-audio]")) {
    button.onclick = () => listen(button.dataset.audio);
  }
  // Keep the keyboard shortcuts working after a click on a control.
  document.addEventListener("click", (event) => event.target.closest("button")?.blur());

  document.addEventListener("keydown", (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey || event.target.tagName === "SELECT") return;
    if ($("changed").open) return;
    const step = event.shiftKey ? 30 : 5;
    const frame = (direction) => {
      video.pause();
      seek((Math.floor(video.currentTime * data.fps + 0.01) + direction + 0.5) / data.fps);
    };
    const actions = {
      " ": togglePlay,
      ArrowLeft: () => seek(video.currentTime - step),
      ArrowRight: () => seek(video.currentTime + step),
      ",": () => frame(-1),
      ".": () => frame(1),
      n: () => jump(1),
      p: () => jump(-1),
      f: () => $("fullscreen").click(),
      "+": () => zoomHere(0.5),
      "=": () => zoomHere(0.5),
      "-": () => zoomHere(2),
      0: zoomFit,
      1: () => listen("a"),
      2: () => listen("both"),
      3: () => listen("b"),
    };
    const action = actions[event.key];
    if (action) { event.preventDefault(); action(); }
  });

  video.addEventListener("seeking", onSeeking);
  video.addEventListener("waiting", () => { $("spinner").hidden = false; wake(); });
  for (const name of ["playing", "seeked", "canplay"]) {
    video.addEventListener(name, () => { $("spinner").hidden = true; });
  }
  video.addEventListener("seeking", () => { $("spinner").hidden = false; });
  window.addEventListener("resize", drawBars);
  document.addEventListener("fullscreenchange", drawBars);
}

function listDifferences() {
  for (const index of differences()) {
    const item = data.items[index];
    const side = item.kind.slice(-1);
    const start = item[`${side}_start`];
    const row = document.createElement("li");
    row.className = item.kind;
    row.dataset.item = index;
    for (const text of [`#${index + 1}`, `only in ${side.toUpperCase()}`,
      `${timecode(seconds(start))} → ${timecode(seconds(start + item.length))}`,
      `${seconds(item.length).toFixed(2)}s`]) {
      row.appendChild(document.createElement("span")).textContent = text;
    }
    row.onclick = () => jumpTo(index);
    $("differences").appendChild(row);
  }
}

function tick() {
  // While paused or seeking, currentTime is the truth; while playing it moves
  // smoothly, which is what the playheads want.
  draw(video.currentTime);
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- waiting

const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function serverStatus() {
  const response = await fetch("status.json");
  if (!response.ok) throw new Error(`server said ${response.status}`);
  return response.json();
}

function showNames(names) {
  for (const side of ["a", "b"]) {
    const channel = side === "a" ? "left" : "right";
    $(`name-${side}`).textContent =
      `${side.toUpperCase()} (${channel} audio)  ${names[side]}`;
  }
}

function showAnalysis(status) {
  showNames(status.names);
  const matching = status.stage === "match" || status.stage === "opening";
  const text = matching ? "MATCHING STRIPS" : "ANALYSING";
  $("title").textContent = text;
  $("stage-text").textContent = text;
  const minutes = Math.floor(status.elapsed / 60);
  const rest = String(Math.floor(status.elapsed % 60)).padStart(2, "0");
  $("elapsed").textContent = `${minutes}:${rest}`;
  for (const side of ["a", "b"]) {
    const fill = $(`track-${side}`).querySelector(".progress");
    const percent = Math.floor(status[side] * 100);
    fill.style.width = `${status[side] * 100}%`;
    fill.dataset.label = percent < 100 ? `reading video ${percent}%` : "read";
  }
  const overall = Math.floor((status.a + status.b) * 50);
  document.title = matching ? "matching… · strip review" : `${overall}% · strip review`;
}

/** Show progress until the server has a comparison to review. */
async function analysed() {
  fit();
  window.addEventListener("resize", fit);
  for (;;) {
    let status = null;
    try {
      status = await serverStatus();
    } catch (error) {
      $("title").textContent = "waiting for the server…";
    }
    if (status?.state === "ready") {
      shown = status;
      break;
    }
    if (status?.state === "error") {
      $("analysis").classList.add("failed");
      $("title").textContent = "ANALYSIS FAILED";
      $("stage-text").textContent = "ANALYSIS FAILED";
      $("analysis").querySelector("small").textContent = status.message;
      document.title = "failed · strip review";
      shown = status;
      watchServer();
      return false;
    }
    if (status) showAnalysis(status);
    await pause(500);
  }
  window.removeEventListener("resize", fit);
  return true;
}

let shown = null;   // the server status this page was built from

/** Tell the user, unmissably, when the server no longer matches this page. */
function offerReload(status) {
  const different = status.videos !== shown.videos;
  $("changed-title").textContent =
    different ? "THE VIDEOS HAVE CHANGED" : "THE SERVER RESTARTED";
  for (const side of ["a", "b"]) {
    $(`changed-${side}`).textContent =
      `${different ? "new " : ""}${side.toUpperCase()}: ${status.names[side]}`;
  }
  const dialog = $("changed");
  if (!dialog.open) {
    $("video").pause();
    if (document.fullscreenElement) document.exitFullscreen();
    dialog.showModal();
    document.title = "⟳ reload · strip review";
  }
}

async function checkServer() {
  try {
    const status = await serverStatus();
    if (status.instance !== shown.instance) offerReload(status);
    if ($("status").textContent === "server not reachable") $("status").textContent = "";
  } catch (error) {
    $("status").textContent = "server not reachable";
  }
}

async function watchServer() {
  for (;;) {
    await pause(2000);
    await checkServer();
  }
}

async function start() {
  $("reload").onclick = () => location.reload();
  // Escape must not dismiss a warning that the page is stale.
  $("changed").addEventListener("cancel", (event) => event.preventDefault());
  if (!await analysed()) return;
  data = await (await fetch("timeline.json")).json();
  itemStarts = [];
  totalFrames = 0;
  for (const item of data.items) { itemStarts.push(totalFrames); totalFrames += item.length; }
  document.documentElement.style.setProperty(
    "--aspect", (2 * data.paneWidth / data.paneHeight).toFixed(4));
  showNames({ a: data.videos.a.name, b: data.videos.b.name });
  for (const side of ["a", "b"]) scrubbable(side);
  view.span = longest();
  listDifferences();
  controls();
  $("app").classList.remove("asleep");
  $("app").classList.add("awake");
  document.title = "ready · strip review";
  drawBars();
  watchServer();

  if (!window.MediaSource || !MediaSource.isTypeSupported(data.codecs)) {
    throw new Error("this browser cannot play the review stream");
  }
  source = new MediaSource();
  video.src = URL.createObjectURL(source);
  await new Promise((resolve) => source.addEventListener("sourceopen", resolve, { once: true }));
  source.duration = seconds(totalFrames);
  buffer = source.addSourceBuffer(data.codecs);
  requestAnimationFrame(tick);
  await load();
}

start().catch((error) => {
  $("title").textContent = `error: ${error.message}`;
  console.error(error);
});
