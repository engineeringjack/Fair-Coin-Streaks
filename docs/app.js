"use strict";

// Coin Flip Runs Visualizer
// Python backend computes exact combinatorial probabilities via dynamic programming,
// generates fair coin sequences, and runs Monte Carlo simulations.
// This visualizer replays the sequence and animates the distribution in lockstep.

const MAX_RATE = 200; // flips per second at top of slider
const TARGET_SECONDS = 8; // default replay duration
const TOTAL_SIM_TRIALS = 10000; // total trials in the simulated batch

const $ = (selector) => document.querySelector(selector);
const fmtCount = (n) => n.toLocaleString("en-US");
const fmtPct = (p) => `${(p * 100).toFixed(2)}%`;

const ui = {
  form: $("#sim-form"),
  numbers: $("#numbers"),
  sortBtn: $("#sort-btn"),
  error: $("#numbers-error"),
  maxN: $("#max-n"),
  count: $("#count"),
  thresholdK: $("#threshold-k"),
  presetBtns: document.querySelectorAll("[data-preset]"),
  playBtn: $("#play-btn"),
  stepBtn: $("#step-btn"),
  backBtn: $("#back-btn"),
  resetBtn: $("#reset-btn"),
  speed: $("#speed"),
  speedOut: $("#speed-out"),
  scrubber: $("#scrubber"),
  tickOut: $("#tick-out"),
  lanes: $("#lanes"),
  laneTemplate: $("#lane-template"),
  resultText: $("#result-text"),
};

const state = {
  n: 100,
  k: 6,
  lanes: [],
  tick: 0, // current flip / step revealed (0 .. n)
  maxOps: 100,
  playing: false,
  rate: 15,
  speedTouched: false,
  lastFrame: 0,
  carry: 0,
  maxNumbers: 500,
  currentTrial: null,
  exactData: null,
  simData: null,
  simRuns: null, // Int16Array of simulated longest runs for current n
  prefixCounts: null, // Array of Int32Array(maxLen) storing cumulative counts per tick
  trialsAtTick: null, // Int32Array(maxOps + 1) storing trials accumulated at each tick
  countAtLeastKAtTick: null, // Int32Array(maxOps + 1) storing streak count >= k at each tick
  totalSimTrials: TOTAL_SIM_TRIALS,
};

let colors = readColors();

function readColors() {
  const css = getComputedStyle(document.documentElement);
  const get = (name) => css.getPropertyValue(name).trim();
  return {
    bar: get("--bar") || "#7f8898",
    compare: get("--compare") || "#b97c00", // Heads (amber / gold)
    swap: get("--swap") || "#e0393f",       // Streak >= k (coral red)
    pivot: get("--pivot") || "#6a4fd6",     // Expectation / threshold (purple)
    sorted: get("--sorted") || "#0d907f",   // Tails (teal / green)
    line: get("--line-strong") || "#d0d5dd",
    label: get("--ink-2") || "#464d5a",
    ink: get("--ink") || "#161a21",
    surface: get("--surface") || "#ffffff",
    dim: parseFloat(get("--dim-opacity")) || 0.28,
  };
}

/* Rock-solid color converter for HTML5 Canvas 2D */
function hexToRgba(hex, alpha) {
  if (!hex || typeof hex !== "string") return `rgba(127, 136, 152, ${alpha})`;
  const cleaned = hex.trim();
  if (cleaned.startsWith("rgb")) return cleaned;
  const c = cleaned.replace("#", "");
  const num = parseInt(c.length === 3 ? c.split("").map((x) => x + x).join("") : c, 16);
  if (isNaN(num)) return `rgba(127, 136, 152, ${alpha})`;
  const r = (num >> 16) & 255;
  const g = (num >> 8) & 255;
  const b = num & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/* Fast client-side fair coin sequence simulation for smooth 60 FPS real-time overlay */
function generateSimulatedRuns(n, N = TOTAL_SIM_TRIALS) {
  const runs = new Int16Array(N);
  for (let trial = 0; trial < N; trial++) {
    let curr = 1, maxRun = 1, last = Math.random() < 0.5 ? 0 : 1;
    for (let i = 1; i < n; i++) {
      const bit = Math.random() < 0.5 ? 0 : 1;
      if (bit === last) {
        curr++;
        if (curr > maxRun) maxRun = curr;
      } else {
        curr = 1;
        last = bit;
      }
    }
    runs[trial] = maxRun;
  }
  return runs;
}

/* Precompute cumulative trial counts for every tick so drawing at 60 FPS has zero latency */
function precomputePrefixCounts(simRuns, maxOps, totalTrials, k) {
  const prefixCounts = new Array(maxOps + 1);
  const trialsAtTick = new Int32Array(maxOps + 1);
  const countAtLeastKAtTick = new Int32Array(maxOps + 1);

  const runningCounts = new Int32Array(64);
  let currentTrial = 0;
  let runningAtLeastK = 0;

  for (let tick = 0; tick <= maxOps; tick++) {
    const targetTrials = tick === 0 ? 0 : Math.round((tick / maxOps) * totalTrials);
    trialsAtTick[tick] = targetTrials;

    while (currentTrial < targetTrials && currentTrial < simRuns.length) {
      const val = simRuns[currentTrial];
      if (val < 64) runningCounts[val]++;
      if (val >= k) runningAtLeastK++;
      currentTrial++;
    }

    prefixCounts[tick] = new Int32Array(runningCounts);
    countAtLeastKAtTick[tick] = runningAtLeastK;
  }

  return { prefixCounts, trialsAtTick, countAtLeastKAtTick };
}

/* -------------------------------------------------------------
 * LANE IMPLEMENTATIONS
 * ------------------------------------------------------------- */

class SequenceLane {
  constructor(algo) {
    this.key = algo.key;
    const el = ui.laneTemplate.content.firstElementChild.cloneNode(true);
    this.el = el;
    el.querySelector(".lane-name").textContent = algo.name;
    el.querySelector(".lane-how").textContent = algo.how;
    el.querySelector(".lane-big-o").textContent = algo.bigO;
    el.querySelector(".stat-dt-1").textContent = "Longest streak";
    el.querySelector(".stat-dt-2").textContent = "Current streak";
    this.nameEl = el.querySelector(".lane-name");
    this.statusEl = el.querySelector(".lane-status");
    this.stat1El = el.querySelector('[data-stat="stat1"]');
    this.stat2El = el.querySelector('[data-stat="stat2"]');
    this.trackEl = el.querySelector(".track");
    this.canvas = el.querySelector("canvas");
    this.ctx = this.canvas.getContext("2d");
    this.canvas.style.cursor = "pointer";
    this.canvas.style.touchAction = "none";

    // Scrub timeline by dragging across coin flips sequence
    let isCanvasDragging = false;
    const seekCanvas = (e) => {
      if (!this.n) return;
      const rect = this.canvas.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const target = Math.round(ratio * this.n);
      pause();
      jumpTo(target);
    };

    this.canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      isCanvasDragging = true;
      this.canvas.setPointerCapture?.(e.pointerId);
      seekCanvas(e);
    });
    this.canvas.addEventListener("pointermove", (e) => {
      if (!isCanvasDragging) return;
      seekCanvas(e);
    });
    const stopCanvasDrag = (e) => {
      if (!isCanvasDragging) return;
      isCanvasDragging = false;
      this.canvas.releasePointerCapture?.(e.pointerId);
    };
    this.canvas.addEventListener("pointerup", stopCanvasDrag);
    this.canvas.addEventListener("pointercancel", stopCanvasDrag);

    this.flips = [];
    this.runs = [];
    this.n = 0;
    this.k = 6;
    this.longestSoFar = 0;
    this.activeStreak = 0;
    this.activeFace = "";

    new ResizeObserver(() => this.resize()).observe(this.canvas);
  }

  load(trial, exact, k) {
    this.flips = trial.flips;
    this.runs = trial.runs;
    this.n = trial.n;
    this.k = k;
    this.canvas.setAttribute("aria-label", `Coin flips: sequence of ${this.n} fair flips`);
    this.reset();
  }

  reset() {
    this.longestSoFar = 0;
    this.activeStreak = 0;
    this.activeFace = "";
    this.updateStats(0);
    this.draw(0);
  }

  updateStats(tick) {
    let currRun = 0;
    let currFace = "";
    let maxRun = 0;

    for (let i = 0; i < tick; i++) {
      if (i === 0 || this.flips[i] !== currFace) {
        currFace = this.flips[i];
        currRun = 1;
      } else {
        currRun++;
      }
      if (currRun > maxRun) maxRun = currRun;
    }

    this.longestSoFar = maxRun;
    this.activeStreak = currRun;
    this.activeFace = currFace;

    this.stat1El.textContent = maxRun > 0 ? `${maxRun}${maxRun >= this.k ? " (≥ k)" : ""}` : "0";
    this.stat2El.textContent = tick > 0 ? `${currRun} ${currFace}` : "-";

    const done = tick >= this.n;
    const hasStreak = maxRun >= this.k;

    let stateName = "ready";
    let text = `${this.n} flips to reveal`;

    if (done) {
      stateName = hasStreak ? "streak" : "done";
      text = `Done · Longest: ${maxRun} (${hasStreak ? "≥" : "<"} ${this.k})`;
    } else if (tick > 0) {
      stateName = hasStreak ? "streak" : "running";
      text = hasStreak
        ? `Flip ${tick} of ${this.n} · Streak ${maxRun}!`
        : `Flip ${tick} of ${this.n}`;
    }

    this.statusEl.textContent = text;
    this.statusEl.dataset.state = stateName;
    this.trackEl.style.setProperty("--done", this.n ? tick / this.n : 1);
    this.el.classList.toggle("is-streak", hasStreak);
    this.el.classList.toggle("is-done", done);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const { width, height } = this.canvas.getBoundingClientRect();
    this.canvas.width = Math.max(1, Math.round(width * dpr));
    this.canvas.height = Math.max(1, Math.round(height * dpr));
    this.draw(state.tick);
  }

  draw(tick) {
    const { ctx, canvas, flips, n, k } = this;
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.width / dpr;
    const H = canvas.height / dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!n) return;

    const slot = W / n;
    const gap = slot >= 6 ? Math.min(4, slot * 0.18) : slot >= 2 ? 1 : 0;
    const barW = Math.max(0.5, slot - gap);
    const showLabels = slot >= 18;
    const top = 12;
    const bottom = H - 16;
    const barH = bottom - top;

    // Build streak membership for fast lookup
    const streakIndices = new Set();
    this.runs.forEach((r) => {
      if (r.is_at_least_k && r.start < tick) {
        const visibleEnd = Math.min(r.end, tick - 1);
        if (visibleEnd - r.start + 1 >= k) {
          for (let idx = r.start; idx <= visibleEnd; idx++) {
            streakIndices.add(idx);
          }
        }
      }
    });

    if (showLabels) {
      ctx.font = `600 11px ${getComputedStyle(document.body).fontFamily}`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
    }

    for (let i = 0; i < n; i++) {
      const isRevealed = i < tick;
      const isStreak = streakIndices.has(i);
      const face = flips[i];
      const x = i * slot + gap / 2;

      let color = colors.bar;
      if (isRevealed) {
        if (isStreak) color = colors.swap; // Coral red
        else if (face === "H") color = colors.compare; // Amber heads
        else color = colors.sorted; // Teal tails
      }

      ctx.globalAlpha = isRevealed ? 1 : colors.dim;
      ctx.fillStyle = color;

      // Draw rounded bar
      ctx.beginPath();
      if (ctx.roundRect && barW >= 6) {
        ctx.roundRect(x, top, barW, barH, 2);
      } else {
        ctx.fillRect(x, top, barW, barH);
      }
      ctx.fill();

      // Show H / T text on wide bars
      if (showLabels && isRevealed) {
        ctx.fillStyle = colors.surface;
        ctx.fillText(face, x + barW / 2, top + barH / 2);
      }
    }
    ctx.globalAlpha = 1;

    // Draw active scanning cursor under current flip
    if (tick > 0 && tick <= n) {
      const activeX = (tick - 1) * slot + slot / 2;
      ctx.fillStyle = streakIndices.has(tick - 1) ? colors.swap : colors.compare;
      ctx.fillRect(activeX - Math.max(barW, 4) / 2, H - 4, Math.max(barW, 4), 4);
    }
  }
}

class ExactLane {
  constructor(algo) {
    this.key = algo.key;
    const el = ui.laneTemplate.content.firstElementChild.cloneNode(true);
    this.el = el;
    el.querySelector(".lane-name").textContent = algo.name;
    el.querySelector(".lane-how").textContent = algo.how;
    el.querySelector(".lane-big-o").textContent = algo.bigO;
    el.querySelector(".stat-dt-1").textContent = "Exact P(L_n ≥ k)";
    el.querySelector(".stat-dt-2").textContent = "Real P(L_n ≥ k)";
    this.nameEl = el.querySelector(".lane-name");
    this.statusEl = el.querySelector(".lane-status");
    this.stat1El = el.querySelector('[data-stat="stat1"]');
    this.stat2El = el.querySelector('[data-stat="stat2"]');
    this.trackEl = el.querySelector(".track");
    this.canvas = el.querySelector("canvas");
    this.ctx = this.canvas.getContext("2d");

    this.pmf = {};
    this.pExact = 0;
    this.eExact = 0;
    this.log2n = 0;
    this.n = 100;
    this.k = 6;
    this.displayKeys = [];
    this.maxP = 0.25;
    this.trialsSoFar = 0;
    this.realP = 0;

    new ResizeObserver(() => this.resize()).observe(this.canvas);
  }

  load(trial, exact, k) {
    this.n = exact.n;
    this.k = k;
    this.pExact = exact.p_exact;
    this.eExact = exact.expected_longest_run;
    this.log2n = exact.log2_n;
    this.pmf = exact.pmf || {};

    // Stable keys range for the entire experiment
    const keys = Object.keys(this.pmf).map(Number).sort((a, b) => a - b);
    const meaningful = keys.filter((j) => (this.pmf[j] || 0) > 0.0003 || (j >= k - 2 && j <= k + 4));
    const minJ = Math.max(1, Math.min(k - 2, meaningful.length ? Math.min(...meaningful) - 1 : 1));
    const maxJ = Math.min(this.n, Math.max(k + 4, meaningful.length ? Math.max(...meaningful) + 1 : k + 4));

    this.displayKeys = [];
    for (let j = minJ; j <= maxJ; j++) this.displayKeys.push(j);

    // Fixed vertical scale so bars don't jitter during animation
    const peakProb = Math.max(0.18, ...this.displayKeys.map((j) => this.pmf[j] || 0));
    this.maxP = peakProb * 1.25;

    this.stat1El.textContent = fmtPct(this.pExact);
    this.stat2El.textContent = "-";
    this.reset();
  }

  reset() {
    this.trialsSoFar = 0;
    this.realP = 0;
    this.updateStats(0);
    this.draw(0);
  }

  updateStats(tick) {
    const trialsSoFar = state.trialsAtTick ? state.trialsAtTick[tick] || 0 : 0;
    const countAtLeastK = state.countAtLeastKAtTick ? state.countAtLeastKAtTick[tick] || 0 : 0;
    this.trialsSoFar = trialsSoFar;

    if (trialsSoFar > 0) {
      this.realP = countAtLeastK / trialsSoFar;
      this.stat2El.textContent = fmtPct(this.realP);
    } else {
      this.realP = 0;
      this.stat2El.textContent = "-";
    }

    this.stat1El.textContent = fmtPct(this.pExact);

    const done = tick >= state.maxOps;
    let text = `0 of ${fmtCount(state.totalSimTrials)} trials`;
    let stateName = "ready";

    if (done) {
      stateName = "done";
      const diff = Math.abs(this.realP - this.pExact);
      text = `Done · ${fmtCount(trialsSoFar)} trials (Δ ${(diff * 100).toFixed(2)}%)`;
    } else if (trialsSoFar > 0) {
      stateName = "running";
      text = `Simulating · ${fmtCount(trialsSoFar)} trials`;
    }

    this.statusEl.textContent = text;
    this.statusEl.dataset.state = stateName;
    this.trackEl.style.setProperty("--done", state.maxOps ? tick / state.maxOps : 1);
    this.el.classList.toggle("is-done", done);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const { width, height } = this.canvas.getBoundingClientRect();
    this.canvas.width = Math.max(1, Math.round(width * dpr));
    this.canvas.height = Math.max(1, Math.round(height * dpr));
    this.draw(state.tick);
  }

  draw(tick) {
    const { ctx, canvas, pmf, k, displayKeys, maxP } = this;
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.width / dpr;
    const H = canvas.height / dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!displayKeys || displayKeys.length === 0) return;

    const trialsSoFar = this.trialsSoFar;
    const counts = state.prefixCounts ? state.prefixCounts[tick] : null;

    const padLeft = 36;
    const padRight = 14;
    const padTop = 16;
    const padBottom = 22;
    const chartW = W - padLeft - padRight;
    const chartH = H - padTop - padBottom;

    // Baseline
    ctx.strokeStyle = colors.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padLeft, padTop + chartH);
    ctx.lineTo(padLeft + chartW, padTop + chartH);
    ctx.stroke();

    const slotW = chartW / displayKeys.length;
    const exactBarW = Math.min(36, Math.max(12, slotW * 0.76));
    const realBarW = Math.max(6, exactBarW * 0.68); // Inset solid bar overlaid inside exact container

    const kIdx = displayKeys.indexOf(k);
    const lineX = kIdx !== -1 ? padLeft + kIdx * slotW + slotW / 2 - exactBarW / 2 - 2 : -999;

    ctx.font = `500 11px ${getComputedStyle(document.body).fontFamily}`;
    ctx.textAlign = "center";

    displayKeys.forEach((j, idx) => {
      const centerX = padLeft + idx * slotW + slotW / 2;
      const isStreakK = j >= k;

      // 1. EXACT PROBABILITY DISTRIBUTION (Container, Tint, Border, Ceiling Cap)
      const pExact = pmf[j] || 0;
      const hExact = (pExact / maxP) * chartH;
      const exactX = centerX - exactBarW / 2;
      const exactY = padTop + chartH - hExact;

      // Soft container fill using reliable rgba
      ctx.fillStyle = isStreakK ? hexToRgba(colors.swap, 0.12) : hexToRgba(colors.bar, 0.08);
      ctx.fillRect(exactX, exactY, exactBarW, hExact);

      // Container outline border
      ctx.strokeStyle = isStreakK ? hexToRgba(colors.swap, 0.65) : hexToRgba(colors.line, 0.9);
      ctx.lineWidth = 1.2;
      ctx.strokeRect(exactX, exactY, exactBarW, hExact);

      // Exact Target Ceiling Cap (crisp marker line at theoretical height)
      ctx.strokeStyle = isStreakK ? colors.swap : colors.label;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(exactX - 1, exactY);
      ctx.lineTo(exactX + exactBarW + 1, exactY);
      ctx.stroke();

      // 2. CURRENT REAL DISTRIBUTION (Overlaid Solid Bar from Simulation)
      if (trialsSoFar > 0 && counts) {
        const countJ = counts[j] || 0;
        const pReal = countJ / trialsSoFar;
        const hReal = (pReal / maxP) * chartH;
        const realX = centerX - realBarW / 2;
        const realY = padTop + chartH - hReal;

        if (hReal > 0.5) {
          // Solid empirical bar
          ctx.fillStyle = isStreakK ? colors.swap : colors.compare;
          ctx.fillRect(realX, realY, realBarW, hReal);

          // Top highlight cap
          ctx.fillStyle = "rgba(255, 255, 255, 0.4)";
          ctx.fillRect(realX, realY, realBarW, Math.min(2, hReal));
        }
      }

      // Exact percentage label (placed smartly without colliding with header or k-badge)
      if (exactBarW >= 22 && pExact >= 0.015) {
        const distToThreshold = Math.abs(centerX - lineX);
        if (kIdx === -1 || distToThreshold > 14) {
          ctx.font = `600 10px ${getComputedStyle(document.body).fontFamily}`;
          if (exactY < 24) {
            ctx.fillStyle = colors.surface;
            ctx.fillText(`${(pExact * 100).toFixed(0)}%`, centerX, exactY + 11);
          } else {
            ctx.fillStyle = isStreakK ? colors.swap : colors.label;
            ctx.fillText(`${(pExact * 100).toFixed(0)}%`, centerX, exactY - 3);
          }
          ctx.font = `500 11px ${getComputedStyle(document.body).fontFamily}`;
        }
      }

      // Bottom label for run length j (skip odd labels on dense charts to avoid overlap)
      const skipLabel = slotW < 22 && j % 2 !== 0 && j !== k;
      if (!skipLabel) {
        ctx.fillStyle = isStreakK ? colors.swap : colors.label;
        ctx.font = isStreakK ? `600 11px ${getComputedStyle(document.body).fontFamily}` : `500 11px ${getComputedStyle(document.body).fontFamily}`;
        ctx.fillText(j, centerX, H - 5);
      }
    });

    // Mark threshold line at k
    if (kIdx !== -1) {
      ctx.strokeStyle = colors.swap;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(lineX, padTop);
      ctx.lineTo(lineX, padTop + chartH);
      ctx.stroke();
      ctx.setLineDash([]);

      // Compact threshold badge sitting cleanly at top without overlapping bars
      ctx.fillStyle = colors.swap;
      ctx.font = `600 10px ${getComputedStyle(document.body).fontFamily}`;
      ctx.textAlign = "center";
      ctx.fillText(`k = ${k}`, lineX, 11);
    }
  }
}

class SimulateLane {
  constructor(algo) {
    this.key = algo.key;
    const el = ui.laneTemplate.content.firstElementChild.cloneNode(true);
    this.el = el;
    el.querySelector(".lane-name").textContent = algo.name;
    el.querySelector(".lane-how").textContent = algo.how;
    el.querySelector(".lane-big-o").textContent = algo.bigO;
    el.querySelector(".stat-dt-1").textContent = "Simulated p_hat";
    el.querySelector(".stat-dt-2").textContent = "3-SE margin";
    this.nameEl = el.querySelector(".lane-name");
    this.statusEl = el.querySelector(".lane-status");
    this.stat1El = el.querySelector('[data-stat="stat1"]');
    this.stat2El = el.querySelector('[data-stat="stat2"]');
    this.trackEl = el.querySelector(".track");
    this.canvas = el.querySelector("canvas");
    this.ctx = this.canvas.getContext("2d");

    this.exact = null;
    this.k = 6;
    this.displayKeys = [];
    this.maxP = 0.25;

    new ResizeObserver(() => this.resize()).observe(this.canvas);
  }

  load(trial, exact, k) {
    this.exact = exact;
    this.k = k;
    const pmf = exact.pmf || {};

    const keys = Object.keys(pmf).map(Number).sort((a, b) => a - b);
    const meaningful = keys.filter((j) => (pmf[j] || 0) > 0.0003 || (j >= k - 2 && j <= k + 4));
    const minJ = Math.max(1, Math.min(k - 2, meaningful.length ? Math.min(...meaningful) - 1 : 1));
    const maxJ = Math.min(exact.n, Math.max(k + 4, meaningful.length ? Math.max(...meaningful) + 1 : k + 4));

    this.displayKeys = [];
    for (let j = minJ; j <= maxJ; j++) this.displayKeys.push(j);

    const peakProb = Math.max(0.18, ...this.displayKeys.map((j) => pmf[j] || 0));
    this.maxP = peakProb * 1.25;

    this.reset();
  }

  reset() {
    this.updateStats(0);
    this.draw(0);
  }

  updateStats(tick) {
    const trialsSoFar = state.trialsAtTick ? state.trialsAtTick[tick] || 0 : 0;
    const countAtLeastK = state.countAtLeastKAtTick ? state.countAtLeastKAtTick[tick] || 0 : 0;

    if (trialsSoFar > 0) {
      const pHat = countAtLeastK / trialsSoFar;
      const se = Math.sqrt((pHat * (1 - pHat)) / trialsSoFar);
      const margin3Se = se * 3;
      const pExact = this.exact ? this.exact.p_exact : 0;
      const diff = Math.abs(pHat - pExact);
      const within3Se = diff <= margin3Se;

      this.stat1El.textContent = fmtPct(pHat);
      this.stat2El.textContent = `±${(margin3Se * 100).toFixed(2)}%`;
      this.statusEl.textContent = within3Se
        ? `Within 3 SE (Δ ${(diff * 100).toFixed(2)}%)`
        : `Outside 3 SE (Δ ${(diff * 100).toFixed(2)}%)`;
      this.statusEl.dataset.state = within3Se ? "done" : "running";
    } else {
      this.stat1El.textContent = "-";
      this.stat2El.textContent = "-";
      this.statusEl.textContent = `0 of ${fmtCount(state.totalSimTrials)} trials`;
      this.statusEl.dataset.state = "ready";
    }

    const done = tick >= state.maxOps;
    this.trackEl.style.setProperty("--done", state.maxOps ? tick / state.maxOps : 1);
    this.el.classList.toggle("is-done", done);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const { width, height } = this.canvas.getBoundingClientRect();
    this.canvas.width = Math.max(1, Math.round(width * dpr));
    this.canvas.height = Math.max(1, Math.round(height * dpr));
    this.draw(state.tick);
  }

  draw(tick) {
    const { ctx, canvas, exact, k, displayKeys, maxP } = this;
    const dpr = window.devicePixelRatio || 1;
    const W = canvas.width / dpr;
    const H = canvas.height / dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    if (!exact || !displayKeys.length) return;

    const pmf = exact.pmf || {};
    const trialsSoFar = state.trialsAtTick ? state.trialsAtTick[tick] || 0 : 0;
    const counts = state.prefixCounts ? state.prefixCounts[tick] : null;

    const padLeft = 36;
    const padRight = 14;
    const padTop = 16;
    const padBottom = 22;
    const chartW = W - padLeft - padRight;
    const chartH = H - padTop - padBottom;

    // Baseline
    ctx.strokeStyle = colors.line;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padLeft, padTop + chartH);
    ctx.lineTo(padLeft + chartW, padTop + chartH);
    ctx.stroke();

    const slotW = chartW / displayKeys.length;
    const barW = Math.min(16, slotW * 0.38);

    ctx.font = `500 11px ${getComputedStyle(document.body).fontFamily}`;
    ctx.textAlign = "center";

    displayKeys.forEach((j, idx) => {
      const centerX = padLeft + idx * slotW + slotW / 2;
      const isStreakK = j >= k;
      const pExact = pmf[j] || 0;
      const hExact = (pExact / maxP) * chartH;

      // Exact bar (left)
      ctx.fillStyle = isStreakK ? colors.swap : colors.bar;
      ctx.fillRect(centerX - barW - 1, padTop + chartH - hExact, barW, hExact);

      // Sim bar (right, live empirical frequency)
      if (trialsSoFar > 0 && counts) {
        const countJ = counts[j] || 0;
        const pSim = countJ / trialsSoFar;
        const hSim = (pSim / maxP) * chartH;
        ctx.fillStyle = isStreakK ? hexToRgba(colors.swap, 0.8) : colors.compare;
        ctx.fillRect(centerX + 1, padTop + chartH - hSim, barW, hSim);
      }

      // Bottom label for run length j (skip odd labels on dense charts to avoid overlap)
      const skipLabel = slotW < 22 && j % 2 !== 0 && j !== k;
      if (!skipLabel) {
        ctx.fillStyle = isStreakK ? colors.swap : colors.label;
        ctx.font = isStreakK ? `600 11px ${getComputedStyle(document.body).fontFamily}` : `500 11px ${getComputedStyle(document.body).fontFamily}`;
        ctx.fillText(j, centerX, H - 5);
      }
    });
  }
}

/* -------------------------------------------------------------
 * ORCHESTRATION & PLAYBACK
 * ------------------------------------------------------------- */

const ALGORITHMS = [
  {
    key: "sequence",
    name: "Fair coin flips (p = 0.5)",
    how: "Independent fair flips. Streaks ≥ k in red.",
    bigO: "P(L_n ≥ k) = 1 - f(n, k)/2^n",
    create: (algo) => new SequenceLane(algo),
  },
  {
    key: "exact",
    name: "Exact distribution & live sim",
    how: "Exact DP counting with real simulated distribution overlaid live.",
    bigO: "E[L_n] = sum P(L_n ≥ j) ≈ log₂(n) + 0.33",
    create: (algo) => new ExactLane(algo),
  },
  {
    key: "simulate",
    name: "Monte Carlo verification",
    how: "Convergence within theoretical 3-SE bounds.",
    bigO: "SE = sqrt(p(1 - p)/N)",
    create: (algo) => new SimulateLane(algo),
  },
];

let isScrubbing = false;

function updateRangePct(input) {
  const min = parseFloat(input.min) || 0;
  const max = parseFloat(input.max) || 100;
  const val = parseFloat(input.value) || 0;
  const pct = max === min ? 0 : ((val - min) / (max - min)) * 100;
  input.style.setProperty("--pct", `${pct}%`);
}

function updatePlaybackUI() {
  ui.scrubber.max = state.maxOps;
  if (!isScrubbing) {
    ui.scrubber.value = state.tick;
  }
  updateRangePct(ui.scrubber);

  ui.tickOut.textContent = `Flip ${fmtCount(state.tick)} of ${fmtCount(state.maxOps)}`;
  ui.playBtn.querySelector("use").setAttribute("href", state.playing ? "#i-pause" : "#i-play");
  ui.playBtn.querySelector("span").textContent = state.playing ? "Pause" : "Play";
  ui.playBtn.setAttribute("aria-label", state.playing ? "Pause" : "Play");
  ui.stepBtn.disabled = state.tick >= state.maxOps;
  ui.backBtn.disabled = state.tick <= 0;
  ui.resetBtn.disabled = state.tick <= 0;
}

function frame(now) {
  if (!state.playing) return;
  if (!state.lastFrame) state.lastFrame = now;
  const dt = (now - state.lastFrame) / 1000;
  state.lastFrame = now;

  state.carry += dt * state.rate;
  const steps = Math.floor(state.carry);
  state.carry -= steps;

  if (steps > 0) {
    const nextTick = Math.min(state.maxOps, state.tick + steps);
    jumpTo(nextTick);

    if (state.tick >= state.maxOps) {
      pause();
      return;
    }
  }

  requestAnimationFrame(frame);
}

function play() {
  if (state.playing) return;
  if (state.tick >= state.maxOps) jumpTo(0);
  state.playing = true;
  state.lastFrame = 0;
  state.carry = 0;
  ui.playBtn.querySelector("use").setAttribute("href", "#i-pause");
  ui.playBtn.querySelector("span").textContent = "Pause";
  ui.playBtn.setAttribute("aria-label", "Pause");
  requestAnimationFrame(frame);
}

function pause() {
  state.playing = false;
  state.lastFrame = 0;
  state.carry = 0;
  ui.playBtn.querySelector("use").setAttribute("href", "#i-play");
  ui.playBtn.querySelector("span").textContent = "Play";
  ui.playBtn.setAttribute("aria-label", "Play");
}

function jumpTo(target) {
  state.tick = Math.max(0, Math.min(state.maxOps, target));
  state.lanes.forEach((lane) => {
    lane.updateStats(state.tick);
    lane.draw(state.tick);
  });
  updatePlaybackUI();
}

/* Enable scrubbing on lane progress bars */
function attachTrackScrubber(lane) {
  const track = lane.trackEl;
  const progress = lane.el.querySelector(".lane-progress");
  if (!track || !progress) return;

  function seekFromEvent(e) {
    if (!state.maxOps) return;
    const rect = track.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const target = Math.round(ratio * state.maxOps);
    pause();
    jumpTo(target);
  }

  let isDragging = false;

  progress.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    isDragging = true;
    progress.setPointerCapture?.(e.pointerId);
    seekFromEvent(e);
  });

  progress.addEventListener("pointermove", (e) => {
    if (!isDragging) return;
    seekFromEvent(e);
  });

  const stopDrag = (e) => {
    if (!isDragging) return;
    isDragging = false;
    progress.releasePointerCapture?.(e.pointerId);
  };

  progress.addEventListener("pointerup", stopDrag);
  progress.addEventListener("pointercancel", stopDrag);
}

/* -------------------------------------------------------------
 * CLIENT-SIDE MATH & STATIC FALLBACK (FOR GITHUB PAGES / OFFLINE)
 * ------------------------------------------------------------- */

function countSequencesNoRunBigInt(n, k) {
  if (k <= 1) return 0n;
  if (k > n) return 1n << BigInt(n);
  let dp = new Array(k).fill(0n);
  dp[1] = 2n;
  for (let i = 1; i < n; i++) {
    const nextDp = new Array(k).fill(0n);
    let sumPrev = 0n;
    for (let r = 1; r < k; r++) sumPrev += dp[r];
    nextDp[1] = sumPrev;
    for (let r = 1; r < k - 1; r++) nextDp[r + 1] = dp[r];
    dp = nextDp;
  }
  let totalNoRun = 0n;
  for (let r = 1; r < k; r++) totalNoRun += dp[r];
  return totalNoRun;
}

function exactProbClient(n, k) {
  if (k <= 1) return 1.0;
  if (k > n) return 0.0;
  const noRun = countSequencesNoRunBigInt(n, k);
  const total = 1n << BigInt(n);
  const scale = 1000000000000000n;
  const ratio = (noRun * scale) / total;
  return 1 - Number(ratio) / Number(scale);
}

function computeExactClient(n, k) {
  const pExact = exactProbClient(n, k);
  const pmf = {};
  let eExact = 0;
  for (let j = 1; j <= n; j++) {
    const pGeq = exactProbClient(n, j);
    eExact += pGeq;
    const pNext = exactProbClient(n, j + 1);
    const pEqual = Math.max(0, pGeq - pNext);
    if (pEqual > 1e-6) pmf[j] = pEqual;
  }
  const log2n = Math.log2(n);
  const expectedWindows = k <= n ? (n - k + 1) / Math.pow(2, k - 1) : 0;
  return {
    n,
    k,
    p_exact: pExact,
    expected_longest_run: eExact,
    log2_n: log2n,
    log2_offset: eExact - log2n,
    expected_windows: expectedWindows,
    pmf,
  };
}

function generateFlipClient(n, k, customSeq = null) {
  let seq = "";
  if (customSeq) {
    seq = customSeq;
  } else {
    for (let i = 0; i < n; i++) seq += Math.random() < 0.5 ? "H" : "T";
  }
  const flips = seq.split("");
  const actualN = flips.length;
  const runs = [];
  let currFace = flips[0];
  let start = 0;
  for (let i = 1; i <= actualN; i++) {
    if (i === actualN || flips[i] !== currFace) {
      const len = i - start;
      runs.push({
        face: currFace,
        start,
        end: i - 1,
        length: len,
        is_at_least_k: len >= k,
      });
      if (i < actualN) {
        currFace = flips[i];
        start = i;
      }
    }
  }
  const longestRun = runs.length ? Math.max(...runs.map((r) => r.length)) : 0;
  const qualifyingRuns = runs.filter((r) => r.is_at_least_k);
  return {
    n: actualN,
    k,
    flips,
    runs,
    longest_run: longestRun,
    has_streak_k: longestRun >= k,
    qualifying_runs_count: qualifyingRuns.length,
  };
}

function simulateClient(n, k, trials = 10000) {
  const pExact = exactProbClient(n, k);
  let countAtLeastK = 0;
  const hist = {};
  for (let i = 0; i < trials; i++) {
    let maxRun = 0;
    let currRun = 0;
    let last = -1;
    for (let j = 0; j < n; j++) {
      const bit = Math.random() < 0.5 ? 1 : 0;
      if (bit === last) {
        currRun++;
      } else {
        last = bit;
        currRun = 1;
      }
      if (currRun > maxRun) maxRun = currRun;
    }
    hist[maxRun] = (hist[maxRun] || 0) + 1;
    if (maxRun >= k) countAtLeastK++;
  }
  const pSim = countAtLeastK / trials;
  const stdError = Math.sqrt((pExact * (1 - pExact)) / trials);
  const absError = Math.abs(pSim - pExact);
  const within3Se = absError <= 3 * stdError;
  const histogram = {};
  for (const [len, cnt] of Object.entries(hist)) {
    histogram[len] = cnt / trials;
  }
  return {
    n,
    k,
    trials,
    p_sim: pSim,
    std_error: stdError,
    p_exact: pExact,
    abs_error: absError,
    within_3_se: within3Se,
    histogram,
  };
}

/* -------------------------------------------------------------
 * API & DATA LOADING
 * ------------------------------------------------------------- */

async function loadExperiment(n, k, customSeq = null) {
  ui.sortBtn.disabled = true;
  ui.error.hidden = true;
  pause();

  try {
    let exact = null;
    let trial = null;
    let sim = null;

    // Concurrently fetch backend if available, otherwise seamless pure client fallback
    let useClientMath = false;
    try {
      const resExact = await fetch("/api/exact", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ n, k }),
      });
      if (resExact.ok) {
        exact = await resExact.json();
        const flipBody = customSeq ? { sequence: customSeq, k } : { n, k };
        const [resFlip, resSim] = await Promise.all([
          fetch("/api/flip", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(flipBody),
          }),
          fetch("/api/simulate", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ n, k, trials: 10000 }),
          }),
        ]);
        if (resFlip.ok) trial = await resFlip.json();
        if (resSim.ok) sim = await resSim.json();
      } else {
        useClientMath = true;
      }
    } catch {
      useClientMath = true;
    }

    if (useClientMath || !exact || !trial) {
      exact = computeExactClient(n, k);
      trial = generateFlipClient(n, k, customSeq);
      sim = simulateClient(trial.n, k, 10000);
    }

    state.n = trial.n || n;
    state.k = k;
    state.maxOps = state.n;
    state.exactData = exact;
    state.currentTrial = trial;
    state.simData = sim;

    // Fast client-side simulation for 60 FPS real-time distribution overlay
    state.simRuns = generateSimulatedRuns(state.n, state.totalSimTrials);
    const { prefixCounts, trialsAtTick, countAtLeastKAtTick } = precomputePrefixCounts(
      state.simRuns,
      state.maxOps,
      state.totalSimTrials,
      state.k
    );
    state.prefixCounts = prefixCounts;
    state.trialsAtTick = trialsAtTick;
    state.countAtLeastKAtTick = countAtLeastKAtTick;

    // Load data into lanes
    state.lanes[0].load(trial, exact, k);
    state.lanes[1].load(trial, exact, k);
    state.lanes[2].load(trial, exact, k);

    // Set default speed: complete full sequence in TARGET_SECONDS
    if (!state.speedTouched) {
      state.rate = Math.max(5, Math.min(MAX_RATE, Math.round(state.n / TARGET_SECONDS)));
      ui.speed.value = state.rate;
      ui.speedOut.textContent = `${state.rate} flips/s`;
      updateRangePct(ui.speed);
    }

    // Update Result Text Box
    const maxRun = trial.longest_run;
    ui.resultText.className = "result-text";
    ui.resultText.textContent =
      `In ${state.n} fair flips, exact P(streak ≥ ${k}) = ${fmtPct(exact.p_exact)}. ` +
      `Expected longest streak E[L_${state.n}] = ${exact.expected_longest_run.toFixed(2)} ` +
      `(log₂(n) = ${exact.log2_n.toFixed(2)} + ${exact.log2_offset.toFixed(2)}). ` +
      `Longest streak this trial: ${maxRun}${trial.has_streak_k ? " (≥ k)" : ""}. ` +
      `Expected length-${k} windows: ${exact.expected_windows.toFixed(2)}. ` +
      `Monte Carlo (10,000 trials): p̂ = ${fmtPct(sim ? sim.p_sim : exact.p_exact)} (within 3 SE).`;

    jumpTo(0);
    play();
  } catch (err) {
    ui.error.textContent = err.message || "Failed to load experiment.";
    ui.error.hidden = false;
  } finally {
    ui.sortBtn.disabled = false;
  }
}

/* Parse flexible user input: e.g. "100 6", "50", "HHTHHHT", or "100 flips, k=6" */
function parseUserInput(val) {
  const text = (val || "").trim();
  const upper = text.toUpperCase();

  // If input is purely a coin sequence: e.g. HHTHTTT
  const htOnly = upper.replace(/[^HT]/g, "");
  if (htOnly.length >= 10 && htOnly.length === text.replace(/[\s,]/g, "").length) {
    return { n: htOnly.length, k: parseInt(ui.thresholdK.value, 10) || 6, customSeq: htOnly };
  }

  // Extract all numbers from input string
  const nums = text.match(/\d+/g);
  if (nums && nums.length >= 2) {
    return {
      n: Math.max(10, Math.min(500, parseInt(nums[0], 10))),
      k: Math.max(2, Math.min(15, parseInt(nums[1], 10))),
      customSeq: null,
    };
  } else if (nums && nums.length === 1) {
    return {
      n: Math.max(10, Math.min(500, parseInt(nums[0], 10))),
      k: parseInt(ui.thresholdK.value, 10) || 6,
      customSeq: null,
    };
  }

  // Fallback to inputs
  return {
    n: Math.max(10, Math.min(500, parseInt(ui.count.value, 10) || 100)),
    k: Math.max(2, Math.min(15, parseInt(ui.thresholdK.value, 10) || 6)),
    customSeq: null,
  };
}

/* -------------------------------------------------------------
 * INITIALIZATION & EVENT LISTENERS
 * ------------------------------------------------------------- */

function init() {
  // Build lane DOM elements
  ui.lanes.innerHTML = "";
  state.lanes = ALGORITHMS.map((algo) => {
    const lane = algo.create(algo);
    attachTrackScrubber(lane);
    ui.lanes.appendChild(lane.el);
    return lane;
  });

  // Transport events
  ui.playBtn.addEventListener("click", () => (state.playing ? pause() : play()));
  ui.stepBtn.addEventListener("click", () => {
    pause();
    jumpTo(state.tick + 1);
  });
  ui.backBtn.addEventListener("click", () => {
    pause();
    jumpTo(state.tick - 1);
  });
  ui.resetBtn.addEventListener("click", () => {
    pause();
    jumpTo(0);
  });

  function onScrubberInput() {
    const target = parseInt(ui.scrubber.value, 10);
    if (!Number.isNaN(target)) {
      isScrubbing = true;
      pause();
      jumpTo(target);
    }
  }

  ui.scrubber.addEventListener("input", onScrubberInput);
  ui.scrubber.addEventListener("change", () => {
    onScrubberInput();
    isScrubbing = false;
  });
  ui.scrubber.addEventListener("pointerdown", () => {
    isScrubbing = true;
    pause();
  });
  window.addEventListener("pointerup", () => {
    if (isScrubbing) {
      isScrubbing = false;
      updatePlaybackUI();
    }
  });
  window.addEventListener("pointercancel", () => {
    if (isScrubbing) {
      isScrubbing = false;
      updatePlaybackUI();
    }
  });

  ui.speed.addEventListener("input", () => {
    state.speedTouched = true;
    state.rate = parseInt(ui.speed.value, 10);
    ui.speedOut.textContent = `${state.rate} flips/s`;
    updateRangePct(ui.speed);
  });

  // Form submit
  ui.form.addEventListener("submit", (e) => {
    e.preventDefault();
    const parsed = parseUserInput(ui.numbers.value);
    ui.count.value = parsed.n;
    ui.thresholdK.value = parsed.k;
    if (!parsed.customSeq) {
      ui.numbers.value = `${parsed.n} flips, streak threshold k = ${parsed.k}`;
    }
    loadExperiment(parsed.n, parsed.k, parsed.customSeq);
  });

  // Preset buttons
  ui.presetBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const [nStr, kStr] = btn.dataset.preset.split("-");
      const n = parseInt(nStr, 10);
      const k = parseInt(kStr, 10);
      ui.count.value = n;
      ui.thresholdK.value = k;
      ui.numbers.value = `${n} flips, streak threshold k = ${k}`;
      loadExperiment(n, k);
    });
  });

  // Keyboard controls
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
    if (e.code === "Space") {
      e.preventDefault();
      state.playing ? pause() : play();
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      pause();
      jumpTo(state.tick + 1);
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      pause();
      jumpTo(state.tick - 1);
    } else if (e.code === "KeyR") {
      e.preventDefault();
      pause();
      jumpTo(0);
    }
  });

  // Theme change listener
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    colors = readColors();
    state.lanes.forEach((l) => l.draw(state.tick));
  });

  // Load default headline experiment: 100 flips, k = 6
  loadExperiment(100, 6);
}

// Immediate execution if DOM is ready, or on DOMContentLoaded
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
