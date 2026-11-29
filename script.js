// ---------- Physics (same RK4 method as the Python script) ----------
const SIM_T = 8.0;   // seconds simulated
const DT = 0.001;    // time step (s)

const COLORS = {
  ink: "#10303A", teal: "#1F8A8A", amber: "#F2A33A", coral: "#E4572E",
  grid: "#E3EAEB", axis: "#B7C3C6", muted: "#5B6B70", box: "#FBE3BC"
};

const $ = (id) => document.getElementById(id);

let params, sim, traceCache, layout = {};
let tNow = 0, playing = true, lastTs = null;

function simulate(m, k, b, x0) {
  const n = Math.round(SIM_T / DT);
  const X = new Float64Array(n + 1);
  const V = new Float64Array(n + 1);
  X[0] = x0;
  V[0] = 0;
  const f = (x, v) => [v, -(b * v + k * x) / m];
  for (let i = 0; i < n; i++) {
    const x = X[i], v = V[i];
    const [k1x, k1v] = f(x, v);
    const [k2x, k2v] = f(x + 0.5 * DT * k1x, v + 0.5 * DT * k1v);
    const [k3x, k3v] = f(x + 0.5 * DT * k2x, v + 0.5 * DT * k2v);
    const [k4x, k4v] = f(x + DT * k3x, v + DT * k3v);
    X[i + 1] = x + (DT / 6) * (k1x + 2 * k2x + 2 * k3x + k4x);
    V[i + 1] = v + (DT / 6) * (k1v + 2 * k2v + 2 * k3v + k4v);
  }
  return { X, V };
}

// ---------- Helpers ----------
function readParams() {
  return {
    m: parseFloat($("m").value),
    k: parseFloat($("k").value),
    b: parseFloat($("b").value),
    x0: parseFloat($("x0").value) / 100  // slider is in cm, physics uses m
  };
}

function updateLabels(p) {
  $("mVal").textContent = p.m.toFixed(1) + " kg";
  $("kVal").textContent = p.k.toFixed(0) + " N/m";
  $("bVal").textContent = p.b.toFixed(1) + " N·s/m";
  $("x0Val").textContent = (p.x0 * 100).toFixed(0) + " cm";
}

function regime(z) {
  if (z === 0) return "undamped";
  if (Math.abs(z - 1) < 1e-9) return "critically damped";
  return z < 1 ? "underdamped" : "overdamped";
}

// Map simulation time / displacement (cm) to canvas pixels for the trace plot
function tx(t) {
  return layout.L + (t / SIM_T) * (layout.W - layout.L - layout.R);
}
function ty(xcm) {
  return layout.Tp + (layout.H - layout.Tp - layout.B) * (0.5 - xcm / (2 * layout.yMax));
}

// ---------- Drawing ----------
function buildTrace() {
  const c = $("traceCanvas");
  const W = c.width, H = c.height;
  const L = 52, R = 16, Tp = 14, B = 34;
  const yMax = Math.max(params.x0 * 100 * 1.15, 1);
  layout = { W, H, L, R, Tp, B, yMax };

  const off = document.createElement("canvas");
  off.width = W;
  off.height = H;
  const g = off.getContext("2d");
  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, W, H);
  g.font = "12px 'Segoe UI', Arial, sans-serif";

  // Horizontal gridlines and labels
  [-yMax, 0, yMax].forEach((v) => {
    const y = ty(v);
    g.strokeStyle = v === 0 ? COLORS.axis : COLORS.grid;
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(L, y);
    g.lineTo(W - R, y);
    g.stroke();
    g.fillStyle = COLORS.muted;
    g.textAlign = "right";
    g.textBaseline = "middle";
    g.fillText(v.toFixed(1), L - 6, y);
  });

  // Vertical gridlines and time labels
  g.textAlign = "center";
  g.textBaseline = "top";
  for (let t = 0; t <= SIM_T; t += 2) {
    const x = tx(t);
    g.strokeStyle = COLORS.grid;
    g.beginPath();
    g.moveTo(x, Tp);
    g.lineTo(x, H - B);
    g.stroke();
    g.fillStyle = COLORS.muted;
    g.fillText(t.toFixed(0), x, H - B + 6);
  }
  g.fillText("t (s)", W / 2, H - 14);

  // Y-axis label
  g.save();
  g.translate(14, H / 2);
  g.rotate(-Math.PI / 2);
  g.textAlign = "center";
  g.fillText("x (cm)", 0, 0);
  g.restore();

  // The displacement curve
  g.strokeStyle = COLORS.teal;
  g.lineWidth = 2;
  g.beginPath();
  for (let i = 0; i < sim.X.length; i += 4) {
    const X = tx(i * DT), Y = ty(sim.X[i] * 100);
    if (i === 0) g.moveTo(X, Y);
    else g.lineTo(X, Y);
  }
  g.stroke();
  return off;
}

function drawMass(i) {
  const c = $("massCanvas");
  const g = c.getContext("2d");
  const W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  g.fillStyle = "#ffffff";
  g.fillRect(0, 0, W, H);

  const xcm = sim.X[i] * 100;
  const groundY = 200, boxW = 72, boxH = 70, boxY = groundY - boxH;
  const wallX = 40, eqX = 330, pxPerCm = 6;
  const cx = eqX + xcm * pxPerCm;
  const boxL = cx - boxW / 2;

  // Equilibrium line
  g.setLineDash([5, 4]);
  g.strokeStyle = COLORS.muted;
  g.lineWidth = 1;
  g.beginPath();
  g.moveTo(eqX, boxY - 30);
  g.lineTo(eqX, groundY);
  g.stroke();
  g.setLineDash([]);
  g.fillStyle = COLORS.muted;
  g.font = "13px 'Segoe UI', Arial, sans-serif";
  g.textAlign = "center";
  g.textBaseline = "bottom";
  g.fillText("x = 0", eqX, boxY - 32);

  // Wall and ground
  g.fillStyle = "#DDE6E7";
  g.strokeStyle = COLORS.ink;
  g.lineWidth = 1.5;
  g.fillRect(wallX - 12, boxY - 40, 12, groundY - boxY + 40);
  g.strokeRect(wallX - 12, boxY - 40, 12, groundY - boxY + 40);
  g.beginPath();
  g.moveTo(wallX, groundY);
  g.lineTo(W - 10, groundY);
  g.stroke();

  // Spring (zigzag from wall to mass)
  const springY = boxY + 22;
  const sx = wallX, ex = boxL, n = 14, amp = 8;
  g.strokeStyle = COLORS.ink;
  g.lineWidth = 2;
  g.beginPath();
  g.moveTo(sx, springY);
  if (ex - sx > 30) {
    g.lineTo(sx + 10, springY);
    for (let s = 0; s < n; s++) {
      const xa = sx + 10 + ((ex - sx - 20) * (s + 0.5)) / n;
      const ya = springY + (s % 2 === 0 ? -amp : amp);
      g.lineTo(xa, ya);
    }
    g.lineTo(ex, springY);
  } else {
    g.lineTo(ex, springY);
  }
  g.stroke();

  // Damper (coral line)
  g.strokeStyle = COLORS.coral;
  g.lineWidth = 3;
  g.beginPath();
  g.moveTo(sx, boxY + 50);
  g.lineTo(ex, boxY + 50);
  g.stroke();

  // Mass block
  g.fillStyle = COLORS.box;
  g.strokeStyle = COLORS.ink;
  g.lineWidth = 2;
  g.fillRect(boxL, boxY, boxW, boxH);
  g.strokeRect(boxL, boxY, boxW, boxH);
  g.fillStyle = COLORS.ink;
  g.font = "italic bold 20px Georgia, serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText("m", cx, boxY + boxH / 2);

  // Displacement label
  g.fillStyle = COLORS.teal;
  g.font = "bold 14px 'Segoe UI', Arial, sans-serif";
  g.textAlign = "left";
  g.textBaseline = "top";
  g.fillText("x = " + (xcm >= 0 ? "+" : "") + xcm.toFixed(2) + " cm", 20, 16);
}

function updateReadout(i) {
  const p = params;
  const x = sim.X[i], v = sim.V[i];
  const E = 0.5 * p.m * v * v + 0.5 * p.k * x * x;
  const E0 = 0.5 * p.k * p.x0 * p.x0;
  const z = p.b / (2 * Math.sqrt(p.k * p.m));
  $("zeta").textContent = z.toFixed(2) + "  (" + regime(z) + ")";
  $("tNow").textContent = tNow.toFixed(2) + " s";
  $("xNow").textContent = (x >= 0 ? "+" : "") + (x * 100).toFixed(2) + " cm";
  $("vNow").textContent = (v >= 0 ? "+" : "") + v.toFixed(2) + " m/s";
  $("eNow").textContent = (E / E0).toFixed(2);
}

function draw() {
  const i = Math.min(Math.round(tNow / DT), sim.X.length - 1);
  drawMass(i);

  const c = $("traceCanvas");
  const g = c.getContext("2d");
  g.clearRect(0, 0, c.width, c.height);
  g.drawImage(traceCache, 0, 0);

  // Moving marker on the trace
  const X = tx(tNow), Y = ty(sim.X[i] * 100);
  g.strokeStyle = COLORS.amber;
  g.lineWidth = 1.5;
  g.beginPath();
  g.moveTo(X, layout.Tp);
  g.lineTo(X, layout.H - layout.B);
  g.stroke();
  g.fillStyle = COLORS.amber;
  g.beginPath();
  g.arc(X, Y, 4.5, 0, Math.PI * 2);
  g.fill();

  updateReadout(i);
}

// ---------- Rebuild when a slider moves ----------
function rebuild() {
  params = readParams();
  updateLabels(params);
  sim = simulate(params.m, params.k, params.b, params.x0);
  traceCache = buildTrace();
  tNow = 0;
}

// ---------- Animation loop ----------
function frame(ts) {
  if (lastTs === null) lastTs = ts;
  const dtReal = Math.min((ts - lastTs) / 1000, 0.05);
  lastTs = ts;
  if (playing) {
    tNow += dtReal;
    if (tNow >= SIM_T) tNow = 0;
  }
  draw();
  requestAnimationFrame(frame);
}

// ---------- Wire up controls ----------
["m", "k", "b", "x0"].forEach((id) => $(id).addEventListener("input", rebuild));

$("runBtn").addEventListener("click", () => {
  playing = !playing;
  $("runBtn").textContent = playing ? "Pause" : "Run";
});

$("resetBtn").addEventListener("click", () => {
  tNow = 0;
  playing = true;
  $("runBtn").textContent = "Pause";
});

rebuild();
requestAnimationFrame(frame);