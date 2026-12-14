/* DentaVision: looping schematic + live analysis
   The plate is built from the real ISBI 2015 annotations in data/landmarks.json. */
(() => {
  "use strict";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const SVGNS = "http://www.w3.org/2000/svg";
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  // ISBI 2015 landmark order
  const NAMES = [
    "Sella", "Nasion", "Orbitale", "Porion", "Subspinale (A point)", "Supramentale (B point)",
    "Pogonion", "Menton", "Gnathion", "Gonion", "Lower incisal incision", "Upper incisal incision",
    "Upper lip", "Lower lip", "Subnasale", "Soft-tissue pogonion", "Posterior nasal spine",
    "Anterior nasal spine", "Articulare",
  ];
  const L = { S: 0, N: 1, Or: 2, Po: 3, A: 4, B: 5, Pog: 6, Me: 7, Gn: 8, Go: 9, LIT: 10, UIT: 11,
    UL: 12, LL: 13, Sn: 14, sPog: 15, PNS: 16, ANS: 17, Ar: 18 };

  // How the tracing is drawn: anatomical outlines through the landmarks
  const TRACE = [
    { pts: ["S", "N"], kind: "line" },                                  // cranial base
    { pts: ["Ar", "Go", "Me", "Gn", "Pog", "B", "LIT"], kind: "curve" }, // mandible
    { pts: ["PNS", "ANS"], kind: "line" },                              // palatal plane
    { pts: ["ANS", "A", "UIT"], kind: "curve" },                        // anterior maxilla
    { pts: ["Sn", "UL", "LL", "sPog"], kind: "curve" },                 // soft-tissue profile
    { pts: ["Po", "Or"], kind: "line", dashed: true },                  // Frankfort horizontal
    { pts: ["S", "Ar"], kind: "line", dashed: true },
  ];
  const STEINER_KEYS = ["S", "N", "A", "B"];
  const NORMS = { SNA: [82, 2], SNB: [80, 2], ANB: [2, 2] };
  const CLASS_TEXT = {
    "Class I": "The upper and lower jaws sit in a balanced position (ANB between 0° and 4°).",
    "Class II": "The upper jaw sits ahead of the lower jaw (ANB above 4°).",
    "Class III": "The lower jaw sits ahead of the upper jaw (ANB below 0°).",
  };

  // ---------------------------------------------------------------- geometry helpers
  const el = (tag, attrs = {}, parent) => {
    const node = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (parent) parent.appendChild(node);
    return node;
  };
  const f = (n) => Math.round(n * 10) / 10;

  function curvePath(points) {
    // Catmull-Rom through all points, as cubic Béziers
    if (points.length < 3) return `M${points.map((p) => `${f(p[0])} ${f(p[1])}`).join(" L")}`;
    let d = `M${f(points[0][0])} ${f(points[0][1])}`;
    for (let i = 0; i < points.length - 1; i++) {
      const p0 = points[i - 1] || points[i], p1 = points[i], p2 = points[i + 1], p3 = points[i + 2] || p2;
      const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
      const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
      d += ` C${f(c1[0])} ${f(c1[1])} ${f(c2[0])} ${f(c2[1])} ${f(p2[0])} ${f(p2[1])}`;
    }
    return d;
  }
  const segmentPath = (seg, P) => {
    const pts = seg.pts.map((k) => P[L[k]]);
    return seg.kind === "curve" ? curvePath(pts) : `M${f(pts[0][0])} ${f(pts[0][1])} L${f(pts[1][0])} ${f(pts[1][1])}`;
  };
  const crossPath = ([x, y], r) => `M${f(x - r)} ${f(y)} H${f(x + r)} M${f(x)} ${f(y - r)} V${f(y + r)}`;

  function angleAt(v, p1, p2) {
    const a = [p1[0] - v[0], p1[1] - v[1]], b = [p2[0] - v[0], p2[1] - v[1]];
    const na = Math.hypot(...a), nb = Math.hypot(...b);
    if (!na || !nb) return 0;
    const c = Math.min(1, Math.max(-1, (a[0] * b[0] + a[1] * b[1]) / (na * nb)));
    return (Math.acos(c) * 180) / Math.PI;
  }
  function steiner(P) {
    const sna = angleAt(P[L.N], P[L.S], P[L.A]);
    const snb = angleAt(P[L.N], P[L.S], P[L.B]);
    const anb = sna - snb;
    return { SNA: sna, SNB: snb, ANB: anb, Class: anb < 0 ? "Class III" : anb > 4 ? "Class II" : "Class I" };
  }
  function arcPath(c, from, to, r) {
    const a1 = Math.atan2(from[1] - c[1], from[0] - c[0]);
    let a2 = Math.atan2(to[1] - c[1], to[0] - c[0]);
    let delta = a2 - a1;
    while (delta > Math.PI) delta -= 2 * Math.PI;
    while (delta < -Math.PI) delta += 2 * Math.PI;
    a2 = a1 + delta;
    const p = (a) => [c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)];
    const [x1, y1] = p(a1), [x2, y2] = p(a2);
    return `M${f(x1)} ${f(y1)} A${r} ${r} 0 0 ${delta > 0 ? 1 : 0} ${f(x2)} ${f(y2)}`;
  }

  // ---------------------------------------------------------------- data
  async function loadData() {
    const inline = document.getElementById("dataset");
    if (inline) return JSON.parse(inline.textContent);
    const res = await fetch("data/landmarks.json");
    return res.json();
  }

  // ---------------------------------------------------------------- plate
  const VIEW = { x: 440, y: 760, w: 1400, h: 1560 };
  const plate = $("#stage");
  const plateSvg = $("#plate-svg");
  let camera;
  const cameraFor = {};

  function buildPlate(data) {
    const M = data.mean;
    plateSvg.setAttribute("viewBox", `0 0 ${VIEW.w} ${VIEW.h}`);
    camera = el("g", { class: "camera" }, plateSvg);
    const world = el("g", { transform: `translate(${-VIEW.x} ${-VIEW.y})` }, camera);

    // Cloud: every annotated landmark, as zero-length round-capped segments in one path
    const cloud = el("g", { class: "layer l-cloud cloud" }, world);
    el("path", { d: data.points.flat().map(([x, y]) => `M${x} ${y}h0`).join("") }, cloud);

    // Observer disagreement rings (radius to scale: 10 px = 1 mm)
    const rings = el("g", { class: "layer l-rings rings" }, world);
    data.obs_mm_per.forEach((mm, i) => el("circle", { cx: M[i][0], cy: M[i][1], r: Math.max(6, mm * 10) }, rings));
    const top = data.obs_mm_per.map((mm, i) => [mm, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
    top.forEach(([mm, i], k) => {
      const [x, y] = M[i];
      const r = Math.max(6, mm * 10);
      const lx = i === L.Po ? x - r - 20 : x + r + 20;
      const anchor = i === L.Po ? "end" : "start";
      el("line", { x1: x + (anchor === "end" ? -r : r), y1: y, x2: lx + (anchor === "end" ? 8 : -8), y2: y, class: "leader layer l-rings" }, world);
      const t = el("text", { x: lx, y: y - 6, "text-anchor": anchor, class: "plate-label layer l-rings" }, world);
      el("tspan", { x: lx }, t).textContent = NAMES[i].replace(" (A point)", "").replace(" (B point)", "");
      el("tspan", { x: lx, dy: 34, class: "plate-label--muted" }, t).textContent = `${mm.toFixed(1)} mm apart`;
    });

    // Detection tolerance: 2% of the image in each axis
    const tol = el("g", { class: "layer l-tol tol" }, world);
    M.forEach(([x, y]) => el("ellipse", { cx: x, cy: y, rx: 0.02 * data.size[0], ry: 0.02 * data.size[1] }, tol));

    // Tracing
    const trace = el("g", { class: "layer l-trace trace" }, world);
    TRACE.forEach((seg, i) => {
      const p = el("path", { d: segmentPath(seg, M), class: seg.dashed ? "dashed fade" : "draw", pathLength: 1 }, trace);
      p.style.setProperty("--i", i);
    });
    const S = M[L.S];
    const sella = el("path", { d: `M${S[0] - 46} ${S[1] - 18} A46 46 0 0 0 ${S[0] + 46} ${S[1] - 18}`, class: "draw", pathLength: 1 }, trace);
    sella.style.setProperty("--i", TRACE.length);
    const Po = M[L.Po];
    const ear = el("path", { d: `M${Po[0] + 34} ${Po[1]} A34 34 0 1 1 ${Po[0] + 33.9} ${Po[1] - 2}`, class: "draw", pathLength: 1 }, trace);
    ear.style.setProperty("--i", TRACE.length + 1);

    // Landmark crosses
    const marks = el("g", { class: "layer l-marks marks" }, world);
    M.forEach((p, i) => {
      const m = el("path", { d: crossPath(p, 14), class: "mark" }, marks);
      m.style.setProperty("--i", i);
    });

    // Short names (hero): placed outward from the centroid so they never sit on the lines
    const cx = M.reduce((a, p) => a + p[0], 0) / M.length, cy = M.reduce((a, p) => a + p[1], 0) / M.length;
    const SHORT = { S: "S", N: "N", Or: "Or", Po: "Po", A: "A", B: "B", Me: "Me", Go: "Go", Ar: "Ar", ANS: "ANS", PNS: "PNS", Sn: "Sn", sPog: "Pog′" };
    const names = el("g", { class: "layer l-names names" }, world);
    Object.entries(SHORT).forEach(([key, label]) => {
      const [x, y] = M[L[key]];
      const a = Math.atan2(y - cy, x - cx);
      const t = el("text", { x: x + Math.cos(a) * 40, y: y + Math.sin(a) * 40 + 9, "text-anchor": Math.cos(a) < -0.3 ? "end" : Math.cos(a) > 0.3 ? "start" : "middle" }, names);
      t.textContent = label;
    });

    // Numbers (model slide)
    const nums = el("g", { class: "layer l-nums nums" }, world);
    const offsets = { 10: [-46, 4], 11: [22, 30], 8: [24, 20], 6: [24, 4], 7: [-40, 34], 15: [24, 18], 12: [22, -10], 13: [22, 8], 14: [22, -8], 4: [-44, 6], 17: [-12, -24], 5: [-44, 6] };
    M.forEach(([x, y], i) => {
      const [dx, dy] = offsets[i] || [20, -14];
      const t = el("text", { x: x + dx, y: y + dy }, nums);
      t.textContent = String(i + 1);
    });

    // Steiner construction
    const st = el("g", { class: "layer l-steiner steiner" }, world);
    const [sS, sN, sA, sB] = STEINER_KEYS.map((k) => M[L[k]]);
    el("path", { d: `M${sS[0]} ${sS[1]} L${sN[0]} ${sN[1]} L${sA[0]} ${sA[1]}`, class: "s-line" }, st);
    el("path", { d: `M${sN[0]} ${sN[1]} L${sB[0]} ${sB[1]}`, class: "s-line" }, st);
    el("path", { d: arcPath(sN, sS, sA, 120), class: "s-arc" }, st);
    el("path", { d: arcPath(sN, sS, sB, 190), class: "s-arc" }, st);
    STEINER_KEYS.forEach((k) => {
      const [x, y] = M[L[k]];
      el("path", { d: crossPath([x, y], 16), class: "s-line" }, st);
      const off = { S: [-34, -24], N: [26, -22], A: [30, 14], B: [30, 14] }[k];
      const t = el("text", { x: x + off[0], y: y + off[1], class: "s-letter", "text-anchor": k === "S" ? "end" : "start" }, st);
      t.textContent = k;
    });
    const a1 = el("text", { x: sN[0] - 150, y: sN[1] + 150, class: "s-angle", "text-anchor": "end" }, st);
    a1.textContent = `SNA ${data.sna.toFixed(1)}°`;
    const a2 = el("text", { x: sN[0] - 190, y: sN[1] + 240, class: "s-angle", "text-anchor": "end" }, st);
    a2.textContent = `SNB ${data.snb.toFixed(1)}°`;

    // Camera framings (world coords → plate)
    const fit = (keys, pad, maxScale) => {
      const pts = keys.map((k) => M[L[k]]);
      const xs = pts.map((p) => p[0] - VIEW.x), ys = pts.map((p) => p[1] - VIEW.y);
      const x0 = Math.min(...xs) - pad, x1 = Math.max(...xs) + pad, y0 = Math.min(...ys) - pad, y1 = Math.max(...ys) + pad;
      const s = Math.min(VIEW.w / (x1 - x0), VIEW.h / (y1 - y0), maxScale);
      const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
      return `translate(${f(VIEW.w / 2 - s * cx)}px, ${f(VIEW.h / 2 - s * cy)}px) scale(${f(s * 1000) / 1000})`;
    };
    const allKeys = Object.keys(L);
    cameraFor.hero = fit(allKeys, 150, 1.4);
    cameraFor.problem = fit(allKeys, 170, 1.4);
    cameraFor.data = "none";                 // pull back to show the whole cloud
    cameraFor.model = fit(allKeys, 150, 1.4);
    cameraFor.results = fit(allKeys, 150, 1.4);
    cameraFor.steiner = fit(["S", "N", "A", "B"], 170, 1.45);
    cameraFor.app = "none";
  }

  function setPlateState(state) {
    plate.dataset.state = state;
    if (camera) camera.style.transform = cameraFor[state] || "none";
  }

  // ---------------------------------------------------------------- looping player
  // The schematic plays like a short film on an endless loop. It pauses when the tab or the
  // schematic is out of view, when an X-ray is open, and never starts by itself under reduced motion.
  const SCENES = [
    { state: "hero", ms: 7000, title: "Average tracing", caption: "The average tracing of 400 patients from the ISBI 2015 dataset." },
    { state: "problem", ms: 6500, title: "Expert disagreement", caption: "Two specialists traced the same X-rays and landed 2.15 mm apart on average. Rings are drawn to scale." },
    { state: "data", ms: 6000, title: "The dataset", caption: "All 7,600 hand-placed landmarks in the dataset. The spread is anatomy, not noise." },
    { state: "model", ms: 5500, title: "19 landmarks", caption: "From one X-ray, the model predicts all 19 landmarks at once: 38 coordinates." },
    { state: "results", ms: 5500, title: "Detection radius", caption: "A prediction counts as found inside this radius: 2% of the image size." },
    { state: "steiner", ms: 7000, title: "Steiner angles", caption: "SNA 82.7°, SNB 80.4°, ANB 2.3°: the mean Steiner angles across the dataset." },
  ];
  const player = { i: 0, t0: 0, elapsed: 0, playing: false, raf: 0, userPaused: reducedMotion.matches, offscreen: false };
  let fills = [];

  function showScene(i) {
    player.i = i;
    const scene = SCENES[i];
    if (scene.state === "hero") {
      plate.classList.remove("is-drawn");
      void plate.getBoundingClientRect();           // restart the drawing
      requestAnimationFrame(() => plate.classList.add("is-drawn"));
    }
    setPlateState(scene.state);
    $("#scene-caption").textContent = scene.caption;
    fills.forEach((fill, k) => fill.style.setProperty("--p", k < i ? 1 : 0));
    $$("#timeline button").forEach((btn, k) => btn.toggleAttribute("aria-current", k === i));
    player.elapsed = 0;
    player.t0 = performance.now();
  }

  function tick(now) {
    if (!player.playing) return;
    const scene = SCENES[player.i];
    const t = player.elapsed + (now - player.t0);
    fills[player.i].style.setProperty("--p", Math.min(1, t / scene.ms));
    if (t >= scene.ms) showScene((player.i + 1) % SCENES.length);
    player.raf = requestAnimationFrame(tick);
  }

  function syncPlayer() {
    const shouldPlay = !player.userPaused && !player.offscreen && !document.hidden && document.body.dataset.mode === "intro";
    if (shouldPlay && !player.playing) {
      player.playing = true;
      player.t0 = performance.now();
      player.raf = requestAnimationFrame(tick);
    } else if (!shouldPlay && player.playing) {
      player.playing = false;
      cancelAnimationFrame(player.raf);
      player.elapsed += performance.now() - player.t0;
    }
    const btn = $("#play");
    btn.dataset.paused = String(player.userPaused);
    btn.setAttribute("aria-label", player.userPaused ? "Play animation" : "Pause animation");
  }

  function setupPlayer() {
    $("#timeline").innerHTML = SCENES.map((s, i) =>
      `<li><button type="button" aria-label="Scene ${i + 1} of ${SCENES.length}: ${s.title}"><span class="fill"></span></button></li>`).join("");
    fills = $$("#timeline .fill");
    $$("#timeline button").forEach((btn, i) => btn.addEventListener("click", () => {
      showScene(i);
      if (player.playing) player.t0 = performance.now();
    }));
    $("#play").addEventListener("click", () => { player.userPaused = !player.userPaused; syncPlayer(); });
    document.addEventListener("visibilitychange", syncPlayer);
    new IntersectionObserver(([entry]) => { player.offscreen = !entry.isIntersecting; syncPlayer(); }, { threshold: 0.2 }).observe(plate);
    showScene(0);
    syncPlayer();
  }

  // ---------------------------------------------------------------- live analysis
  const app = { live: false, data: null, image: null, file: null, landmarks: null, result: null, size: null };

  async function checkModel() {
    const status = $("#model-status");
    try {
      const res = await fetch("api/health", { cache: "no-store" });
      if (!res.ok) throw new Error(res.status);
      const j = await res.json();
      app.live = !!j.model_loaded;
    } catch { app.live = false; }
    status.dataset.mode = app.live ? "live" : "demo";
    status.textContent = app.live ? "Model connected" : "Demo mode: no model connected";
  }

  function showError(msg) {
    const e = $("#upload-error");
    e.textContent = msg;
    e.hidden = !msg;
  }

  async function handleFile(file) {
    showError("");
    if (!file) return;
    const okType = /^image\/(png|jpe?g|bmp|x-ms-bmp)$/.test(file.type) || /\.(png|jpe?g|bmp)$/i.test(file.name);
    if (!okType) { showError(`“${file.name}” isn’t a PNG, JPG or BMP. Export the cephalogram in one of those formats and try again.`); return; }

    const url = URL.createObjectURL(file);
    const img = new Image();
    try {
      await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = reject; img.src = url; });
    } catch {
      showError(`“${file.name}” couldn’t be opened as an image. Export it again as PNG, JPG or BMP.`);
      URL.revokeObjectURL(url);
      return;
    }
    const w = img.naturalWidth, h = img.naturalHeight;
    let landmarks, result = null;

    if (app.live) {
      $("#dropzone").classList.add("is-busy");
      $("#dropzone .dropzone-title").textContent = "Locating landmarks";
      try {
        const body = new FormData();
        body.append("file", file);
        const res = await fetch("api/analyse", { method: "POST", body });
        const j = await res.json();
        if (!res.ok) throw new Error(j.detail || "The model couldn’t read this image.");
        landmarks = j.landmarks;
        result = j.steiner || null;
      } catch (err) {
        $("#dropzone").classList.remove("is-busy");
        $("#dropzone .dropzone-title").textContent = "Drop a cephalogram here";
        showError(`${err.message} Check the server log, or try another export.`);
        return;
      }
    } else {
      // Demo: the dataset’s mean landmarks, scaled to this image
      const [W, H] = app.data.size;
      landmarks = app.data.mean.map(([x, y]) => [x * (w / W), y * (h / H)]);
    }

    app.file = file; app.image = img; app.size = [w, h]; app.landmarks = landmarks;
    app.result = result && result.Class ? result : steiner(landmarks);
    renderResult(url);
  }

  function renderResult(url) {
    const [w, h] = app.size, P = app.landmarks, R = app.result;
    const film = $("#film");
    const xray = $("#xray");
    xray.src = url;
    xray.alt = `Uploaded cephalogram ${app.file.name}, with the tracing drawn over it`;

    const svg = $("#overlay");
    svg.innerHTML = "";
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
    const unit = Math.min(w, h) / 512;
    let i = 0;
    const all = el("g", { class: "o-extra" }, svg);
    TRACE.forEach((seg) => {
      const p = el("path", { d: segmentPath(seg, P), class: `o-trace ${seg.dashed ? "dashed pop" : "draw"}`, pathLength: 1 }, all);
      p.style.setProperty("--i", i++);
    });
    const core = el("g", {}, svg);
    const sLine = el("path", { d: `M${f(P[L.S][0])} ${f(P[L.S][1])} L${f(P[L.N][0])} ${f(P[L.N][1])} L${f(P[L.A][0])} ${f(P[L.A][1])}`, class: "o-steiner draw", pathLength: 1 }, core);
    sLine.style.setProperty("--i", 0);
    const bLine = el("path", { d: `M${f(P[L.N][0])} ${f(P[L.N][1])} L${f(P[L.B][0])} ${f(P[L.B][1])}`, class: "o-steiner draw", pathLength: 1 }, core);
    bLine.style.setProperty("--i", 2);
    P.forEach((p, k) => {
      const isCore = STEINER_KEYS.some((key) => L[key] === k);
      const m = el("path", { d: crossPath(p, 7 * unit), class: "o-mark pop" }, isCore ? core : all);
      m.style.setProperty("--i", k);
    });
    STEINER_KEYS.forEach((key) => {
      const [x, y] = P[L[key]];
      const t = el("text", { x: x + 12 * unit, y: y - 8 * unit, class: "o-label pop", "font-size": 15 * unit }, core);
      t.style.setProperty("--i", 19);
      t.textContent = key;
    });

    // Readout
    $("#demo-note").hidden = app.live;
    $("#class-name").textContent = R.Class;
    $("#class-meaning").textContent = CLASS_TEXT[R.Class];
    $("#angles-body").innerHTML = ["SNA", "SNB", "ANB"].map((k) => {
      const [m, sd] = NORMS[k], v = R[k];
      const status = v < m - sd ? "Below norm" : v > m + sd ? "Above norm" : "Within norm";
      return `<tr><th scope="row">${k}</th><td class="num"><span class="measured">${v.toFixed(1)}°</span></td>
        <td class="num">${m}° ± ${sd}°</td><td class="${status === "Within norm" ? "status-in" : "status-out"}">${status}</td></tr>`;
    }).join("");
    $("#coords-body").innerHTML = P.map(([x, y], k) =>
      `<tr><td>${NAMES[k]}</td><td class="num">${Math.round(x)}</td><td class="num">${Math.round(y)}</td></tr>`).join("");

    film.classList.toggle("show-all", $("#show-all").checked);
    film.classList.remove("is-drawn");
    setMode("result");
    $("#dropzone").classList.remove("is-busy");
    $("#dropzone .dropzone-title").textContent = "Drop a cephalogram here";
    requestAnimationFrame(() => requestAnimationFrame(() => film.classList.add("is-drawn")));
    $("#result-status").textContent = `Tracing ready${app.live ? "" : " (demo)"}: ${R.Class}, ANB ${R.ANB.toFixed(1)} degrees.`;
    $("#class-name").focus({ preventScroll: true });
    if (window.matchMedia("(max-width: 900px)").matches) film.scrollIntoView({ block: "start", behavior: reducedMotion.matches ? "auto" : "smooth" });
  }

  function setMode(mode) {
    const result = mode === "result";
    document.body.dataset.mode = mode;
    $(".intro").hidden = result;
    $("#readout").hidden = !result;
    $("#stage").hidden = result;
    $("#film").hidden = !result;
    syncPlayer();
  }

  function download(name, blob) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
  }
  const stem = () => app.file.name.replace(/\.[^.]+$/, "");

  function exportPng() {
    const [w, h] = app.size, P = app.landmarks;
    const c = document.createElement("canvas");
    c.width = w; c.height = h;
    const ctx = c.getContext("2d");
    ctx.drawImage(app.image, 0, 0, w, h);
    const unit = Math.min(w, h) / 512;
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    const stroke = (d, color, width, dash = []) => {
      ctx.setLineDash(dash.map((v) => v * unit));
      ctx.strokeStyle = color; ctx.lineWidth = width * unit; ctx.stroke(new Path2D(d));
    };
    if ($("#show-all").checked) TRACE.forEach((seg) => stroke(segmentPath(seg, P), "rgba(236,237,233,.92)", seg.dashed ? 1.1 : 1.6, seg.dashed ? [4, 5] : []));
    stroke(`M${P[L.S]} L${P[L.N]} L${P[L.A]} M${P[L.N]} L${P[L.B]}`.replace(/,/g, " "), "#A2CFBD", 2.2);
    P.forEach((p, k) => {
      if (!$("#show-all").checked && !STEINER_KEYS.some((key) => L[key] === k)) return;
      stroke(crossPath(p, 7 * unit), "#A2CFBD", 1.8);
    });
    ctx.font = `700 ${15 * unit}px "Public Sans", sans-serif`;
    STEINER_KEYS.forEach((key) => {
      const [x, y] = P[L[key]];
      ctx.lineWidth = 4 * unit; ctx.strokeStyle = "rgba(10,12,12,.75)"; ctx.setLineDash([]);
      ctx.strokeText(key, x + 12 * unit, y - 8 * unit);
      ctx.fillStyle = "#F4F5F1"; ctx.fillText(key, x + 12 * unit, y - 8 * unit);
    });
    c.toBlob((blob) => download(`${stem()}_tracing.png`, blob), "image/png");
  }

  function exportJson() {
    const R = app.result;
    const report = {
      file: app.file.name,
      image_size_px: { width: app.size[0], height: app.size[1] },
      mode: app.live ? "model" : "demo (dataset mean landmarks, not a prediction)",
      landmarks_px: Object.fromEntries(app.landmarks.map(([x, y], k) => [NAMES[k], { x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10 }])),
      steiner_deg: { SNA: +R.SNA.toFixed(2), SNB: +R.SNB.toFixed(2), ANB: +R.ANB.toFixed(2) },
      skeletal_class: R.Class,
    };
    download(`${stem()}_steiner.json`, new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }));
  }

  function setupApp() {
    const input = $("#file-input"), zone = $("#dropzone");
    input.addEventListener("change", () => handleFile(input.files[0]));
    ["dragenter", "dragover"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.add("is-over"); }));
    ["dragleave", "drop"].forEach((t) => zone.addEventListener(t, (e) => { e.preventDefault(); zone.classList.remove("is-over"); }));
    zone.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
    $("#show-all").addEventListener("change", (e) => $("#film").classList.toggle("show-all", e.target.checked));
    $("#download-png").addEventListener("click", exportPng);
    $("#download-json").addEventListener("click", exportJson);
    $("#reset").addEventListener("click", () => {
      setMode("intro");
      input.value = "";
      input.focus();
    });
    checkModel();
  }

  // ---------------------------------------------------------------- boot
  loadData().then((data) => {
    app.data = data;
    buildPlate(data);
    setupPlayer();
    setupApp();
  });
})();
