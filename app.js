/* ==========================================================================
   ChainV — Interactive Visuals, Playground, Pareto Charts & Ablation Views
   ========================================================================== */
(() => {
  const DATA = window.CHAINV_DATA;
  if (!DATA) return;

  // ---------- Mobile Menu ----------
  const navMenuBtn = document.getElementById("navMenuBtn");
  const mobileDrawer = document.getElementById("mobileDrawer");
  if (navMenuBtn && mobileDrawer) {
    navMenuBtn.addEventListener("click", () => {
      const open = mobileDrawer.classList.toggle("open");
      navMenuBtn.setAttribute("aria-expanded", String(open));
    });
    mobileDrawer.querySelectorAll("a").forEach((a) =>
      a.addEventListener("click", () => {
        mobileDrawer.classList.remove("open");
        navMenuBtn.setAttribute("aria-expanded", "false");
      })
    );
  }

  // ---------- 1. Hero Mode Switch (Default CoT vs ChainV) ----------
  const heroTraceBox = document.getElementById("heroTraceBox");
  const heroMiniStats = document.getElementById("heroMiniStats");
  const heroModeBtns = document.querySelectorAll("#heroModeSwitch .mode-btn");

  const HERO_MODES = {
    base: {
      html: `
        <p style="margin:0 0 8px;"><strong>&lt;think&gt;</strong> The triangle is a right triangle with a 60° angle. Let's find ∠BCH...</p>
        <p style="margin:0 0 8px;"><span class="trace-wait">&lt;wait&gt;</span> Is FG parallel to DE? Let me re-check the angle relation... <span class="trace-wait">&lt;wait&gt;</span> Maybe ∠CAG is 120°? No, <span class="trace-wait">&lt;wait&gt;</span> let's reconsider from the start without re-checking the diagram...</p>
        <p style="margin:0; color:var(--text-muted); font-size:0.78rem;">Repeats <strong>11.7 &lt;wait&gt; loops</strong> on average — zero new visual evidence injected.</p>
      `,
      stats: [
        { val: "989", lbl: "Output Tokens", cls: "" },
        { val: "2.8 s", lbl: "Latency / Sample", cls: "" },
        { val: "73.1%", lbl: "MathVista Acc", cls: "" }
      ]
    },
    chainv: {
      html: `
        <p style="margin:0 0 6px;"><strong>&lt;think&gt;</strong> First, the triangle is a right triangle with a 60° angle. Let's get ∠ABC.</p>
        <span class="trace-hint">Hold on, the <strong>{high quality}</strong> highlight location in the second image is {&lt;triangle&gt;(167,6), (104,6), (167,41)&lt;/triangle&gt;}</span>
        <p style="margin:6px 0 0;">→ ∠A = 60°, ∠ACB = 90°, so ∠ABC = 30°. Grounded directly in the diagram → <strong>∠BCH = 30°</strong> <strong>&lt;/think&gt;</strong></p>
      `,
      stats: [
        { val: "705", lbl: "Tokens (−28.7%)", cls: "val-blue" },
        { val: "1.6 s", lbl: "Latency (−42.9%)", cls: "val-emerald" },
        { val: "76.9%", lbl: "Accuracy (+3.8)", cls: "val-coral" }
      ]
    }
  };

  function renderHeroMode(mode) {
    const cfg = HERO_MODES[mode];
    if (!cfg || !heroTraceBox || !heroMiniStats) return;
    heroTraceBox.innerHTML = cfg.html;
    heroMiniStats.innerHTML = cfg.stats
      .map(
        (s) => `
      <div class="mini-stat">
        <div class="mini-stat-val ${s.cls}">${s.val}</div>
        <div class="mini-stat-lbl">${s.lbl}</div>
      </div>`
      )
      .join("");
  }

  heroModeBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      heroModeBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderHeroMode(btn.dataset.mode);
    });
  });
  renderHeroMode("chainv");

  // ---------- 2. Interactive 4-Stage Method Explorer ----------
  const STAGES = [
    {
      title: "Stage 1 · Visual Assistant & Coarse Patch Selection",
      body: "ChainV pairs the original image with a lightweight OCR-recognized visual assistant (PaddleOCR 3.0) so embedded labels, formulas, and angle annotations become explicit visual tokens H_o. At each pause, ChainV averages cross-attention over the recent reasoning sentence (N_a tokens) and selects the top-k = 3 most relevant patches — preserving timeliness while suppressing single-token noise.",
      eqKicker: "Equations (3) – (5)",
      eqs: [
        "A_o^(i) = T^(i) (H_o)^T",
        "A = (1 / N_a) Σ_{i=1}^{N_a} A_o^(i)",
        "I = TopK(A, k),  k = 3 (default)"
      ]
    },
    {
      title: "Stage 2 · Atomic Visual Hint Primitives",
      body: "Single coarse patches can span overlapping edges or labels. ChainV constructs three interpretable geometric primitives from I: a Line (via PCA dominant eigenvector), a Triangle (largest inscribed triangle in the convex hull), and a Box (minimum enclosing bounding rectangle). The optimal hint R* maximizes a coverage–compactness objective so diffuse boxes cannot win by area alone and thin lines cannot win by noise alone.",
      eqKicker: "Equations (6) – (8)",
      eqs: [
        "D = eigvec_max(Cov(P))   [PCA Line]",
        "R* = argmax_{R ∈ H} Σ_{(x,y)∈M_R} Ã(x,y) − λ·|M_R|/|Ω|",
        "J(R) = |M_R| · (ā_R − λ/|Ω|),  λ = 1"
      ]
    },
    {
      title: "Stage 3 · Consistency-Based Reliability Scoring",
      body: "High aggregate attention does not guarantee stable focus across individual answer tokens. ChainV normalizes each answer token's pixel-level attention inside M_R and sums pairwise Pearson correlations across tokens. Ranking the three candidates yields ordinal linguistic labels — high, medium, or low — which MLLMs interpret far more effectively than raw numeric scores (Table 7).",
      eqKicker: "Equations (9) – (11)",
      eqs: [
        "â_R^(i) = A_pixel^(i)(x,y) / (Σ M_R + ε)",
        "C_R = Σ_{i < j} ρ_p(â^(i), â^(j))",
        "Rank(C_R) → { high, medium, low }"
      ]
    },
    {
      title: "Stage 4 · Bernoulli Stochastic Hint Injection",
      body: "Instead of interrupting every <wait> token, ChainV decides probabilistically using a fast-to-slow linear annealing schedule p_inject(t). Early pauses receive aggressive visual anchoring when context is sparse; late pauses taper off smoothly. Triggered by 'Hold on,', the structured hint injects exact pixel coordinates and reliability without touching model weights.",
      eqKicker: "Equation (12) · Structured Interface",
      eqs: [
        "p_inject(t) = p_max − ((p_max − p_min) / T) · t",
        "Inject: \"Hold on, the {quality} highlight location in the",
        "second image is {<hint_type> coords </hint_type>}.\""
      ]
    }
  ];

  const stageTabs = document.querySelectorAll("#stagesNav .stage-tab");
  const stageDetailCard = document.getElementById("stageDetailCard");

  function renderStage(idx) {
    const s = STAGES[idx];
    if (!s || !stageDetailCard) return;
    stageDetailCard.innerHTML = `
      <div>
        <h3>${s.title}</h3>
        <p>${s.body}</p>
      </div>
      <div class="eq-box">
        <span class="eq-kicker">${s.eqKicker}</span>
        ${s.eqs.map((e) => `<div>${e}</div>`).join("")}
      </div>
    `;
  }

  stageTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      stageTabs.forEach((t) => t.classList.toggle("active", t === tab));
      renderStage(Number(tab.dataset.stage));
    });
  });
  renderStage(0);

  // ---------- 3. Interactive Demo A: Atomic Visual Hint Selector ----------
  // Realistic normalized attention coverage & area ratios matching the paper's behavior:
  // At lambda = 0, Box has highest raw coverage (0.71) > Triangle (0.64) > Line (0.41)
  // At lambda = 1, J(R) = coverage - lambda * areaRatio:
  //   Triangle: 0.64 - 1.0*0.14 = 0.50 (Winner!)
  //   Line:     0.41 - 1.0*0.04 = 0.37
  //   Box:      0.71 - 1.0*0.34 = 0.37
  // At lambda >= 1.8, compact Line wins!
  const PRIMS = {
    line: {
      name: "Line",
      tag: "line",
      coverage: 0.44,
      area: 0.04,
      reliability: "medium",
      coords: "(43, 108), (141, 108)",
      color: "#D44937"
    },
    triangle: {
      name: "Triangle",
      tag: "triangle",
      coverage: 0.66,
      area: 0.14,
      reliability: "high",
      coords: "(167, 6), (104, 6), (167, 41)",
      color: "#178764"
    },
    box: {
      name: "Box",
      tag: "box",
      coverage: 0.72,
      area: 0.34,
      reliability: "low",
      coords: "(98, 6), (172, 112)",
      color: "#2762CF"
    }
  };

  let forcedPrim = "auto";
  const geoStage = document.getElementById("geoStage");
  const lambdaSlider = document.getElementById("lambdaSlider");
  const lambdaVal = document.getElementById("lambdaVal");
  const primScoreBars = document.getElementById("primScoreBars");
  const injectedPrompt = document.getElementById("injectedPrompt");
  const primBtns = document.querySelectorAll("#primitivePills .prim-btn");

  function renderAtomicDemo() {
    if (!geoStage || !lambdaSlider) return;
    const lam = Number(lambdaSlider.value);
    lambdaVal.textContent = lam.toFixed(1);

    const scores = {};
    let bestKey = "triangle";
    let bestScore = -Infinity;
    Object.entries(PRIMS).forEach(([k, p]) => {
      const s = p.coverage - lam * p.area;
      scores[k] = s;
      if (s > bestScore) {
        bestScore = s;
        bestKey = k;
      }
    });

    const activeKey = forcedPrim === "auto" ? bestKey : forcedPrim;
    const active = PRIMS[activeKey];

    // Draw crisp SVG geometry diagram (Fig. 2a style: parallel lines DE, FG + right triangle ABC + attention heatmap)
    geoStage.innerHTML = `
      <svg viewBox="0 0 380 185" width="100%" aria-label="Interactive geometry diagram with atomic visual hints">
        <defs>
          <radialGradient id="attHeat1" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="#24B084" stop-opacity="0.45"/>
            <stop offset="65%" stop-color="#24B084" stop-opacity="0.16"/>
            <stop offset="100%" stop-color="#24B084" stop-opacity="0"/>
          </radialGradient>
          <radialGradient id="attHeat2" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="#E55B48" stop-opacity="0.35"/>
            <stop offset="100%" stop-color="#E55B48" stop-opacity="0"/>
          </radialGradient>
        </defs>
        <!-- Subtle coordinate grid -->
        <g stroke="#E3E7F0" stroke-width="1">
          <line x1="0" y1="45" x2="380" y2="45"/><line x1="0" y1="95" x2="380" y2="95"/><line x1="0" y1="145" x2="380" y2="145"/>
          <line x1="95" y1="0" x2="95" y2="185"/><line x1="190" y1="0" x2="190" y2="185"/><line x1="285" y1="0" x2="285" y2="185"/>
        </g>

        <!-- Simulated attention blobs on top-k patches -->
        <circle cx="215" cy="70" r="52" fill="url(#attHeat1)"/>
        <circle cx="155" cy="140" r="34" fill="url(#attHeat2)"/>

        <!-- Base Geometry Problem (Right triangle + parallel lines DE & FG) -->
        <line x1="42" y1="74" x2="338" y2="74" stroke="#3F4759" stroke-width="1.8"/>
        <line x1="42" y1="142" x2="338" y2="142" stroke="#3F4759" stroke-width="1.8"/>
        <polygon points="150,74 268,28 268,142" fill="none" stroke="#111622" stroke-width="2" stroke-linejoin="round"/>
        <line x1="126" y1="142" x2="268" y2="28" stroke="#111622" stroke-width="1.7" stroke-dasharray="4 3"/>

        <!-- Vertex labels -->
        <g font-family="JetBrains Mono, monospace" font-size="11" fill="#3F4759" font-weight="600">
          <text x="275" y="28">B</text>
          <text x="142" y="68">C</text>
          <text x="30" y="78">D</text>
          <text x="344" y="78">E</text>
          <text x="30" y="146">F</text>
          <text x="344" y="146">G</text>
          <text x="274" y="154">A</text>
          <text x="208" y="68">H</text>
        </g>

        <!-- Highlighted Atomic Hint Overlay -->
        ${
          activeKey === "triangle"
            ? `<polygon points="150,74 268,28 268,142" fill="rgba(23,135,100,0.18)" stroke="#178764" stroke-width="3" stroke-linejoin="round"/>
               <circle cx="150" cy="74" r="4.5" fill="#178764"/><circle cx="268" cy="28" r="4.5" fill="#178764"/><circle cx="268" cy="142" r="4.5" fill="#178764"/>`
            : ""
        }
        ${
          activeKey === "line"
            ? `<line x1="88" y1="142" x2="280" y2="142" stroke="#D44937" stroke-width="4.5" stroke-linecap="round"/>
               <circle cx="88" cy="142" r="4.5" fill="#D44937"/><circle cx="280" cy="142" r="4.5" fill="#D44937"/>`
            : ""
        }
        ${
          activeKey === "box"
            ? `<rect x="122" y="22" width="154" height="128" rx="4" fill="rgba(39,98,207,0.12)" stroke="#2762CF" stroke-width="2.6" stroke-dasharray="6 4"/>
               <circle cx="122" cy="22" r="4" fill="#2762CF"/><circle cx="276" cy="150" r="4" fill="#2762CF"/>`
            : ""
        }

        <rect x="10" y="10" width="114" height="22" rx="6" fill="#131926" opacity="0.9"/>
        <text x="67" y="25" text-anchor="middle" fill="#FFFFFF" font-family="JetBrains Mono, monospace" font-size="10.5">&lt;${active.tag}&gt; selected</text>
      </svg>
    `;

    primScoreBars.innerHTML = Object.entries(PRIMS)
      .map(([k, p]) => {
        const isWin = k === bestKey;
        return `
          <div class="prim-score ${isWin ? "winner" : ""}">
            <div class="prim-score-top">
              <span>${p.name}</span>
              <span class="mono">${scores[k].toFixed(2)}</span>
            </div>
            <div class="prim-score-meta">Cov ${p.coverage.toFixed(2)} · Area ${(p.area * 100).toFixed(0)}%${isWin ? " · Best" : ""}</div>
          </div>
        `;
      })
      .join("");

    injectedPrompt.innerHTML = `Hold on, the <span class="hl-qual">{${active.reliability} quality}</span> highlight location in the second image is {<span class="hl-tag">&lt;${active.tag}&gt;</span>${active.coords}<span class="hl-tag">&lt;/${active.tag}&gt;</span>}.`;
  }

  primBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      forcedPrim = btn.dataset.prim;
      primBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderAtomicDemo();
    });
  });
  if (lambdaSlider) {
    lambdaSlider.addEventListener("input", renderAtomicDemo);
    renderAtomicDemo();
  }

  // ---------- 4. Interactive Demo B: Bernoulli Scheduler ----------
  const pMaxSlider = document.getElementById("pMaxSlider");
  const pMinSlider = document.getElementById("pMinSlider");
  const pMaxVal = document.getElementById("pMaxVal");
  const pMinVal = document.getElementById("pMinVal");
  const schedSvgWrap = document.getElementById("schedSvgWrap");
  const schedSummary = document.getElementById("schedSummary");
  const resimBtn = document.getElementById("resimBtn");

  // Fixed representative <wait> token positions along t/T in [0, 1]
  const WAIT_POSITIONS = [0.08, 0.16, 0.25, 0.34, 0.44, 0.55, 0.67, 0.78, 0.89];
  let simRolls = WAIT_POSITIONS.map(() => Math.random());

  function renderScheduler() {
    if (!pMaxSlider || !pMinSlider || !schedSvgWrap) return;
    let pMax = Number(pMaxSlider.value);
    let pMin = Number(pMinSlider.value);
    if (pMin > pMax) {
      pMin = pMax;
      pMinSlider.value = String(pMin);
    }
    pMaxVal.textContent = pMax.toFixed(2);
    pMinVal.textContent = pMin.toFixed(2);

    const W = 420, H = 175;
    const padL = 42, padR = 18, padT = 18, padB = 34;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const xOf = (r) => padL + r * pw;
    const yOf = (p) => padT + (1 - p) * ph;

    let injectedCount = 0;
    const draws = WAIT_POSITIONS.map((frac, idx) => {
      const p = pMax - (pMax - pMin) * frac;
      const fire = simRolls[idx] < p;
      if (fire) injectedCount++;
      return { frac, p, fire };
    });

    schedSvgWrap.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="Bernoulli linear annealing injection probability">
        ${[0, 0.5, 1.0]
          .map(
            (t) => `
          <line x1="${padL}" y1="${yOf(t)}" x2="${W - padR}" y2="${yOf(t)}" stroke="#E3E7F0" stroke-width="1"/>
          <text x="${padL - 8}" y="${yOf(t) + 4}" text-anchor="end" fill="#697388" font-size="10.5" font-family="JetBrains Mono, monospace">${t.toFixed(1)}</text>
        `
          )
          .join("")}
        <!-- Area under annealing line -->
        <polygon points="${xOf(0)},${yOf(pMax)} ${xOf(1)},${yOf(pMin)} ${xOf(1)},${yOf(0)} ${xOf(0)},${yOf(0)}" fill="rgba(23,135,100,0.09)"/>
        <!-- Linear annealing line -->
        <line x1="${xOf(0)}" y1="${yOf(pMax)}" x2="${xOf(1)}" y2="${yOf(pMin)}" stroke="#178764" stroke-width="2.6" stroke-linecap="round"/>

        <!-- Simulated <wait> pauses -->
        ${draws
          .map(
            (d) => `
          <line x1="${xOf(d.frac)}" y1="${yOf(d.p)}" x2="${xOf(d.frac)}" y2="${yOf(0)}" stroke="${d.fire ? "#178764" : "#CBD2E1"}" stroke-width="1.3" stroke-dasharray="2 2"/>
          <circle cx="${xOf(d.frac)}" cy="${yOf(d.p)}" r="${d.fire ? 5.5 : 4}" fill="${d.fire ? "#178764" : "#FFFFFF"}" stroke="${d.fire ? "#115E46" : "#929CB0"}" stroke-width="2"/>
        `
          )
          .join("")}

        <text x="${xOf(0)}" y="${H - 12}" fill="#697388" font-size="10.5" font-family="JetBrains Mono, monospace">t = 0</text>
        <text x="${xOf(0.5)}" y="${H - 12}" text-anchor="middle" fill="#697388" font-size="10.5" font-family="Inter, sans-serif">Generation Progress (t / T)</text>
        <text x="${xOf(1)}" y="${H - 12}" text-anchor="end" fill="#697388" font-size="10.5" font-family="JetBrains Mono, monospace">t = T</text>
      </svg>
    `;

    schedSummary.innerHTML = `
      <span>Simulated <strong>${WAIT_POSITIONS.length}</strong> &lt;wait&gt; pauses</span>
      <span><strong style="color:var(--emerald);">${injectedCount} hints injected</strong> (solid green dots) · ${WAIT_POSITIONS.length - injectedCount} skipped</span>
    `;
  }

  if (pMaxSlider && pMinSlider) {
    pMaxSlider.addEventListener("input", renderScheduler);
    pMinSlider.addEventListener("input", renderScheduler);
    if (resimBtn) {
      resimBtn.addEventListener("click", () => {
        simRolls = WAIT_POSITIONS.map(() => Math.random());
        renderScheduler();
      });
    }
    renderScheduler();
  }

  // ---------- 5. Four Interactive SVG Pareto Frontier Plots ----------
  function renderParetoGrid() {
    const grid = document.getElementById("paretoGrid");
    if (!grid) return;
    const COLORS = {
      Base: "#6B7280",
      "No Think": "#C67C14",
      CoD: "#2762CF",
      "Alpha-1": "#178764",
      ChainV: "#D44937"
    };

    grid.innerHTML = Object.values(DATA.reasoningModels)
      .map((m) => {
        const W = 250, H = 185;
        const padL = 36, padR = 14, padT = 30, padB = 32;
        const pw = W - padL - padR;
        const ph = H - padT - padB;

        const accs = m.rows.map((r) => r.avg[0]);
        const times = m.rows.map((r) => r.avg[1]);
        const minA = Math.floor(Math.min(...accs) - 2);
        const maxA = Math.ceil(Math.max(...accs) + 2);
        const minT = Math.max(0, Math.floor((Math.min(...times) - 0.4) * 2) / 2);
        const maxT = Math.ceil((Math.max(...times) + 0.35) * 2) / 2;

        const xOf = (t) => padL + ((t - minT) / (maxT - minT)) * pw;
        const yOf = (a) => padT + ((maxA - a) / (maxA - minA)) * ph;

        const base = m.rows[0].avg;
        const cv = m.rows[4].avg;

        return `
          <div class="pareto-tile">
            <svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="Pareto frontier for ${m.name}">
              <text x="${W / 2}" y="14" text-anchor="middle" fill="#111622" font-size="11.5" font-weight="700" font-family="Plus Jakarta Sans, sans-serif">${m.short}</text>
              <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="#CBD2E1"/>
              <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#CBD2E1"/>

              <text x="${padL - 5}" y="${yOf(maxA) + 4}" text-anchor="end" fill="#697388" font-size="9.5" font-family="JetBrains Mono, monospace">${maxA}</text>
              <text x="${padL - 5}" y="${yOf(minA) + 3}" text-anchor="end" fill="#697388" font-size="9.5" font-family="JetBrains Mono, monospace">${minA}</text>
              <text x="${xOf(minT)}" y="${H - 16}" fill="#697388" font-size="9.5" font-family="JetBrains Mono, monospace">${minT.toFixed(1)}s</text>
              <text x="${xOf(maxT)}" y="${H - 16}" text-anchor="end" fill="#697388" font-size="9.5" font-family="JetBrains Mono, monospace">${maxT.toFixed(1)}s</text>
              <text x="${padL + pw / 2}" y="${H - 4}" text-anchor="middle" fill="#929CB0" font-size="9" font-family="Inter, sans-serif">Avg. Time (s) ↓</text>

              <!-- Shift arrow Base -> ChainV -->
              <line x1="${xOf(base[1])}" y1="${yOf(base[0])}" x2="${xOf(cv[1])}" y2="${yOf(cv[0])}" stroke="#D98A16" stroke-width="1.8" stroke-dasharray="4 3"/>

              <!-- Gain callouts -->
              <text x="${W - padR - 2}" y="${padT + 14}" text-anchor="end" fill="#D44937" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace">${m.accGainPct} Acc</text>
              <text x="${padL + 6}" y="${H - padB - 7}" fill="#178764" font-size="10.5" font-weight="700" font-family="JetBrains Mono, monospace">${m.timeDropPct} Time</text>

              ${m.rows
                .map((r) => {
                  const cx = xOf(r.avg[1]);
                  const cy = yOf(r.avg[0]);
                  const isCV = r.method === "ChainV";
                  return `
                    <circle cx="${cx}" cy="${cy}" r="${isCV ? 6 : 4}" fill="${COLORS[r.method]}" stroke="#FFFFFF" stroke-width="1.5"/>
                    ${isCV ? `<text x="${cx + 8}" y="${cy + 3}" fill="#D44937" font-size="9.5" font-weight="700" font-family="Inter, sans-serif">ChainV</text>` : ""}
                  `;
                })
                .join("")}
            </svg>
          </div>
        `;
      })
      .join("");

    const toggleFig4Btn = document.getElementById("toggleFig4Btn");
    const fig4Drawer = document.getElementById("fig4Drawer");
    if (toggleFig4Btn && fig4Drawer) {
      toggleFig4Btn.addEventListener("click", () => {
        const hidden = fig4Drawer.hasAttribute("hidden");
        if (hidden) {
          fig4Drawer.removeAttribute("hidden");
          toggleFig4Btn.textContent = "Hide Paper Fig. 4";
        } else {
          fig4Drawer.setAttribute("hidden", "");
          toggleFig4Btn.textContent = "View Paper Fig. 4";
        }
      });
    }
  }
  renderParetoGrid();

  // ---------- 6. Main 12-Benchmark Table (Tables 1 & 2) ----------
  let currentSuite = "reasoning";
  let currentModel = "mimo7b";

  const suiteBtns = document.querySelectorAll("#tableSuiteTabs .seg-btn");
  const modelPillsWrap = document.getElementById("modelPills");
  const modelBtns = document.querySelectorAll("#modelPills .pill");
  const mainBenchTable = document.getElementById("mainBenchTable");
  const mainTableNote = document.getElementById("mainTableNote");

  function renderMainTable() {
    if (!mainBenchTable) return;
    if (modelPillsWrap) {
      modelPillsWrap.style.display = currentSuite === "reasoning" ? "flex" : "none";
    }

    if (currentSuite === "reasoning") {
      const m = DATA.reasoningModels[currentModel];
      const base = m.rows[0];
      const cols = [
        ["mv", "MathVista<sub>mini</sub>"],
        ["mvis", "MathVision"],
        ["wm", "WeMath"],
        ["mmmu", "MMMU Pro<sub>vis</sub>"],
        ["lv", "LogicVista"],
        ["oly", "Olympiad"],
        ["avg", "Avg."]
      ];

      mainBenchTable.innerHTML = `
        <thead>
          <tr>
            <th rowspan="2">Method</th>
            ${cols.map(([, lbl]) => `<th colspan="2" style="text-align:center; border-left:1px solid #E3E7F0;">${lbl}</th>`).join("")}
          </tr>
          <tr>
            ${cols.map(() => `<th style="border-left:1px solid #E3E7F0;">Acc ↑</th><th>Time ↓</th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${m.rows
            .map((r) => {
              const cells = cols
                .map(([key]) => {
                  const [acc, tm] = r[key];
                  const bestAcc = Math.max(...m.rows.map((x) => x[key][0]));
                  const bestTime = Math.min(...m.rows.map((x) => x[key][1]));
                  const gain = acc - base[key][0];
                  const gainTag = r.ours && gain > 0 ? `<span class="cell-gain">+${gain.toFixed(1)}</span>` : "";
                  const speedTag = r.ours && key === "avg" ? `<span class="cell-speed">${m.avgSpeedup}</span>` : "";
                  return `
                    <td style="border-left:1px solid #E3E7F0;" class="${acc === bestAcc ? "cell-best" : ""}">${acc.toFixed(1)}${gainTag}</td>
                    <td class="cell-time ${tm === bestTime ? "cell-best" : ""}">${tm.toFixed(1)}s${speedTag}</td>
                  `;
                })
                .join("");
              return `<tr class="${r.ours ? "row-ours" : ""}"><td>${r.method}</td>${cells}</tr>`;
            })
            .join("")}
        </tbody>
      `;
      mainTableNote.textContent = `Table 1 — ${m.name} across six mathematical, logical, and scientific reasoning benchmarks. Time is average inference latency per sample (seconds, 5-trial mean on 8×A100).`;
    } else {
      const rows = DATA.generalTable;
      const base = rows[0];
      const cols = [
        ["vstar", "VStar"],
        ["cvb", "CVBench"],
        ["conb", "ConBench"],
        ["chart", "ChartVQA"],
        ["seed", "SEED-Bench"],
        ["screen", "ScreenSpot"],
        ["avg", "Avg."]
      ];
      mainBenchTable.innerHTML = `
        <thead>
          <tr>
            <th rowspan="2">Method (MiMo-VL-RL 7B)</th>
            ${cols.map(([, lbl]) => `<th colspan="2" style="text-align:center; border-left:1px solid #E3E7F0;">${lbl}</th>`).join("")}
          </tr>
          <tr>
            ${cols.map(() => `<th style="border-left:1px solid #E3E7F0;">Acc ↑</th><th>Time ↓</th>`).join("")}
          </tr>
        </thead>
        <tbody>
          ${rows
            .map((r) => {
              const cells = cols
                .map(([key]) => {
                  const [acc, tm] = r[key];
                  const bestAcc = Math.max(...rows.map((x) => x[key][0]));
                  const bestTime = Math.min(...rows.map((x) => x[key][1]));
                  const gain = acc - base[key][0];
                  const gainTag = r.ours && gain > 0 ? `<span class="cell-gain">+${gain.toFixed(1)}</span>` : "";
                  const speedTag = r.ours && key === "avg" ? `<span class="cell-speed">↓11%</span>` : "";
                  return `
                    <td style="border-left:1px solid #E3E7F0;" class="${acc === bestAcc ? "cell-best" : ""}">${acc.toFixed(1)}${gainTag}</td>
                    <td class="cell-time ${tm === bestTime ? "cell-best" : ""}">${tm.toFixed(2)}s${speedTag}</td>
                  `;
                })
                .join("");
              return `<tr class="${r.ours ? "row-ours" : ""}"><td>${r.method}</td>${cells}</tr>`;
            })
            .join("")}
        </tbody>
      `;
      mainTableNote.textContent = "Table 2 — General multimodal benchmarks (vision-centric understanding, OCR, and GUI grounding) on MiMo-VL-RL 7B.";
    }
  }

  suiteBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentSuite = btn.dataset.suite;
      suiteBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderMainTable();
    });
  });

  modelBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentModel = btn.dataset.model;
      modelBtns.forEach((b) => b.classList.toggle("active", b === btn));
      renderMainTable();
    });
  });
  renderMainTable();

  // ---------- 7. Analysis Tabs & All Ablation Visualizations ----------
  const aTabs = document.querySelectorAll("#analysisTabs .a-tab");
  const aPanels = document.querySelectorAll(".a-panel");
  aTabs.forEach((tab) => {
    tab.addEventListener("click", () => {
      const id = tab.dataset.tab;
      aTabs.forEach((t) => t.classList.toggle("active", t === tab));
      aPanels.forEach((p) => p.classList.toggle("active", p.id === `panel-${id}`));
    });
  });

  // 7A. REP Diverging Horizontal Bar Chart (Fig. 3)
  function renderRepChart() {
    const el = document.getElementById("repChartWrap");
    if (!el) return;
    const W = 490, H = 290;
    const padL = 82, padR = 36, padT = 26, padB = 28;
    const pw = W - padL - padR;
    const ph = H - padT - padB;
    const minV = -25, maxV = 30;
    const xOf = (v) => padL + ((v - minV) / (maxV - minV)) * pw;
    const zeroX = xOf(0);
    const rowH = ph / DATA.repScores.length;

    let svg = `<svg viewBox="0 0 ${W} ${H}" width="100%" aria-label="REP metric comparison">`;
    // Legend
    svg += `<rect x="${padL}" y="4" width="10" height="8" rx="2" fill="#D44937"/><text x="${padL + 14}" y="12" fill="#3F4759" font-size="10.5" font-weight="600">ChainV (Ours)</text>`;
    svg += `<rect x="${padL + 104}" y="4" width="10" height="8" rx="2" fill="#6387B8"/><text x="${padL + 118}" y="12" fill="#697388" font-size="10.5">Alpha-1</text>`;
    svg += `<rect x="${padL + 174}" y="4" width="10" height="8" rx="2" fill="#B8C4D8"/><text x="${padL + 188}" y="12" fill="#697388" font-size="10.5">CoD</text>`;

    [-20, -10, 0, 10, 20, 30].forEach((t) => {
      const x = xOf(t);
      svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${t === 0 ? "#697388" : "#E3E7F0"}" stroke-width="${t === 0 ? 1.4 : 1}"/>`;
      svg += `<text x="${x}" y="${H - 10}" text-anchor="middle" fill="#697388" font-size="10" font-family="JetBrains Mono, monospace">${t}</text>`;
    });

    DATA.repScores.forEach((d, idx) => {
      const yBase = padT + idx * rowH + 6;
      const bh = 9;
      svg += `<text x="${padL - 8}" y="${yBase + 16}" text-anchor="end" fill="#111622" font-size="10.5" font-weight="600">${d.bench}</text>`;

      [
        [d.chainv, "#D44937", 0, true],
        [d.alpha1, "#6387B8", 11, false],
        [d.cod, "#B8C4D8", 22, false]
      ].forEach(([val, col, dy, showLbl]) => {
        const x1 = Math.min(zeroX, xOf(val));
        const bw = Math.max(Math.abs(xOf(val) - zeroX), 1.5);
        svg += `<rect x="${x1}" y="${yBase + dy}" width="${bw}" height="${bh}" rx="2" fill="${col}"/>`;
        if (showLbl) {
          svg += `<text x="${xOf(val) + 4}" y="${yBase + dy + 8}" fill="#D44937" font-size="9.5" font-weight="700" font-family="JetBrains Mono, monospace">+${val.toFixed(2)}</text>`;
        }
      });
    });

    svg += `</svg>`;
    el.innerHTML = svg;
  }
  renderRepChart();

  // 7B. Wait & Output Tokens Table (Table 4)
  const waitTable = document.getElementById("waitTable");
  if (waitTable) {
    const keys = [["mv", "MathVista"], ["mvis", "MathVision"], ["wm", "WeMath"], ["mmmu", "MMMU Pro"], ["lv", "LogicVista"], ["oly", "Olympiad"]];
    waitTable.innerHTML = `
      <thead>
        <tr>
          <th>Method</th>
          ${keys.map(([, n]) => `<th>${n}<br><span style="font-weight:400; font-size:0.68rem;">Tok / &lt;wait&gt;</span></th>`).join("")}
        </tr>
      </thead>
      <tbody>
        ${DATA.waitReduction
          .map(
            (r) => `
          <tr class="${r.ours ? "row-ours" : ""}">
            <td>${r.method}</td>
            ${keys.map(([k]) => `<td>${r[k][0].toFixed(0)} <span style="color:var(--text-muted);">/</span> <strong style="color:${r.ours ? "var(--emerald)" : "inherit"};">${r[k][1]}</strong></td>`).join("")}
          </tr>
        `
          )
          .join("")}
      </tbody>
    `;
  }

  // 7C. Component Ablation (Table 3)
  const compTbl = document.getElementById("compAblationTable");
  if (compTbl) {
    const chk = (v) => (v ? `<span style="color:var(--emerald); font-weight:700;">✓</span>` : `<span style="color:var(--text-dim);">✗</span>`);
    compTbl.innerHTML = `
      <thead>
        <tr>
          <th>Variant</th><th style="text-align:center;">Visual Assistant</th><th style="text-align:center;">Patch Sel.</th><th style="text-align:center;">Atomic Hints</th><th style="text-align:center;">Reliability</th>
          <th>MathVista Acc ↑</th><th>MathVista Time ↓</th><th>Olympiad Acc ↑</th><th>Olympiad Time ↓</th>
        </tr>
      </thead>
      <tbody>
        ${DATA.componentAblation
          .map(
            (r) => `
          <tr class="${r.ours ? "row-ours" : ""}">
            <td>${r.label}</td>
            <td style="text-align:center;">${chk(r.va)}</td>
            <td style="text-align:center;">${chk(r.vp)}</td>
            <td style="text-align:center;">${chk(r.vh)}</td>
            <td style="text-align:center;">${chk(r.re)}</td>
            <td>${r.mvAcc.toFixed(1)}</td>
            <td class="cell-time">${r.mvTime.toFixed(1)}s</td>
            <td>${r.olyAcc.toFixed(1)}</td>
            <td class="cell-time">${r.olyTime.toFixed(1)}s</td>
          </tr>
        `
          )
          .join("")}
      </tbody>
    `;
  }

  // 7D. Hint Content & Reliability Representation (Tables 6 & 7)
  const hintTbl = document.getElementById("hintContentTable");
  if (hintTbl) {
    hintTbl.innerHTML = `
      <thead><tr><th>Intervention Strategy</th><th>MathVista Acc</th><th>Time</th><th>Olympiad Acc</th><th>Time</th></tr></thead>
      <tbody>
        ${DATA.hintContentAblation
          .map(
            (r) => `
          <tr class="${r.ours ? "row-ours" : ""}">
            <td>${r.name}</td><td>${r.mvAcc.toFixed(1)}</td><td class="cell-time">${r.mvTime.toFixed(1)}s</td><td>${r.olyAcc.toFixed(1)}</td><td class="cell-time">${r.olyTime.toFixed(1)}s</td>
          </tr>
        `
          )
          .join("")}
      </tbody>
    `;
  }

  const relTbl = document.getElementById("relReprTable");
  if (relTbl) {
    relTbl.innerHTML = `
      <thead><tr><th>Representation</th><th>MathVista Acc</th><th>Time</th><th>Olympiad Acc</th><th>Time</th></tr></thead>
      <tbody>
        ${DATA.reliabilityRepr
          .map(
            (r) => `
          <tr class="${r.ours ? "row-ours" : ""}">
            <td>${r.name}</td><td>${r.mvAcc.toFixed(1)}</td><td class="cell-time">${r.mvTime.toFixed(1)}s</td><td>${r.olyAcc.toFixed(1)}</td><td class="cell-time">${r.olyTime.toFixed(1)}s</td>
          </tr>
        `
          )
          .join("")}
      </tbody>
    `;
  }

  // 7E. Hyperparameters (Table 5)
  const hyperTbl = document.getElementById("hyperTable");
  if (hyperTbl) {
    hyperTbl.innerHTML = `
      <thead><tr><th>Param</th><th>Value</th><th>MathVista<sub>mini</sub> Acc ↑</th><th>Time ↓</th><th>Olympiad Acc ↑</th><th>Time ↓</th></tr></thead>
      <tbody>
        ${DATA.hyperparams
          .map(
            (r) => `
          <tr class="${r.ours ? "row-ours" : ""}">
            <td class="mono">${r.param}</td><td>${r.val}</td><td>${r.mvAcc.toFixed(1)}</td><td class="cell-time">${r.mvTime.toFixed(2)}s</td><td>${r.olyAcc.toFixed(1)}</td><td class="cell-time">${r.olyTime.toFixed(2)}s</td>
          </tr>
        `
          )
          .join("")}
      </tbody>
    `;
  }

  // 7F. Multi-seed Stability (Table 8)
  const seedTbl = document.getElementById("seedTable");
  if (seedTbl) {
    seedTbl.innerHTML = `
      <thead>
        <tr>
          <th>Run</th><th>Seed</th>
          <th>ChainV Acc (%)</th><th>ChainV Time (s)</th>
          <th>Base Acc (%)</th><th>Base Time (s)</th>
          <th>ΔAcc (%)</th><th>ΔTime (s)</th>
        </tr>
      </thead>
      <tbody>
        ${DATA.multiSeed
          .map(
            (r) => `
          <tr>
            <td>${r.run}</td><td class="mono">${r.seed}</td>
            <td><strong>${r.cvAcc.toFixed(1)}</strong></td><td class="cell-time">${r.cvTime.toFixed(1)}</td>
            <td>${r.bAcc.toFixed(1)}</td><td>${r.bTime.toFixed(1)}</td>
            <td style="color:var(--coral); font-weight:600;">${r.dAcc}</td><td class="cell-time" style="font-weight:600;">${r.dTime}</td>
          </tr>
        `
          )
          .join("")}
        <tr class="row-ours">
          <td colspan="2">Mean ± SD</td>
          <td>83.30 ± 0.07</td><td class="cell-time">1.70 ± 0.12</td>
          <td>81.44 ± 0.05</td><td>3.52 ± 0.27</td>
          <td style="color:var(--coral);">+1.86 ± 0.09</td><td class="cell-time">−1.82 ± 0.26</td>
        </tr>
      </tbody>
    `;
  }

  // ---------- 8. Lightbox Zoom ----------
  const lightbox = document.getElementById("lightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCap = document.getElementById("lightboxCap");
  const lightboxClose = document.getElementById("lightboxClose");

  function openLightbox(src, cap) {
    if (!lightbox) return;
    lightboxImg.src = src;
    lightboxImg.alt = cap || "";
    lightboxCap.textContent = cap || "";
    lightbox.removeAttribute("hidden");
    document.body.style.overflow = "hidden";
  }

  function closeLightbox() {
    if (!lightbox) return;
    lightbox.setAttribute("hidden", "");
    document.body.style.overflow = "";
  }

  document.querySelectorAll(".zoomable").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.src, img.dataset.caption || img.alt));
  });
  if (lightboxClose) lightboxClose.addEventListener("click", closeLightbox);
  if (lightbox) {
    lightbox.addEventListener("click", (e) => {
      if (e.target === lightbox) closeLightbox();
    });
  }
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeLightbox();
  });
})();
