// ChainV — Verified Experimental Data (Tables 1–8 & Figures 1–5)
window.CHAINV_DATA = {
  reasoningModels: {
    mimo7b: {
      name: "MiMo-VL-RL (7B)",
      short: "MiMo-VL-RL 7B",
      accGainPct: "+3.4%",
      timeDropPct: "−29.5%",
      avgGain: "+2.1",
      avgSpeedup: "↓30%",
      rows: [
        { method: "Base",     mv: [81.4, 3.5], mvis: [59.9, 5.1], wm: [66.0, 1.6], mmmu: [40.2, 4.2], lv: [61.4, 6.1], oly: [57.4, 5.8], avg: [61.1, 4.4] },
        { method: "No Think", mv: [76.0, 3.0], mvis: [52.1, 4.9], wm: [58.3, 1.9], mmmu: [37.6, 4.0], lv: [53.3, 4.7], oly: [50.4, 5.0], avg: [54.6, 3.9] },
        { method: "CoD",      mv: [82.0, 2.5], mvis: [57.9, 5.0], wm: [63.9, 2.1], mmmu: [40.4, 3.0], lv: [60.3, 3.7], oly: [57.4, 5.7], avg: [60.3, 3.7] },
        { method: "Alpha-1",  mv: [82.0, 1.5], mvis: [58.1, 4.2], wm: [66.0, 1.5], mmmu: [41.3, 3.7], lv: [63.3, 3.8], oly: [56.2, 4.5], avg: [61.1, 3.2] },
        { method: "ChainV",   mv: [83.3, 1.7], mvis: [61.1, 4.0], wm: [68.4, 1.5], mmmu: [43.0, 3.3], lv: [63.9, 4.1], oly: [59.4, 4.1], avg: [63.2, 3.1], ours: true }
      ]
    },
    keye8b: {
      name: "Keye-VL-Thinking (8B)",
      short: "Keye-VL 8B",
      accGainPct: "+5.1%",
      timeDropPct: "−31.1%",
      avgGain: "+2.6",
      avgSpeedup: "↓31%",
      rows: [
        { method: "Base",     mv: [75.2, 3.9], mvis: [42.5, 5.7], wm: [58.8, 1.4], mmmu: [32.9, 4.7], lv: [50.2, 5.9], oly: [45.2, 5.5], avg: [50.8, 4.5] },
        { method: "No Think", mv: [70.8, 3.1], mvis: [41.0, 5.0], wm: [55.8, 1.6], mmmu: [31.6, 4.4], lv: [48.4, 5.7], oly: [43.0, 4.5], avg: [48.4, 4.1] },
        { method: "CoD",      mv: [76.9, 3.3], mvis: [40.7, 5.2], wm: [59.4, 1.8], mmmu: [34.5, 2.5], lv: [50.6, 4.3], oly: [46.0, 5.0], avg: [51.4, 3.7] },
        { method: "Alpha-1",  mv: [77.3, 3.0], mvis: [42.9, 4.8], wm: [60.1, 1.3], mmmu: [34.9, 2.3], lv: [54.0, 5.0], oly: [46.2, 4.3], avg: [52.6, 3.5] },
        { method: "ChainV",   mv: [77.9, 2.5], mvis: [43.9, 4.2], wm: [61.9, 1.1], mmmu: [35.1, 2.6], lv: [54.6, 3.6], oly: [47.1, 4.3], avg: [53.4, 3.1], ours: true }
      ]
    },
    qwen2b: {
      name: "Qwen3-VL-Thinking (2B)",
      short: "Qwen3-VL 2B",
      accGainPct: "+7.7%",
      timeDropPct: "−29.7%",
      avgGain: "+3.5",
      avgSpeedup: "↓30%",
      rows: [
        { method: "Base",     mv: [73.1, 2.8], mvis: [44.7, 3.7], wm: [50.4, 2.9], mmmu: [27.9, 3.1], lv: [30.4, 5.9], oly: [44.8, 3.8], avg: [45.2, 3.7] },
        { method: "No Think", mv: [71.8, 1.4], mvis: [42.8, 2.9], wm: [40.2, 1.8], mmmu: [23.3, 2.8], lv: [28.2, 4.0], oly: [40.8, 2.3], avg: [41.2, 2.5] },
        { method: "CoD",      mv: [74.9, 1.6], mvis: [43.0, 2.9], wm: [50.4, 2.0], mmmu: [30.4, 2.4], lv: [32.3, 4.2], oly: [44.2, 3.1], avg: [45.9, 2.7] },
        { method: "Alpha-1",  mv: [76.0, 1.3], mvis: [44.9, 3.1], wm: [51.1, 1.8], mmmu: [31.9, 2.6], lv: [35.5, 3.7], oly: [45.8, 3.2], avg: [47.5, 2.6] },
        { method: "ChainV",   mv: [76.9, 1.6], mvis: [45.7, 2.7], wm: [52.3, 1.6], mmmu: [33.2, 2.6], lv: [37.7, 4.1], oly: [46.2, 2.8], avg: [48.7, 2.6], ours: true }
      ]
    },
    qwen8b: {
      name: "Qwen3-VL-Thinking (8B)",
      short: "Qwen3-VL 8B",
      accGainPct: "+3.4%",
      timeDropPct: "−34.1%",
      avgGain: "+2.0",
      avgSpeedup: "↓34%",
      rows: [
        { method: "Base",     mv: [81.0, 3.7], mvis: [61.4, 3.7], wm: [58.1, 3.0], mmmu: [39.7, 3.6], lv: [55.8, 6.1], oly: [54.1, 4.7], avg: [58.5, 4.1] },
        { method: "No Think", mv: [78.2, 2.0], mvis: [57.9, 2.8], wm: [55.8, 2.6], mmmu: [37.0, 2.6], lv: [53.6, 5.0], oly: [51.4, 3.0], avg: [55.7, 3.0] },
        { method: "CoD",      mv: [81.9, 2.0], mvis: [61.0, 3.0], wm: [59.3, 2.3], mmmu: [40.0, 2.1], lv: [56.6, 4.7], oly: [54.0, 3.3], avg: [58.8, 2.9] },
        { method: "Alpha-1",  mv: [81.9, 1.8], mvis: [62.4, 2.5], wm: [59.7, 2.4], mmmu: [40.2, 2.7], lv: [58.3, 5.3], oly: [54.6, 2.9], avg: [59.5, 2.9] },
        { method: "ChainV",   mv: [83.0, 1.5], mvis: [62.9, 2.2], wm: [60.7, 2.1], mmmu: [41.6, 2.8], lv: [59.0, 5.0], oly: [55.9, 2.9], avg: [60.5, 2.7], ours: true }
      ]
    }
  },

  generalTable: [
    { method: "Base",     vstar: [81.7, 1.34], cvb: [82.1, 0.42], conb: [26.3, 1.35], chart: [91.7, 1.39], seed: [72.9, 0.52], screen: [87.1, 0.33], avg: [73.6, 0.89] },
    { method: "No Think", vstar: [82.2, 1.21], cvb: [82.0, 0.53], conb: [27.8, 1.01], chart: [92.9, 1.22], seed: [69.9, 0.51], screen: [87.2, 0.30], avg: [73.7, 0.80] },
    { method: "CoD",      vstar: [80.6, 1.46], cvb: [77.9, 0.73], conb: [13.2, 1.03], chart: [91.0, 1.67], seed: [65.2, 0.81], screen: [87.7, 0.29], avg: [69.3, 1.00] },
    { method: "Alpha-1",  vstar: [82.2, 1.28], cvb: [82.4, 0.40], conb: [27.2, 1.12], chart: [92.1, 1.53], seed: [72.9, 0.46], screen: [87.6, 0.30], avg: [74.1, 0.85] },
    { method: "ChainV",   vstar: [82.7, 1.26], cvb: [83.3, 0.38], conb: [29.0, 1.01], chart: [92.9, 1.29], seed: [74.9, 0.55], screen: [88.2, 0.29], avg: [75.2, 0.79], ours: true }
  ],

  repScores: [
    { bench: "MathVista",  chainv: 26.75, alpha1: 8.23,  cod: 7.71 },
    { bench: "MathVision", chainv: 3.02,  alpha1: -4.10, cod: -4.67 },
    { bench: "WeMath",     chainv: 24.43, alpha1: 0.00,  cod: -22.25 },
    { bench: "MMMU Pro",   chainv: 12.10, alpha1: 3.93,  cod: 0.76 },
    { bench: "LogicVista", chainv: 16.68, alpha1: 11.42, cod: -7.96 },
    { bench: "Olympiad",   chainv: 3.87,  alpha1: -2.13, cod: 0.00 }
  ],

  waitReduction: [
    { method: "Base",    mv: [940.1, 11.2], mvis: [4729.8, 48.3], wm: [1236.2, 18.5], mmmu: [2951.7, 28.1], lv: [1653.6, 19.7], oly: [7129.6, 12.3] },
    { method: "CoD",     mv: [778.7, 9.9],  mvis: [4280.3, 46.6], wm: [943.9, 16.1],  mmmu: [2646.4, 23.2], lv: [1382.4, 17.5], oly: [6432.7, 9.1] },
    { method: "Alpha-1", mv: [729.4, 8.9],  mvis: [4387.7, 43.9], wm: [1178.8, 14.8], mmmu: [2802.3, 23.0], lv: [1663.7, 19.9], oly: [5624.5, 8.0] },
    { method: "ChainV",  mv: [710.2, 6.5],  mvis: [3977.4, 41.2], wm: [982.4, 12.5],  mmmu: [2313.7, 20.3], lv: [1498.7, 16.5], oly: [5164.8, 7.3], ours: true }
  ],

  componentAblation: [
    { va: false, vp: false, vh: false, re: false, mvAcc: 81.4, mvTime: 3.5, olyAcc: 57.4, olyTime: 5.8, label: "Baseline" },
    { va: false, vp: true,  vh: true,  re: true,  mvAcc: 82.9, mvTime: 1.6, olyAcc: 58.8, olyTime: 3.9, label: "No Visual Assistant" },
    { va: true,  vp: false, vh: false, re: false, mvAcc: 81.9, mvTime: 4.3, olyAcc: 58.1, olyTime: 6.6, label: "+ Visual Assistant only" },
    { va: true,  vp: true,  vh: false, re: false, mvAcc: 82.5, mvTime: 1.5, olyAcc: 58.7, olyTime: 3.7, label: "+ Patch Selection" },
    { va: true,  vp: true,  vh: true,  re: false, mvAcc: 83.0, mvTime: 1.6, olyAcc: 59.2, olyTime: 4.0, label: "+ Atomic Hints" },
    { va: true,  vp: true,  vh: true,  re: true,  mvAcc: 83.3, mvTime: 1.7, olyAcc: 59.4, olyTime: 4.1, label: "Full ChainV", ours: true }
  ],

  hintContentAblation: [
    { name: "Baseline (No Injection)", mvAcc: 81.4, mvTime: 3.5, olyAcc: 57.4, olyTime: 5.8 },
    { name: "Text-only Interruption",  mvAcc: 82.3, mvTime: 1.7, olyAcc: 57.5, olyTime: 3.9 },
    { name: "Random Coordinates",      mvAcc: 81.9, mvTime: 1.8, olyAcc: 58.0, olyTime: 4.3 },
    { name: "ChainV (Grounded Coordinates)", mvAcc: 83.3, mvTime: 1.7, olyAcc: 59.4, olyTime: 4.1, ours: true }
  ],

  reliabilityRepr: [
    { name: "None (No Reliability)",  numbers: false, words: false, mvAcc: 83.0, mvTime: 1.6, olyAcc: 59.2, olyTime: 4.0 },
    { name: "Quantitative (Numbers)", numbers: true,  words: false, mvAcc: 82.8, mvTime: 2.0, olyAcc: 58.9, olyTime: 4.2 },
    { name: "Qualitative (Words)",    numbers: false, words: true,  mvAcc: 83.3, mvTime: 1.7, olyAcc: 59.4, olyTime: 4.1, ours: true },
    { name: "Both (Numbers + Words)", numbers: true,  words: true,  mvAcc: 83.0, mvTime: 1.9, olyAcc: 58.8, olyTime: 4.3 }
  ],

  hyperparams: [
    { param: "k", val: "3 (Default)", mvAcc: 83.3, mvTime: 1.72, olyAcc: 59.4, olyTime: 4.07, ours: true },
    { param: "k", val: "4",           mvAcc: 83.4, mvTime: 1.78, olyAcc: 59.1, olyTime: 4.12 },
    { param: "k", val: "6",           mvAcc: 83.2, mvTime: 1.89, olyAcc: 58.9, olyTime: 4.28 },
    { param: "k", val: "8",           mvAcc: 83.0, mvTime: 1.93, olyAcc: 58.9, olyTime: 4.39 },
    { param: "λ", val: "0 (No area cost)", mvAcc: 83.0, mvTime: 1.77, olyAcc: 58.9, olyTime: 4.19 },
    { param: "λ", val: "1 (Default)", mvAcc: 83.3, mvTime: 1.72, olyAcc: 59.4, olyTime: 4.07, ours: true }
  ],

  multiSeed: [
    { run: 1, seed: 1234, cvAcc: 83.3, cvTime: 1.7, bAcc: 81.4, bTime: 3.8, dAcc: "+1.9", dTime: "−2.1" },
    { run: 2, seed: 2000, cvAcc: 83.4, cvTime: 1.6, bAcc: 81.4, bTime: 3.5, dAcc: "+2.0", dTime: "−1.9" },
    { run: 3, seed: 3000, cvAcc: 83.3, cvTime: 1.7, bAcc: 81.5, bTime: 3.1, dAcc: "+1.8", dTime: "−1.4" },
    { run: 4, seed: 4000, cvAcc: 83.3, cvTime: 1.9, bAcc: 81.5, bTime: 3.7, dAcc: "+1.8", dTime: "−1.8" },
    { run: 5, seed: 5000, cvAcc: 83.2, cvTime: 1.6, bAcc: 81.4, bTime: 3.5, dAcc: "+1.8", dTime: "−1.9" }
  ]
};
