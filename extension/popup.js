const PLATFORM_MAP = [
  { key: "flipkart", name: "Flipkart", script: "content/flipkart.js", match: "flipkart.com", status: "supported" },
  { key: "amazon", name: "Amazon", script: "content/amazon.js", match: "amazon.", status: "dev" },
  { key: "myntra", name: "Myntra", script: "content/myntra.js", match: "myntra.com", status: "dev" },
  { key: "meesho", name: "Meesho", script: "content/meesho.js", match: "meesho.com", status: "dev" },
  { key: "ajio", name: "Ajio", script: "content/ajio.js", match: "ajio.com", status: "dev" },
  { key: "croma", name: "Croma", script: "content/croma.js", match: "croma.com", status: "dev" },
  { key: "reliance", name: "Reliance Digital", script: "content/reliance.js", match: "reliancedigital.in", status: "dev" },
];

function detectPlatform(url) {
  const lower = (url || "").toLowerCase();
  return PLATFORM_MAP.find((p) => lower.includes(p.match)) || null;
}

function setStatus(text, nextStep) {
  const box = document.getElementById("statusBox");
  box.replaceChildren();
  const main = document.createElement("span");
  main.textContent = text;
  box.appendChild(main);
  if (nextStep) {
    const hint = document.createElement("span");
    hint.className = "status-next";
    hint.textContent = nextStep;
    box.appendChild(hint);
  }
  box.classList.remove("hidden");
}

function setStep(stage) {
  const container = document.getElementById("progressSteps");
  const ids = ["stepRead", "stepSend", "stepAnalyze"];
  const order = { read: 0, send: 1, analyze: 2, done: 3 };
  const current = order[stage] ?? -1;

  if (current < 0) {
    container.classList.add("hidden");
    return;
  }
  container.classList.remove("hidden");

  ids.forEach((id, idx) => {
    const el = document.getElementById(id);
    el.classList.remove("active", "done");
    if (idx < current) el.classList.add("done");
    else if (idx === current) el.classList.add("active");
  });
}

function renderSummary(data) {
  const summaryBox = document.getElementById("summaryBox");
  const grid = document.getElementById("metricsGrid");
  const note = document.getElementById("summaryNote");
  const scoreValue = document.getElementById("scoreValue");
  const scorePill = document.getElementById("scorePill");
  const openBtn = document.getElementById("openReportBtn");

  const s = data.summary || {};
  const g = s.likely_genuine ?? 0;
  const sp = s.suspicious ?? 0;
  const u = s.uncertain ?? 0;
  const nonEn = s.not_analyzed_non_english ?? 0;
  const enTotal = Math.max(1, g + sp + u);

  document.getElementById("segGenuine").style.width = `${(g / enTotal) * 100}%`;
  document.getElementById("segSuspicious").style.width = `${(sp / enTotal) * 100}%`;
  document.getElementById("segUncertain").style.width = `${(u / enTotal) * 100}%`;

  grid.replaceChildren();
  const items = [
    ["✓ Likely Genuine", g, "genuine"],
    ["△ Suspicious", sp, "suspicious"],
    ["○ Uncertain", u, "uncertain"],
    ["Not analyzed (non-EN)", nonEn, "uncertain"],
  ];
  for (const [label, val, cls] of items) {
    const card = document.createElement("div");
    card.className = `metric-item ${cls}`;
    const lbl = document.createElement("span");
    lbl.className = "metric-label";
    lbl.textContent = label;
    const num = document.createElement("span");
    num.className = "metric-value";
    num.textContent = String(val);
    card.appendChild(lbl);
    card.appendChild(num);
    grid.appendChild(card);
  }

  if (s.reliable_verdict && s.trust_score !== null && s.trust_score !== undefined) {
    scoreValue.textContent = `${s.trust_score}%`;
    scorePill.textContent = "Estimate";
    note.textContent = `Based on ${g + sp + u} English review(s). Estimates are not proof.${nonEn > 0 ? ` ${nonEn} non-English review(s) excluded.` : ""}`;
  } else {
    scoreValue.textContent = "Withheld";
    scorePill.textContent = "Low sample";
    note.textContent = `At least 10 English reviews are needed for an overall score.${nonEn > 0 ? ` ${nonEn} non-English review(s) excluded.` : ""}`;
  }

  if (data.report_url) {
    openBtn.classList.remove("hidden");
    openBtn.onclick = () => chrome.tabs.create({ url: data.report_url });
  }
  summaryBox.classList.remove("hidden");
}

document.addEventListener("DOMContentLoaded", async () => {
  document.getElementById("openOptionsLink").addEventListener("click", (e) => {
    e.preventDefault();
    chrome.runtime.openOptionsPage();
  });

  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const platform = tab && tab.url ? detectPlatform(tab.url) : null;
  const platformText = document.getElementById("platformText");
  const platformDot = document.getElementById("platformDot");
  const statePill = document.getElementById("platformStatePill");

  if (!platform) {
    platformText.textContent = "Unsupported Site";
    platformDot.classList.add("unsupported");
    document.getElementById("unsupportedBox").classList.remove("hidden");
    return;
  }

  platformText.textContent = platform.name;
  if (platform.status === "supported") {
    platformDot.classList.add("supported");
    statePill.textContent = "Supported";
    statePill.classList.remove("hidden");
  } else {
    platformDot.classList.add("dev");
    statePill.textContent = "In development";
    statePill.classList.remove("hidden");
    document.getElementById("devNotice").classList.remove("hidden");
  }

  const { consentAccepted } = await chrome.storage.sync.get({ consentAccepted: false });
  if (!consentAccepted) {
    document.getElementById("consentBox").classList.remove("hidden");
    document.getElementById("acceptConsentBtn").addEventListener("click", async () => {
      await chrome.storage.sync.set({ consentAccepted: true });
      document.getElementById("consentBox").classList.add("hidden");
      document.getElementById("controlsBox").classList.remove("hidden");
    });
  } else {
    document.getElementById("controlsBox").classList.remove("hidden");
  }

  const analyzeBtn = document.getElementById("analyzeBtn");
  analyzeBtn.addEventListener("click", async () => {
    analyzeBtn.disabled = true;
    document.getElementById("summaryBox").classList.add("hidden");
    try {
      setStep("read");
      setStatus("Reading page...");
      await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        files: ["content/common.js", platform.script],
      });

      const execRes = await chrome.scripting.executeScript({
        target: { tabId: tab.id },
        func: async () => {
          if (typeof window.__VERITRUST_EXTRACT__ !== "function") {
            return { reviews: [], selector_error: "Extractor not initialized." };
          }
          return await window.__VERITRUST_EXTRACT__({ maxPages: 3 });
        },
      });

      const extracted = execRes && execRes[0] ? execRes[0].result : null;
      if (!extracted) {
        setStep("reset");
        setStatus("Unable to read page DOM.", "Next step: refresh the review page and try again.");
        return;
      }

      if (extracted.selector_error && (!extracted.reviews || extracted.reviews.length === 0)) {
        setStep("reset");
        setStatus(extracted.selector_error, "Next step: use CSV upload or paste reviews on the web app.");
        return;
      }

      if (!extracted.reviews || extracted.reviews.length === 0) {
        setStep("reset");
        setStatus("No reviews found on this page.", "Next step: scroll to the customer reviews section or open the reviews page.");
        return;
      }

      setStep("send");
      setStatus(`Sending ${extracted.reviews.length} reviews...`);
      setStep("analyze");
      setStatus("Analyzing English reviews...");

      const response = await chrome.runtime.sendMessage({
        type: "ANALYZE_BATCH",
        payload: {
          platform: extracted.platform || platform.name,
          product_url: extracted.product_url || tab.url,
          product_name: extracted.product_name || "Browser Extracted Product",
          product_image: extracted.product_image || null,
          total_reviews_on_site: extracted.total_reviews_on_site ?? null,
          reviews: extracted.reviews,
        },
      });

      if (!response || !response.ok) {
        setStep("reset");
        setStatus(
          response && response.error ? response.error : "Analysis failed.",
          "Next step: check the backend URL in extension settings or try again."
        );
        return;
      }

      setStep("done");
      setStatus("Analysis complete.");
      renderSummary(response.data);
    } catch (err) {
      setStep("reset");
      setStatus(`Error: ${err.message || err}`, "Next step: reload the tab and try again.");
    } finally {
      analyzeBtn.disabled = false;
    }
  });
});
