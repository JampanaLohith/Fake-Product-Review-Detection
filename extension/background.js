/**
 * VeriTrust AI — Manifest V3 Background Service Worker
 * Handles sending extracted review batches to /api/analyze_batch on user click.
 */

const DEFAULT_BACKEND_URL = "https://fake-product-review-detection.onrender.com";

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message && message.type === "ANALYZE_BATCH") {
    handleAnalyzeBatch(message.payload)
      .then((res) => sendResponse({ ok: true, data: res }))
      .catch((err) => sendResponse({ ok: false, error: err.message || String(err) }));
    return true; // Keep message channel open for async response
  }
});

async function getBackendUrl() {
  const stored = await chrome.storage.sync.get({ backendUrl: DEFAULT_BACKEND_URL });
  let url = (stored.backendUrl || DEFAULT_BACKEND_URL).trim().replace(/\/+$/, "");
  return url || DEFAULT_BACKEND_URL;
}

async function handleAnalyzeBatch(payload) {
  const backendUrl = await getBackendUrl();
  const endpoint = `${backendUrl}/api/analyze_batch`;

  const resp = await fetch(endpoint, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "omit", // Never send cookies or logins
    body: JSON.stringify(payload),
  });

  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.error || `Backend returned HTTP ${resp.status}`);
  }
  if (!data.report_url && data.analysis_id) {
    data.report_url = `${backendUrl}/product_result/${data.analysis_id}`;
  } else if (data.report_url && data.report_url.startsWith("/")) {
    data.report_url = `${backendUrl}${data.report_url}`;
  }
  return data;
}
