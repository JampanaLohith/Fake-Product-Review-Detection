const DEFAULT_BACKEND_URL = "https://fake-product-review-detection.onrender.com";

function validateBackendUrl(raw) {
  const val = (raw || "").trim().replace(/\/+$/, "");
  if (
    !val.startsWith("https://") &&
    !val.startsWith("http://127.0.0.1:") &&
    !val.startsWith("http://localhost:")
  ) {
    return null;
  }
  return val;
}

document.addEventListener("DOMContentLoaded", async () => {
  const input = document.getElementById("backendUrlInput");
  const status = document.getElementById("saveStatus");

  const stored = await chrome.storage.sync.get({ backendUrl: DEFAULT_BACKEND_URL });
  input.value = stored.backendUrl || DEFAULT_BACKEND_URL;

  function showStatus(msg, kind) {
    status.textContent = msg;
    status.className = kind || "";
  }

  document.getElementById("localDevBtn").addEventListener("click", () => {
    input.value = "http://127.0.0.1:5000";
    showStatus("Localhost URL filled. Click Save Settings to apply.", "");
  });

  document.getElementById("saveBtn").addEventListener("click", async () => {
    const val = validateBackendUrl(input.value);
    if (!val) {
      showStatus("Invalid URL. Must use https:// or localhost/127.0.0.1 for local development.", "err");
      return;
    }
    await chrome.storage.sync.set({ backendUrl: val });
    showStatus(`Saved backend URL: ${val}`, "ok");
  });

  document.getElementById("testConnBtn").addEventListener("click", async () => {
    const val = validateBackendUrl(input.value);
    if (!val) {
      showStatus("Invalid URL. Enter a valid https:// or localhost URL first.", "err");
      return;
    }
    showStatus("Testing connection...", "");
    try {
      const resp = await fetch(val, { method: "GET" });
      if (resp.ok) {
        showStatus(`Connected (HTTP ${resp.status}). Backend is reachable.`, "ok");
      } else {
        showStatus(`Reached server, but received HTTP ${resp.status}.`, "err");
      }
    } catch (err) {
      showStatus(`Connection failed: ${err.message || err}`, "err");
    }
  });
});
