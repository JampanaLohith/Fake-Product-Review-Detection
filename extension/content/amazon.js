(function () {
  window.__VERITRUST_EXTRACT__ = async function (options = {}) {
    const selectors = await window.VeriTrustCommon.loadSelectors();
    const cfg = selectors.amazon;
    const maxPages = options.maxPages || 3;
    const result = await window.VeriTrustCommon.collectWithPagination(
      document, "Amazon", cfg, window.location.href, maxPages, 1500
    );
    return { platform: "Amazon", product_url: window.location.href, ...result };
  };
})();
