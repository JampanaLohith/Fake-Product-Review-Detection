(function () {
  window.__VERITRUST_EXTRACT__ = async function (options = {}) {
    const selectors = await window.VeriTrustCommon.loadSelectors();
    const cfg = selectors.ajio;
    const maxPages = options.maxPages || 3;
    const result = await window.VeriTrustCommon.collectWithPagination(
      document, "Ajio", cfg, window.location.href, maxPages, 1500
    );
    return { platform: "Ajio", product_url: window.location.href, ...result };
  };
})();
