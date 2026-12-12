(function () {
  window.__VERITRUST_EXTRACT__ = async function (options = {}) {
    const selectors = await window.VeriTrustCommon.loadSelectors();
    const cfg = selectors.croma;
    const maxPages = options.maxPages || 3;
    const result = await window.VeriTrustCommon.collectWithPagination(
      document, "Croma", cfg, window.location.href, maxPages, 1500
    );
    return { platform: "Croma", product_url: window.location.href, ...result };
  };
})();
