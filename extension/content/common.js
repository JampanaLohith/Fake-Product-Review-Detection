/**
 * VeriTrust AI — Shared Content Script Utilities
 * Reads visible DOM reviews using selectors.json, hashes authors with SHA-256,
 * and builds standardized ReviewRecord payloads without touching cookies or logins.
 */

(function (global) {
  "use strict";

  const VeriTrustCommon = {
    async loadSelectors() {
      const url = chrome.runtime.getURL("selectors.json");
      const resp = await fetch(url);
      if (!resp.ok) {
        throw new Error(`Failed to load selectors.json (HTTP ${resp.status})`);
      }
      return await resp.json();
    },

    async sha256Hex(value) {
      if (!value || typeof value !== "string") return null;
      const trimmed = value.trim();
      if (!trimmed) return null;
      const data = new TextEncoder().encode(trimmed);
      const hashBuffer = await crypto.subtle.digest("SHA-256", data);
      const hashArray = Array.from(new Uint8Array(hashBuffer));
      return hashArray.map((b) => b.toString(16).padStart(2, "0")).join("");
    },

    queryFirst(root, selectors) {
      if (!root || !Array.isArray(selectors)) return null;
      for (const sel of selectors) {
        if (!sel) continue;
        try {
          const el = root.querySelector(sel);
          if (el) return el;
        } catch (err) {
          console.warn(`[VeriTrust] Invalid selector "${sel}":`, err);
        }
      }
      return null;
    },

    queryAllFirstMatching(root, selectors) {
      if (!root || !Array.isArray(selectors)) return { elements: [], selectorUsed: null, failedSelectors: [] };
      const failedSelectors = [];
      for (const sel of selectors) {
        if (!sel) continue;
        try {
          const nodes = Array.from(root.querySelectorAll(sel));
          if (nodes.length > 0) {
            return { elements: nodes, selectorUsed: sel, failedSelectors };
          }
          failedSelectors.push(sel);
        } catch (err) {
          failedSelectors.push(sel);
          console.warn(`[VeriTrust] Selector error for "${sel}":`, err);
        }
      }
      return { elements: [], selectorUsed: null, failedSelectors };
    },

    parseRating(rawText) {
      if (!rawText || typeof rawText !== "string") return null;
      const m = rawText.trim().match(/(\d+(?:\.\d+)?)/);
      if (!m) return null;
      const val = parseFloat(m[1]);
      if (Number.isNaN(val) || val < 1.0 || val > 5.0) return null;
      return Math.round(val * 100) / 100;
    },

    parseHelpfulVotes(rawText) {
      if (!rawText || typeof rawText !== "string") return null;
      const m = rawText.replace(/,/g, "").match(/(\d+)/);
      if (!m) return null;
      const n = parseInt(m[1], 10);
      return Number.isNaN(n) || n < 0 ? null : n;
    },

    parseTotalReviews(rawText) {
      if (!rawText || typeof rawText !== "string") return null;
      const m = rawText.replace(/,/g, "").match(/(\d+)\s+reviews?/i);
      if (!m) return null;
      const n = parseInt(m[1], 10);
      return Number.isNaN(n) || n < 0 ? null : n;
    },

    joinTitleAndBody(title, body) {
      const t = (title || "").trim();
      const b = (body || "").trim();
      if (t && b && t.toLowerCase() !== b.toLowerCase()) {
        if (b.toLowerCase().includes(t.toLowerCase())) return b;
        return /[.!?]$/.test(t) ? `${t} ${b}` : `${t}. ${b}`;
      }
      return b || t;
    },

    sleep(ms) {
      return new Promise((resolve) => setTimeout(resolve, ms));
    },

    async extractCurrentPage(doc, platformName, cfg, pageUrl) {
      if (!cfg || !Array.isArray(cfg.review_container) || cfg.review_container.length === 0) {
        return {
          reviews: [],
          product_name: null,
          product_image: null,
          total_reviews_on_site: null,
          selector_error: `Selectors for ${platformName} are not configured yet in selectors.json.`,
        };
      }

      const nameEl = this.queryFirst(doc, cfg.product_name);
      const product_name = nameEl ? nameEl.textContent.trim() : (doc.title || null);

      const imgEl = this.queryFirst(doc, cfg.product_image);
      let product_image = imgEl ? (imgEl.getAttribute("src") || imgEl.getAttribute("data-src") || null) : null;
      if (product_image && !product_image.startsWith("https://")) {
        product_image = null;
      }

      const totalEl = this.queryFirst(doc, cfg.total_reviews);
      const total_reviews_on_site = totalEl ? this.parseTotalReviews(totalEl.textContent) : null;

      const { elements, failedSelectors } = this.queryAllFirstMatching(doc, cfg.review_container);
      if (elements.length === 0) {
        const failedStr = failedSelectors.join(", ") || "(none)";
        console.warn(`[VeriTrust] No review containers matched on ${platformName}. Tried: ${failedStr}`);
        return {
          reviews: [],
          product_name,
          product_image,
          total_reviews_on_site,
          selector_error: `No reviews matched configured selectors (${failedStr}).`,
        };
      }

      const reviews = [];
      for (const node of elements) {
        const titleEl = this.queryFirst(node, cfg.review_title);
        const textEl = this.queryFirst(node, cfg.review_text);
        const bodyText = textEl ? textEl.textContent.trim() : "";
        const titleText = titleEl ? titleEl.textContent.trim() : "";
        const review_text = this.joinTitleAndBody(titleText, bodyText);
        if (!review_text) continue;

        const ratingEl = this.queryFirst(node, cfg.rating);
        const rating = ratingEl ? this.parseRating(ratingEl.textContent) : null;

        const authorEl = this.queryFirst(node, cfg.author);
        const author = authorEl ? await this.sha256Hex(authorEl.textContent) : null;

        const dateEl = this.queryFirst(node, cfg.date);
        const date = dateEl ? dateEl.textContent.trim() || null : null;

        const badgeEl = this.queryFirst(node, cfg.verified_badge);
        const badgeText = badgeEl ? badgeEl.textContent.toLowerCase() : "";
        const matchTerm = (cfg.verified_text_match || "verified").toLowerCase();
        const verified = badgeEl && badgeText.includes(matchTerm) ? true : null;

        const helpfulEl = this.queryFirst(node, cfg.helpful_votes);
        const helpful_votes = helpfulEl ? this.parseHelpfulVotes(helpfulEl.textContent) : null;

        reviews.push({
          review_text,
          rating,
          author,
          date,
          verified,
          helpful_votes,
          source: "browser_extension",
          product_url: pageUrl,
        });
      }

      return {
        reviews,
        product_name,
        product_image,
        total_reviews_on_site,
        selector_error: null,
      };
    },

    async collectWithPagination(doc, platformName, cfg, pageUrl, maxPages = 3, delayMs = 1500) {
      const cappedPages = Math.min(Math.max(1, maxPages), 3);
      const seen = new Set();
      const allReviews = [];
      let meta = { product_name: null, product_image: null, total_reviews_on_site: null, selector_error: null };

      for (let page = 1; page <= cappedPages; page++) {
        const res = await this.extractCurrentPage(doc, platformName, cfg, pageUrl);
        if (page === 1) {
          meta = {
            product_name: res.product_name,
            product_image: res.product_image,
            total_reviews_on_site: res.total_reviews_on_site,
            selector_error: res.selector_error,
          };
        }
        if (res.selector_error && allReviews.length === 0) {
          return { ...meta, reviews: [] };
        }

        let added = 0;
        for (const r of res.reviews) {
          const key = r.review_text.toLowerCase().replace(/\s+/g, " ").trim();
          if (key && !seen.has(key)) {
            seen.add(key);
            allReviews.push(r);
            added++;
          }
        }
        if (added === 0 || page === cappedPages) break;

        const nextBtn = this.queryFirst(doc, cfg.next_page_button);
        if (!nextBtn || nextBtn.disabled || nextBtn.getAttribute("aria-disabled") === "true") {
          break;
        }
        nextBtn.click();
        await this.sleep(delayMs);
      }

      return { ...meta, reviews: allReviews };
    },
  };

  global.VeriTrustCommon = VeriTrustCommon;
})(window);
