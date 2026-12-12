# VeriTrust AI — Chrome Extension (Manifest V3)

Reads visible customer reviews from the e-commerce product/review page you are already viewing in Chrome and sends them (with author names SHA-256 hashed) to your VeriTrust AI backend (`/api/analyze_batch`).

## Installation (Load Unpacked)
1. Open `chrome://extensions/` in Chrome.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select this `extension/` folder.
4. Open Extension **Settings** (`options.html`) to set the backend URL (default: Render URL; `http://127.0.0.1:5000` for local development).

## Privacy & Permissions
- Uses only `activeTab`, `scripting`, and `storage`, plus host permissions restricted to the 7 supported e-commerce domains and your backend.
- **Never** sends cookies, login tokens, or browsing history (`credentials: "omit"`).
- Requires explicit first-use consent before reading any page.

## Fixing Broken Selectors (`selectors.json`)
E-commerce sites frequently update their DOM classes. All CSS selectors live in `extension/selectors.json`. When a selector breaks, update the relevant platform array in `selectors.json`—no code changes required.

## Current Extractor Verification Status
| Platform | Status | Notes |
| :--- | :---: | :--- |
| Flipkart | **Pending real browser HTML sample** | Awaiting user-provided DOM sample before finalizing `selectors.json`. |
| Amazon | **Pending real browser HTML sample** | Awaiting user-provided DOM sample before finalizing `selectors.json`. |
| Myntra | **Pending real browser HTML sample** | Awaiting user-provided DOM sample before finalizing `selectors.json`. |
| Meesho | **Pending real browser HTML sample** | Awaiting user-provided DOM sample before finalizing `selectors.json`. |
| Ajio | **Pending real browser HTML sample** | Awaiting user-provided DOM sample before finalizing `selectors.json`. |
| Croma | **Pending real browser HTML sample** | Awaiting user-provided DOM sample before finalizing `selectors.json`. |
| Reliance Digital | **Pending real browser HTML sample** | Awaiting user-provided DOM sample before finalizing `selectors.json`. |
