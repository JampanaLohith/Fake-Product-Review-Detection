# VeriTrust AI — Human Labeling Guide

> **Important:** No one can verify with certainty whether an online review is fake just by reading it. Human labels are **noisy proxy judgments**, not verified ground truth.

---

## Core Principle: Blind Labeling
When using `/label`, label reviews strictly from the review text and basic metadata (product name, rating, date, verified flag). Never rely on model predictions, trust scores, or aggregate behavior signals.

---

## Label Definitions

### 1. `Likely Suspicious` (Keyboard: `S`)
Assign **Likely Suspicious** when the review shows strong deceptive, promotional, or spam-like cues such as:
- **Generic praise unrelated to the product:** e.g., *"Amazing best product ever!!"* with zero mention of how the product actually works.
- **Copied or templated text:** repetitive phrasing or boilerplate that reads like a template pasted across items.
- **Promotional / hype language:** unnatural urgency, seller praise, discount/referral plugs, or excessive exclamation marks/ALL CAPS without substance.
- **Details that do not match the product:** describes the wrong item, wrong category, or impossible features.
- **Extreme ungrounded attacks:** one-line competitor smears or *"scam/fraud"* claims with no concrete usage failure.

### 2. `Likely Genuine` (Keyboard: `G`)
Assign **Likely Genuine** when the review reflects a plausible real customer experience:
- **Specific details about use, problems, or comparisons:** mentions battery hours, fit/size, build material, delivery experience, or comparison to another model.
- **Balanced tone:** acknowledges both pros and minor cons (even if overall positive or negative).
- **Mixed / constructive content:** clearly explains *why* the reviewer liked or disliked the item.
- Note: A positive review with exclamation marks can still be **Likely Genuine**, and a calm negative review can still be **Likely Suspicious**.

### 3. `Unsure` (Keyboard: `U`)
Assign **Unsure** whenever the review is ambiguous, too brief/vague to judge fairly, or written in a language/dialect you cannot confidently evaluate.
- **All `Unsure` rows are excluded from training, validation, and testing.**

---

## Optional Reason Tags (Multi-Select)
- `generic praise`
- `unrelated to product`
- `copied or templated text`
- `promotional language`
- `very specific details`
- `balanced tone`
- `other`

---

## Quality Practices
- Spread labeling across many products (the `/label` page automatically interleaves products round-robin).
- If two labelers review the same item and disagree, the row is marked **`disputed`** and excluded from the final dataset.
- Run `python compute_agreement.py` after a second labeler finishes an overlap batch to measure percent agreement and Cohen's kappa.
