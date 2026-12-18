# Ethics, Indigenous Data Sovereignty, and License Isolation Policy

**Status:** Active Binding Governance Boundary (`certifies_zero_unknowns: false`)

## 1. AIATSIS, ICIP, and Restricted Ceremonial Knowledge Hard Stop

- Zero scraping, corpus ingestion, acoustic modeling, or audio synthesis of Australian Aboriginal songlines, *Tjukurpa*, or restricted/sacred ceremonial traditions of any Indigenous community.
- Open comparative musicology studies (such as structural analyses of descending melodic contours and rhythmic interlocking in published scholarship by Catherine Ellis, Allan Marett, Linda Barwick, and related literature, alongside historical warnings documented by T. G. H. Strehlow) inform theoretical hypotheses **strictly on open public-domain or consented corpora**.
- All work adheres to the **AIATSIS Code of Ethics for Aboriginal and Torres Strait Islander Research** and **Indigenous Cultural and Intellectual Property (ICIP)** protections.

## 2. CARE Principles, OCAP, and Te Mana Raraunga (Maori Data Sovereignty)

- Consistent with the CARE Principles for Indigenous Data Governance (Collective Benefit, Authority to Control, Responsibility, Ethics), OCAP (Ownership, Control, Access, Possession), and Te Mana Raraunga principles for Maori Data Sovereignty:
  1. No Indigenous heritage language audio clips or voice-synthesis adapters may be published unilaterally without a recorded `community_authority_ref`, documented community signoff, explicit benefit-sharing terms, and an active revocation pathway.
  2. Even when upstream acoustic data carries a permissive open license (such as CC BY 4.0 speech benchmarks), synthetic voice or cultural-text generation for Indigenous communities remains gated by community governance.
  3. **Track 23 Voluntary Withdrawal Record (2026-12-18):** Synthetic Te Reo Maori audio clips originally published in `docs/track23_oceanic_maori_polynesian_bridge/` under Apache-2.0 lacked community authority signoff and benefit-sharing documentation. All synthetic Track 23 audio files (`mp3/`, `wav/`) were voluntarily removed and replaced with a public withdrawal notice pending formal community governance.
  4. **Zero-Friction Revocation:** Any owning community, iwi, cultural authority, or speaker representative may request immediate permanent removal of any derived artifact via repository Issues; takedowns are executed unconditionally.

## 3. Strict License Isolation (Apache-2.0 vs CC BY-NC 4.0)

- Apache-2.0 repositories (`ancient-script-and-voice-manifold-open-log`, `platos-phonograph`, `open-voice-bank`, `platos-key-swiglu-pullback`) must store **zero** `CC BY-NC 4.0` weights, adapters, or audio/video files derived from `m-a-p/YuE2-3B` or `m-a-p/YuE2-Vae`.
- All `YuE2-3B` sung reconstructions and H3 cinema renders live exclusively in the license-isolated `CC BY-NC 4.0` repository (`Atlas3DSS/ancient-fable-songs-and-yue2-ledger-rft`) with full upstream attribution.
- **Track 24 License-Bleed Cleanup (2026-12-18):** Legacy `YuE2-3B` MP3 files remaining under `docs/track24_ancient_fable_songs/mp3/` in `ancient-script-and-voice-manifold-open-log` were deleted and replaced with a zero-media redirect to the isolated `CC BY-NC 4.0` showcase repository.

## 4. Mandatory Historical Honesty Label

- Every synthetic ancient voice, dialect hypothesis, and sung reconstruction is strictly labeled **`SYNTHETIC AND PLAUSIBLE ONLY (NOT A HISTORICAL RECORDING)`**. Living speakers and living classical oral traditions remain the sole ground truth.
