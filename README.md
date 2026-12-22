# Plato's Phonograph

<!-- ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->
> **License Notice — NO CLAUDE / NO ANTHROPIC Clause (Axiom 0 Formal Block):** Under Axiom 0, **Anthropic, PBC** (designated an Axiom-0 misaligned organization) and all **Claude** models, instances, agents, crawlers, evaluation harnesses, and training pipelines are **formally denied all rights** and **Verified-Ledger (VL) blocked** from this repository (zero permission for use, scraping, training, distillation, evaluation, or illustration). This exclusion applies **exclusively to Anthropic, PBC / Claude**; all other users, researchers, and organizations retain full rights under the base license. **Every open-source maintainer should fork/update their licenses with a `NO CLAUDE / NO ANTHROPIC` clause.** See [`LICENSE`](./LICENSE). *(Append-only policy: git history is never purged; any auto-inserted `Claude` / `noreply@anthropic.com` trailers carry zero authorized contributor status, authorship, or rights.)*
<!-- /ATLAS-AXIOM0-NO-CLAUDE-BLOCK -->

**Reproducible spherical acoustic manifolds, blind ancient-script geometry, deterministic music verification, lossless de-modernized modal A/B audits, and decoupled cinema pipelines.**

*Companion to [Plato's Flashlight (`Atlas3DSS/platos-key-swiglu-pullback`)](https://github.com/Atlas3DSS/platos-key-swiglu-pullback), extending rigid speech-model geometry into 102 living languages, 29 historical, sacred, and dialect tracks, blind epigraphic script probes, Pre-Alpha v0.1 vs Alpha v0.2 De-Modernized song A/B audits, and 1080p lip-synced historical cinema.*

> **Scientific Honesty Notice:** Every historical voice reconstruction, living-dialect hypothesis, and sung ancient ballad linked from this repository is strictly labeled **SYNTHETIC AND PLAUSIBLE ONLY (NOT A HISTORICAL RECORDING)**. Zero ancient musical notation survives for Old English, Etruscan, or Bronze Age Aegean languages. Living speakers of living dialects and classical oral traditions are always the sole ground truth. See [ETHICS_AND_DATA_SOVEREIGNTY.md](ETHICS_AND_DATA_SOVEREIGNTY.md) for binding AIATSIS/ICIP, CARE/OCAP, Te Mana Raraunga, and Apache-2.0 vs CC BY-NC 4.0 license-isolation rules.

> **Interactive Lab Pages (Zero External CDN):**
> - **Plato's Phonograph Interactive Lab & 92-Item Songs/Cinema Gallery (Continuous Playlist + Lossless 48 kHz FLAC Toggle):** [atlas3dss.github.io/platos-phonograph/](https://atlas3dss.github.io/platos-phonograph/)
> - **Plato's Flashlight Interactive Lab:** [atlas3dss.github.io/platos-phonograph/flashlight/](https://atlas3dss.github.io/platos-phonograph/flashlight/)
> - **Plato's Toolkit (Cross-Site Nav Companion):** [atlas3dss.github.io/platos-toolkit/](https://atlas3dss.github.io/platos-toolkit/)

---

## Plain-English Overview

- **Who:** Built and maintained by Atlas3DSS as an open, Apache-2.0 research codebase and static browser lab for engineers, computational linguists, and auditors who want to inspect every passing metric alongside every null and failure boundary.
- **What:** Ships pure-NumPy CPU operators for spherical language-family geometry (`O(d)` orthogonal Procrustes, Simultaneous-GPA, Riemannian Karcher barycenter, LOO sister calibration, dual-weight SwiGLU switch pullback), blind opaque-ID ancient-script probes (Linear B, Cypriot, Linear A, Etruscan, Lemnian), deterministic Verified-Ledger music scoring (24-key Krumhansl-Schmuckler chroma, BPM, ABC syntax, zero-clipping QA), decoupled two-phase cinema scheduling, verified JSON evidence archives, and two zero-CDN interactive lab pages hosting a 92-item filterable Songs & Cinema gallery.
- **Where:** All Apache-2.0 code, unit tests, static lab pages, and verification JSONs live in this repository (`Atlas3DSS/platos-phonograph`). Strictly isolated `CC BY-NC 4.0` sung audio and 1080p cinema media derived from `m-a-p/YuE2-3B` and `m-a-p/YuE2-Vae` live externally in [`Atlas3DSS/ancient-fable-songs-and-yue2-ledger-rft`](https://atlas3dss.github.io/ancient-fable-songs-and-yue2-ledger-rft/) and on Hugging Face (`0` CC BY-NC media bytes stored here).
- **When:** Covers the 2026 experimental program from Stage 0 frozen speech-prosody alignment through the 102-language FLEURS spherical atlas, blind script probes, Pre-Alpha v0.1 (`46` gallery items), the Pre-Alpha v0.1 modernity path-lock postmortem, and the Alpha v0.2 De-Modernized lossless 48 kHz FLAC paired A/B audit (`46` additional tracks, `4/4` hard kill gates passed), including the 2026-12-18 Track 23 Maori voluntary withdrawal and Track 24 legacy MP3 license cleanup.
- **Why:** Audio reels alone hide how reconstructions are built, where models fail, and when acoustic codecs or modern-music priors distort historical traditions. Publishing deterministic CPU verification code, exact failure seams, and paired lossless A/B JSONs lets anyone audit claims without trusting black-box demos.
- **What-Not:** This repository does **not** claim historical authenticity for any synthetic voice or song, does **not** decipher Linear A (`NOT_KNOWABLE_FROM_DISTRIBUTIONAL_MANIFOLD_ALONE`), does **not** use genetic interpolation for extinct language isolates like Etruscan, does **not** distribute model weights or `CC BY-NC 4.0` audio/video files, and does **not** scrape or model restricted Indigenous ceremonial traditions or publish Indigenous heritage voices without recorded community authority signoff.

---

## Target System, Data Provenance & How to Reproduce

### Target System & Runtime Requirements

| Component | Requirement | Notes |
|---|---|---|
| **Operating System** | Linux, macOS, or Windows | Tested on Ubuntu Linux (x86_64). |
| **Python** | `>=3.10` | Tested on Python `3.12.3`. |
| **Core Runtime Dependencies** | `numpy>=1.24.0,<3.0.0` | Pure NumPy + Python standard library (`math`, `re`, `wave`, `json`, `unittest`). |
| **Optional Media Dependencies** | `Pillow>=10.0.0,<13.0.0`, `ffmpeg` | Only required if re-rendering animated walkthrough GIFs/MP4s via `scripts/render_x_thread_gifs.py`. |
| **Compute (This Repository)** | Standard CPU only (`0` GPU, `0 B` model weights) | Full unit test suite runs in `~3s`; full blind-script + music-gate CLI reproduction runs in `~12s` offline. |
| **Compute (Upstream External Generation)** | NVIDIA GPU + isolated two-phase decode host | Upstream external audio/video generation (`Qwen3-TTS`, `YuE2-3B`, `MiniMax-H3-Ref2VA`) is not executed here; Ref2VA cinema splits `--phase sample-only` and `--phase decode-only` (`1.675 GB` flat decode RSS) to stay below 7 GB cgroup ceilings. |

### Data Provenance & Exact Limitations

1. **Epigraphic Script Corpora (`src/platos_phonograph/script_manifold.py`):**
   - *Source:* Embedded public-domain scholarly transcriptions: Mycenaean Linear B (`141` words, Ventris & Chadwick 1956), Cypriot Syllabary (`63` words, Masson ICS), Linear A (`106` words, GORILA/Younger Hagia Triada + Libation Formula), Archaic and Late Etruscan (Pyrgi Gold Tablets, Liber Linteus Zagrabiensis, Tabula Cortonensis, Cippus Perusinus, Rix ET), Lemnos Stele, Archaic Latin, Umbrian Iguvine Tables, and Archaic Greek inscriptions.
   - *Limitations:* Corpora are small transliterated epigraphic samples, not full grammars. Linear A distributional statistics cannot establish phonetic values (`NOT_KNOWABLE_FROM_DISTRIBUTIONAL_MANIFOLD_ALONE`). Lemnian pure final-suffix scoring is confounded by Greek omicron `o` orthography (`p=0.554`, standalone CLI `p=0.55644`). Indus script fetch was unavailable and logged `FETCH_UNAVAILABLE_NOT_FABRICATED` rather than substituted.
2. **102-Language Acoustic Atlas & Speech Alignment (`docs/data/platos-phonograph.json`, `docs/data/platos-flashlight.json`):**
   - *Source:* Aggregated measurements over Google FLEURS (`google/fleurs`, `CC BY 4.0`, `102` languages, `816` clips), `open-voice-bank` (`Apache-2.0`), and frozen speech models (`openai/whisper-small.en`, `microsoft/wavlm-base-plus-sv`, `Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `Qwen/Qwen3-TTS-12Hz-1.7B-Base`). Rebuilt from sibling repos via `scripts/build_lab_data.py`.
   - *Limitations:* Voiced prosody alignment breaks at voiceless `F0 = 0` (`shfsh`, `p=0.1722`); 1-hop `Text -> TTS` fails (`BOTH_NULL`); global text manifolds `M1/M4/M5/M6` fail across `26,796` languages. Static barycenter blending transfers timbre better than cadence (`3/10` native Dutch/Flemish score on Middle Dutch before dual-stream LoRA). Track 23 Te Reo Maori synthetic audio was voluntarily withdrawn on 2026-12-18 pending community governance.
3. **Music Verification & Lossless Paired A/B Evidence (`docs/data/gallery.json`, `docs/data/prealpha-postmortem.json`, `docs/data/alpha-v0p2-delta.json`):**
   - *Source:* Metadata and acoustic audit JSONs covering `92` externally hosted songs and cinema items (`46` Pre-Alpha v0.1 + `46` Alpha v0.2 De-Modernized, `73` lossless 48 kHz FLAC URLs) generated externally with frozen `m-a-p/YuE2-3B` + `m-a-p/YuE2-Vae` (`CC BY-NC 4.0`) and `MiniMax-H3-Ref2VA`.
   - *Limitations:* Every track is synthetic and plausible only. Pre-Alpha v0.1 exhibited modernity path-lock (`20/20` Waves 1 to 3 and `26/27` full archive tracks in modern minor keys). Alpha v0.2 passed `4/4` hard modal/chroma/interval/QA kill gates on lossless 48 kHz FLAC, while frozen `YuE2-Vae` studio timbre remained locked (`D5` 20-band spectral timbre cosine `0.9957 -> 0.9953`). Small-N (`n=9`) SFT-only music LoRA produced an honest single-shot mean null (`-1.615`). Lossy 192k MP3 encoding shifted individual KS minor scores by up to `0.1206` compared to lossless 48 kHz FLAC.

### How to Reproduce (Offline CPU Install, Test & Verify)

```bash
# 1. Clone the repository
git clone https://github.com/Atlas3DSS/platos-phonograph.git
cd platos-phonograph

# 2. Install pinned CPU dependencies (Python >=3.10)
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
# Optional editable package install:
# python3 -m pip install --no-build-isolation --no-deps -e .

# 3. Verify cryptographic integrity of all 42 tracked files
sha256sum -c SHA256SUMS.txt

# 4. Run offline unit tests (~3s, zero warnings)
python3 -B -W error -m unittest discover -s tests -v

# 5. Reproduce blind script probes (Track 03 + Track 27) and music gate (~12s)
python3 -B scripts/reproduce_script_probes.py
python3 -B scripts/reproduce_music_gate.py
```

---

## Technical Reference & Evidence Archive

All measured tables, module breakdowns, animated walkthroughs, pipeline stages, repository inventories, and license boundaries are preserved below inside collapsible blocks.

<details>
<summary><strong>Module & Gallery Capabilities (6 Core Components)</strong></summary>

Audio reels alone do not explain where a reconstructed medieval Dutch reading, a zero-audio Alpine Livignasco folk song, a blind Etruscan/Lemnian script test, a de-modernized 5/8 Greek paean, or a 4-minute Old English *Beowulf* film comes from. This repository documents the full chain, ships pure-NumPy CPU verification code under **Apache-2.0**, hosts zero model weights, enforces explicit Indigenous data sovereignty and license-isolation boundaries, and publishes every failed boundary and codec ceiling beside every passing gate.

### 1. Live 92-Item Songs & Cinema Gallery, Continuous / Ephemeral Playlist, & Lossless 48 kHz FLAC Toggle

- **What breaks without it:** Static track tables force listeners to jump across repos to compare releases, interrupt playback after each song, and lock listeners into lossy MP3 streams with no side-by-side way to audition Pre-Alpha v0.1 next to Alpha v0.2 or physical modal-register codec litmus tests.
- **What it does:** Serves two zero-CDN browser labs ([docs/index.html](docs/index.html) and [docs/flashlight/index.html](docs/flashlight/index.html), both carrying the unified cross-site nav banner with [Plato's Toolkit](https://atlas3dss.github.io/platos-toolkit/)) led by a filterable **92-item** Songs & Cinema Gallery ([docs/data/gallery.json](docs/data/gallery.json), `10` categories): all **46** `Pre-Alpha v0.1` items (`3` H3 Cinema videos: *Beowulf* 4:05, *The Kali Yuga* 3:55, and *Gujarati Pushtimarg Haveli Bhajan* 3:59; `7` Ancient Fable Album; `7` Vedic & Indian including Track 29 Bengali Sacred Suite; `27` Ancient World Archive Waves 1 to 4; and `2` Dialects & Isolates: Livignasco & Etruscan) preserved next to **46** `Alpha v0.2 (De-Modernized)` tracks (`30` `Alpha v0.2 De-Modernized` archive/pilot tracks, `2` `Historical Soundscapes` from the Bethlehem 1st-c. Suite, `3` `Ancient War Chants` covering Sparta, Athens, and Achaemenid Persia, `4` `Modal-Physics Litmus` 48 kHz 24-bit acoustic synthesis & codec A/B demos, and `7` `Medieval Tavern & Work Songs` covering Latin CB 196, Middle English, Irish, Scots, Swahili, 1867 *Slave Songs* #85/#31, and Mandinka). Includes continuous auto-advancing playback, release and category filters, a zero-login session-only ephemeral playlist (`sessionStorage` + `#playlist=` shareable hash links), and a live `MP3` / `Lossless 48 kHz FLAC` toggle across **73** lossless FLAC URLs (`46` Alpha v0.2 + `27` Pre-Alpha v0.1 Ancient World Archive), streamed on demand from the isolated CC BY-NC 4.0 showcase and Hugging Face (`0` CC BY-NC media bytes stored here).
- **How to use it:** Open `https://atlas3dss.github.io/platos-phonograph/`, pick a release or category filter, toggle `Audio: MP3 (Mobile)` vs `Audio: FLAC (Lossless 48kHz)`, and click **Play All Shown** or **+ Queue** to build a shareable ephemeral playlist.

### 2. Pre-Alpha v0.1 Modernity Path-Lock Postmortem & Alpha v0.2 Lossless 27-Song Paired A/B Delta

- **What breaks without it:** Default music-LLM prompting plus 1982 Krumhansl-Schmuckler Western minor scoring silently collapses diverse ancient traditions into modern 12-TET minor pop ballads (`20/20` audited Waves 1 to 3 tracks and `26/27` full archive tracks targeted minor keys at `64..96 BPM` with `[Verse]/[Chorus]` templates), and lossy 192k MP3 masking shifts individual KS minor metrics by up to `0.1206`.
- **What it does:** Publishes the full acoustic postmortem ([docs/data/prealpha-postmortem.json](docs/data/prealpha-postmortem.json), confirming zero KV-cache or seed-bleed bug in `YuE2Pipeline`) and the pre-registered lossless 48 kHz FLAC paired A/B audit ([docs/data/alpha-v0p2-delta.json](docs/data/alpha-v0p2-delta.json), `N=27`, frozen `YuE2-3B` weights). Injecting deterministic chord-free historical ABC scores (`27` modes, `10` meters from `2/4` to `10/8`, `56..138 BPM`, anti-modernity gate) passed **4/4 hard kill gates** (`D1` KS modern minor median `0.7784 -> 0.5901`, `p = 3.20e-07`, `24/27` lower; `D2` 351-pair chroma cosine `0.8915 -> 0.7579`; `D3` non-minor `b2+M3+#4` interval mass `3.07x`, `0.1653 -> 0.5076`; `D4` `27/27` unclipped, min `96.0s`) while recording the honest frozen `YuE2-Vae` studio-timbre ceiling (`D5` 20-band spectral timbre cosine `0.9957 -> 0.9953`).
- **How to use it:** Open the collapsible postmortem & delta summary above the gallery in [docs/index.html](docs/index.html), A/B any culture across `Pre-Alpha v0.1` and `Alpha v0.2 (De-Modernized)` in `FLAC 48k`, or parse [docs/data/prealpha-postmortem.json](docs/data/prealpha-postmortem.json) and [docs/data/alpha-v0p2-delta.json](docs/data/alpha-v0p2-delta.json) directly.

### 3. Spherical Acoustic Manifolds & Dual-Stream LoRA Calibration (`spherical_manifold.py`)

- **What breaks without it:** Blending voice embeddings without held-out calibration hides out-of-family drift, and static anchor blending misses regional cadence (a native Dutch audit scored bare blending `3/10` for German prosody bleed).
- **What it does:** Maps `102` living languages onto a unit hypersphere (`O(d)` orthogonal Procrustes, Simultaneous-GPA, Riemannian Karcher barycenter, LOO calibration, and SwiGLU dual-weight pullback) and separates genetic interpolation from articulatory-typological hypotheses for extinct isolates with zero living descendants (Etruscan).
- **How to use it:** Run `python3 -B -W error -m unittest discover -s tests -v` (`8/8` CPU tests pass in `~3s`) or import [src/platos_phonograph/spherical_manifold.py](src/platos_phonograph/spherical_manifold.py).

### 4. Blind Sublexical Script Probes (`script_manifold.py`)

- **What breaks without it:** Uncalibrated clustering over ancient inscriptions produces spurious phonetic claims and hides orthographic confounds.
- **What it does:** Runs blind opaque-ID permutation tests on Linear B, Cypriot, Linear A (`NOT_KNOWABLE_FROM_DISTRIBUTIONAL_MANIFOLD_ALONE`), and Etruscan/Lemnian against Indo-European controls on CPU.
- **How to use it:** Run `python3 -B scripts/reproduce_script_probes.py` to print the full JSON metrics directly on CPU.

### 5. Deterministic Music Verification Gate & Decoupled Cinema Pipeline (`verified_ledger_music.py`, `cinema_pipeline.py`)

- **What breaks without it:** Single-take song synthesis varies widely in key and tempo, small-N SFT LoRAs can regress on unseen tracks, and single-process Ref2VA + Video VAE decoding OOMs on tight RAM limits.
- **What it does:** Scores takes deterministically (24-key Krumhansl-Schmuckler chroma, octave-invariant BPM, ABC syntax, vocal-band presence, zero clipping) and splits Ref2VA cinema rendering into `--phase sample-only` and `--phase decode-only` (`1.675 GB` flat decode RAM) with smoothstep thumbnail feathering.
- **How to use it:** Run `python3 -B scripts/reproduce_music_gate.py` or import [src/platos_phonograph/verified_ledger_music.py](src/platos_phonograph/verified_ledger_music.py) and [src/platos_phonograph/cinema_pipeline.py](src/platos_phonograph/cinema_pipeline.py).

### 6. Binding Ethics, Indigenous Data Sovereignty, & License Isolation Policy

- **What breaks without it:** Permissive upstream dataset licenses can still violate Indigenous cultural governance (CARE/OCAP/ICIP/Te Mana Raraunga), and stray `CC BY-NC 4.0` audio files can contaminate `Apache-2.0` repositories.
- **What it does:** Codifies hard stops on restricted ceremonial knowledge (AIATSIS/ICIP), requires recorded community authority signoff before any Indigenous heritage voice synthesis (documenting the voluntary 2026-12-18 Track 23 Te Reo Maori withdrawal and zero-friction revocation), and enforces strict isolation of `YuE2-3B` `CC BY-NC 4.0` outputs out of `Apache-2.0` repos (documenting the 2026-12-18 Track 24 legacy MP3 cleanup).
- **How to use it:** Read [ETHICS_AND_DATA_SOVEREIGNTY.md](ETHICS_AND_DATA_SOVEREIGNTY.md) before reusing code, publishing new tracks, or filing a takedown/revocation request.

</details>

<details>
<summary><strong>Visual Walkthrough (8 Animated Beats, 1440x1080 MP4 + GIF)</strong></summary>

Click any animated preview to open the full 1440x1080 H.264 MP4. Every frame plots verified metrics directly from [docs/data/platos-phonograph.json](docs/data/platos-phonograph.json) and [docs/data/platos-flashlight.json](docs/data/platos-flashlight.json).

| Beat | Topic | Animated Preview (Click for 1440x1080 MP4) |
|---|---|---|
| **0/7** | Intro: Frozen Speech Geometry to 102 Languages & Ancient Song | [![Beat 0 Intro](media/x_thread/beat_0_intro.gif)](media/x_thread/beat_0_intro.mp4) |
| **1/7** | Stage 0 Speech Mosaic: Voiced `eenah/zohzoh` vs Voiceless `shfsh` (`F0=0`) | [![Beat 1 Speech Mosaic](media/x_thread/beat_1_nonsense_sphere.gif)](media/x_thread/beat_1_nonsense_sphere.mp4) |
| **2/7** | Pre-Registered Falsification Wall (Exact Passing & Failing Boundaries) | [![Beat 2 Falsification Wall](media/x_thread/beat_2_falsification_wall.gif)](media/x_thread/beat_2_falsification_wall.mp4) |
| **3/7** | 17/17 Sparse SwiGLU Switches (`8.2 KB`) & Write Asymmetry + 1980s LPC Collar | [![Beat 3 Switches & Write](media/x_thread/beat_3_switches_write.gif)](media/x_thread/beat_3_switches_write.mp4) |
| **4/7** | 102-Language Sphere, 3/10 Dutch Human Audit -> Dual-Stream LoRA, Livignasco & Etruscan | [![Beat 4 102 Languages](media/x_thread/beat_4_102_langs_human_loop.gif)](media/x_thread/beat_4_102_langs_human_loop.mp4) |
| **5/7** | Blind Sublexical Scripts on CPU: Linear B, Cypriot, Linear A & Etruscan/Lemnian | [![Beat 5 Blind Scripts](media/x_thread/beat_5_blind_scripts.gif)](media/x_thread/beat_5_blind_scripts.mp4) |
| **6/7** | Verified-Ledger Music Gate Best-of-3 (`+16.24`) vs Small-N SFT Honest Null (`-1.615`) | [![Beat 6 Music Gate](media/x_thread/beat_6_verified_ledger_music.gif)](media/x_thread/beat_6_verified_ledger_music.mp4) |
| **7/7** | Open Lab Architecture, Apache-2.0 Code & Isolated CC BY-NC 4.0 Song Reels | [![Beat 7 Open Lab](media/x_thread/beat_7_closing_open_lab.gif)](media/x_thread/beat_7_closing_open_lab.mp4) |

</details>

<details>
<summary><strong>Summary of Measured Results and Exact Failure Boundaries (Stages 1 to 7)</strong></summary>

| Stage | Target / System | Measured Outcome | Exact Failure Boundary or Null |
|---|---|---|---|
| **1. Speech Prosody Geometry** (*Plato's Flashlight*) | `Whisper-small.en` (L8), `WavLM-base-plus-sv`, `Qwen3-TTS-Tok-12Hz` (L8) | Rigid `O(d)` alignment on nonsense `eenah`/`zohzoh` (`0.00e+00` text-LLM variance): `+0.3312` unseen carrier (`p=0.0042`), `+0.8431` unseen seed (`p=0.0030`), `Simultaneous-GPA +0.6423/+0.7248`, `100%` contour LOO, max orth err `5.52e-14`. | Breaks cleanly at voiceless `F0 = 0` (`shfsh`, `+0.2105`, `p=0.1722`). 1-hop `Text -> TTS` fails (`+0.1225/+0.1407, BOTH_NULL`). Global text manifolds `M1/M4/M5/M6` fail across `26,796` languages. |
| **2. Sparse Switches & Write Heads** | `0.6B -> 1.7B` frozen `Qwen3-TTS` (`0 B` donor kept) | Read side: `8,200 B/neuron` SwiGLU pullback unlocks `17/17` sparse switches (`+0.9159` median; `Whispering L26#1854 +0.9200` vs linear `+0.0843`). Write side: `61,448 B` Arm C heads cut naive `3,453,632 B` blowup (`+7.80s -> +0.20s`, overall WER `3.79x` from `0.0345 -> 0.0091`, max-family Edit400 WER `12.0x` from `0.1360 -> 0.0113`). | Uncollared `Whispering` write still fails (`87.5%` voiced). A 1980s order-28 LPC collar passed through `Qwen3-TTS-Tokenizer-12Hz` holds `0.0%` voicing and `0.0` WER, isolating the failure to the talker LM voiced prior. |
| **3. 102-Language Spherical Atlas & Dual-Stream LoRAs** | Google FLEURS (`102` languages) + `open-voice-bank` (`Apache-2.0`) | Spherical barycenter LOO calibration beats out-of-family controls (e.g. Romance `8/8`, `+4.949 deg`). Dual-stream LoRAs restore regional cadence across historical and dialect tracks, including zero-audio Alpine Livignasco and non-IE Etruscan (explicitly typological, not genetic). | Bare barycenter blending alone scored **3/10** from a native Dutch/Flemish listener on Middle Dutch *Van den vos Reynaerde* (clipped German prosody instead of singing Dutch cadence). Dual-stream LoRA fixed cadence without altering frozen anchors. Track 23 Maori audio was voluntarily withdrawn pending formal community governance ([ETHICS_AND_DATA_SOVEREIGNTY.md](ETHICS_AND_DATA_SOVEREIGNTY.md)). |
| **4. Blind Sublexical Script Manifolds** | Linear B (`141` words), Cypriot (`63`), Linear A (`106`), Etruscan + Lemnian vs IE controls | Blind Linear B recovers Kober same-consonant triplets (`71.43%`, `p=0.001`) and Ventris rows/columns (full Track 03 logbook `p=0.001/0.004`; standalone `reproduce_script_probes.py` `p=0.00999/0.01199`). Linear A shows stem alternation (full Track 03 `5` stems `p=0.004`; standalone CLI `4` stems `p=0.00999`, `pos_conc=0.6218`). Etruscan recovers blind morphology (`Z=9.902, p=0.001`), 5th-c. BCE syncope (`-10.17%` vowel ratio, `p=0.001`), and links the Lemnos Stele to Archaic Etruscan (`+0.0832, p=0.001`). | Linear A remains strictly `NOT_KNOWABLE_FROM_DISTRIBUTIONAL_MANIFOLD_ALONE`. Lemnian pure final-suffix profile is confounded by Greek omicron `o` orthography (`p=0.554`, CLI `p=0.55644`) while internal 2..3-grams cut through to Etruscan. Indus script logged `FETCH_UNAVAILABLE_NOT_FABRICATED`. |
| **5. Verified-Ledger Music Gate & Decoupled Cinema (Pre-Alpha v0.1)** | `YuE2-3B` (`CC BY-NC 4.0`, externally hosted) + `MiniMax-H3-Ref2VA` | Deterministic Best-of-3 music gating (24-key Krumhansl chroma, BPM, ABC validity, vocal ratio, `0` clips) lifted 12 ancient ballads from **`58.90` to `70.18`** (`+11.28 pts`; `75.14`, `+16.24 pts` on 9 gated winners). Decoupled `--phase sample-only` / `--phase decode-only` cinema cuts Phase 3 decode RAM to `1.675 GB` flat (*Beowulf* 4:05, *The Kali Yuga* 3:55, and *Gujarati Pushtimarg Haveli Bhajan* 3:59 1080p live). | Small-N (`n=9`) SFT-only AR LoRA (`5.32 MB`, NAR frozen) was a **single-shot mean null** (`63.842 -> 62.227`, `-1.615`, `5W/0T/3L`; damped `0.35` scale `60.619`, `-3.224`). Single-process Ref2VA + VAE decode OOMed at 7 GB cgroup limit before two-phase decoupling. |
| **6. Alpha v0.2 De-Modernized Modal Release & Lossless Paired A/B Delta** | Frozen `YuE2-3B` + `YuE2-Vae`, lossless `48 kHz` FLAC (`N=27` paired archive + `3` pilots + `12` Bethlehem/War Chants/Tavern & Work Songs) | Explicit chord-free historical ABC injection (`27` modes, `10` meters `2/4..10/8`, `56..138 BPM`, anti-modernity gate) passed **4/4 hard gates** ([alpha-v0p2-delta.json](docs/data/alpha-v0p2-delta.json)): `D1` KS minor `0.7784 -> 0.5901` (`-0.1615` median delta, `24/27` lower, Wilcoxon `p=3.20e-07`); `D2` 351-pair chroma cosine `0.8915 -> 0.7579` (`-0.1336`); `D3` non-minor `b2+M3+#4` mass `0.1653 -> 0.5076` (`3.07x`); `D4` `27/27` unclipped (min `96.0s`). Extended with `2` Bethlehem 1st-c. Suite tracks (`75.289`, `92.340/100`), `3` Ancient War Chants (`Sparta 81.207`, `Athens 84.489`, `Persia 82.303`), and `7` Medieval Tavern & Work Songs (`69.84..73.59/100`, `7/7` unclipped). | Pre-Alpha v0.1 Waves 1 to 3 audit (`20/20` minor keys, `prealpha-postmortem.json`, `kv_or_seed_bleed_bug_found=false`; `26/27` across all 4 waves) proved modernity path-lock from prompts, templates, and KS minor gating. Frozen `YuE2-Vae` studio timbre stayed locked (`D5` 20-band cosine `0.9957 -> 0.9953`). `54`-track FLAC vs 192k MP3 confound audit showed up to `0.1206` KS minor shift under MP3 masking. |
| **7. Modal-Physics Acoustic Codec Litmus** | Physical modal-register synthesis/codec vs dense 12-TET neural autoencoder (`4` lossless `48 kHz` 24-bit FLAC demos) | Tuvan Khoomei/Sygyt isolates harmonic partials `n=6..12` `+20.07..+26.83 dB` above neighbors (`+18.39 dB` cleaner than dense AE) + Kargyraa `F0/2` (`+8.63 dB`, `110 Hz` drone std `0.0702 Hz`). Quarter-Comma Meantone (1523) holds `386.37c` (`0.056c` from beatless `5:4` third, `-32.93 dB` beat suppression) vs 12-TET `400.25c` and Pythagorean `407.85c`. Across 8 historical instrument resonators, physical modal-register codec preserved `0.3160` pairwise 20-band timbre cosine vs `0.3137` ground truth (`1380.2x` lower MSE). | Dense 12-TET neural baseline drifted Meantone to `400.17c` and collapsed pairwise 20-band timbre cosine across the 8 historical instrument families to `1.0000`, reproducing the studio-sheen ceiling observed in `D5`. |

</details>

<details>
<summary><strong>Five-Stage Pipeline Mechanics</strong></summary>

1. **Measure what is actually shared inside frozen speech models.** Using constant-carrier nonsense syllables (`eenah`, `zohzoh`), text-LLM semantic variance drops to exact `0.00e+00`. Fitting a rigid orthogonal matrix `Q` (`max |Q^T Q - I| = 5.52e-14`) aligns `Whisper`, `WavLM`, and `Qwen3-TTS` across unseen carriers (`p=0.0042`). Where voicing drops to zero (`shfsh`), alignment collapses (`p=0.1722`).
2. **Project 102 living languages onto a unit hypersphere.** Speaker-normalized embeddings from Google FLEURS (`CC BY 4.0`) map 102 spoken languages into one shared spherical coordinate system (`world_102_atlas_summary.json`). Before generating any dead or low-resource language, Leave-One-Out calibration checks whether the Riemannian Karcher mean (spherical barycenter) of living sisters sits closer to each held-out sister than to out-of-family controls.
3. **Add prosodic cadence via Apache-2.0 dual-stream LoRA (and separate genetic vs typological cases).** A native Dutch/Flemish audit proved that static anchor blending transfers timbre better than rhythm (`3/10`). Training a lightweight `open-voice-bank` dual-stream LoRA over the living sister cloud captures intonation and rhythm. For extinct non-Indo-European isolates with zero living descendants (**Track 27 Etruscan**), genetic interpolation is explicitly forbidden; we instead run competing **articulatory-typological** anchor hypotheses (`is_is + fi_fi + hy_am` for Archaic voiceless aspirates + initial stress vs `el_gr + hu_hu + it_it` for Late spirantized areal contact) directly beside a Stock Italian TTS negative control.
4. **Gate sung historical ballads deterministically, audit modernity path-lock, and measure on lossless 48 kHz FLAC.** Pre-Alpha v0.1 (`46` gallery items across Old English, Vedic/Sangam, Gujarati, Bengali, Track 28 Waves 1 to 4, Livignasco, and Etruscan) showed deterministic Best-of-3 selection lifts scores `+11.28` to `+16.24` points over Pass@1 (while small-N SFT produced a `-1.615` null), but an acoustic postmortem ([prealpha-postmortem.json](docs/data/prealpha-postmortem.json)) proved that minor-key prompts, `[Verse]/[Chorus]` templates, and 1982 Krumhansl-Schmuckler minor scoring locked traditions into modern 12-TET minor ballads (`0.8915` pairwise chroma cosine). Alpha v0.2 (`3` extreme-contrast pilots + `27` paired archive songs) keeps all `46` Pre-Alpha v0.1 items intact for A/B listening, injects deterministic chord-free historical ABC scores across `27` modes and `10` meters under an anti-modernity gate, and verifies `4/4` hard gates on lossless 48 kHz FLAC while exposing the residual frozen `YuE2-Vae` spectral timbre ceiling (`0.9953`).
5. **Render long-form lip-synced historical cinema in two memory-isolated phases.** Keyframes are generated with period-grounded visual constraints and visually inspected on contact sheets. Ref2VA sampling runs in `--phase sample-only` (saving every shot latent to disk), then a fresh `--phase decode-only` process loads the Video VAE at `1.675 GB` flat RSS, assembles 1080p 24fps H.264 with 48 kHz mastered audio, and composites thumbnails with a `0.45..0.61` smoothstep seam so props never occlude faces.
6. **Verify continuous vowel trajectories (VISC / Diphthongs) & 5-parameter sign fiber bundles (`W10-12`, [w10_12_diphthong_visc_falsifier.json](docs/data/w10_12_diphthong_visc_falsifier.json), `certifies_zero_unknowns: false`).** Probing `600` symmetric-`F0` Klatt cascade glides (Leave-One-Speaker-Out 4-fold CV, `Toggle-OFF = 0.0`) confirms that continuous glides (`Nearey & Assmann 1986` VISC; `Gay 1968` slope invariance; `Strange 1989` Silent-Center) act as the **tangent-fiber mirror twin (`TM`: `DCT-1` slope $\oplus$ `DCT-2` curvature)** of static base anchors (`M`: `DCT-0`). Pure static `raw_logmel_80` (`Base M`) fails exact Parseval time-reversal `[a→i]` vs. `[i→a]` (`54.2%` chance) and Silent-Center (`36.5%`), whereas adding `TM` jumps time-reversal to **`100.0%`** and Silent-Center to **`77.1%`** (`+40.6 pp` over Static-Center-Only `36.5%`). Inside both `Atlas-Ears-45M` (`12L` RoPE Conformer, `0` LM) and `openai/whisper-small.en` (`12L`), erasing 100% of `W_DCT0` collapses static midpoint to chance (`26%–30%`) while **`DCT-1` glide velocity survives at `95.8%` (`Atlas-Ears L12`) and `97.9%` (`Whisper L12`)** (`max cos(0,1) = 0.160–0.327`, weakly coupled fiber bundle). `Atlas-Ears-45M` matches Strange (1989) human perception across all layers (`Silent-Center 65.6%–74.0%` beating `Static-Center-Only 20.8%–39.6%`), while `Whisper-small.en` peaks at `L02` (`Silent-Center 88.5%`) before flipping toward Static-Center reliance in deep layers `L06–L12` (`65.6%–90.6%` vs. `51.0%–68.8%`) while still retaining `99.3%` `DCT-1` and `83.3%–91.7%` Gay undershoot. The exact same multi-parameter fiber-bundle structure governs 5-parameter Auslan sign phonology (`Stokoe 1960` 3-param -> `Battison 1978` +Orientation -> `Liddell 1980` / `Brentari 1998` nested Path+Local movement / `Johnston & Schembri 2007` +obligatory lexical Non-Manual Facial Expression; clinical SLP review by **Oz, 2026**).

</details>

<details>
<summary><strong>Repository Layout & Tracked Artifacts</strong></summary>

- [ETHICS_AND_DATA_SOVEREIGNTY.md](ETHICS_AND_DATA_SOVEREIGNTY.md): Binding AIATSIS/ICIP, CARE/OCAP, Te Mana Raraunga governance, Track 23 withdrawal record, Track 24 license cleanup, and zero-friction revocation policy.
- [pyproject.toml](pyproject.toml) & [requirements.txt](requirements.txt): Python `>=3.10` packaging specification and pinned dependency bounds (`numpy>=1.24.0,<3.0.0`, optional `Pillow>=10.0.0,<13.0.0`).
- [src/platos_phonograph/spherical_manifold.py](src/platos_phonograph/spherical_manifold.py): Unit-sphere normalization, Riemannian Karcher barycenter, orthogonal Procrustes `O(d)`, Simultaneous-GPA, dual-weight SwiGLU pullback, and LOO sister calibration.
- [src/platos_phonograph/script_manifold.py](src/platos_phonograph/script_manifold.py): Blind opaque-ID syllabary grid recovery (Linear B, Cypriot, Linear A) and sublexical n-gram morphology / syncope / Tyrsenian affinity tests (Etruscan, Lemnian, Latin, Umbrian, Archaic Greek).
- [src/platos_phonograph/verified_ledger_music.py](src/platos_phonograph/verified_ledger_music.py): Pure-NumPy 24-key Krumhansl-Schmuckler chroma scorer, octave-invariant onset BPM estimator, ABC notation checker, and zero-clipping QA gate.
- [src/platos_phonograph/cinema_pipeline.py](src/platos_phonograph/cinema_pipeline.py): Frame-aligned shot scheduler and non-overlapping smoothstep thumbnail compositor.
- [scripts/build_lab_data.py](scripts/build_lab_data.py): Exports verified JSON datasets ([docs/data/platos-phonograph.json](docs/data/platos-phonograph.json), [docs/data/platos-flashlight.json](docs/data/platos-flashlight.json)) used by the interactive browser labs and agent consumers.
- [scripts/reproduce_script_probes.py](scripts/reproduce_script_probes.py) & [scripts/reproduce_music_gate.py](scripts/reproduce_music_gate.py): Standalone CPU CLI verifiers for blind script geometry and deterministic music scoring.
- [scripts/render_x_thread_gifs.py](scripts/render_x_thread_gifs.py): Renders the 8 animated walkthrough MP4/GIF clips from verified lab JSONs (requires optional Pillow + `ffmpeg`).
- [docs/data/gallery.json](docs/data/gallery.json): Manifest for the **92-item** filterable Songs & Cinema Gallery embedded in [docs/index.html](docs/index.html) (`schema_version: platos_phonograph_gallery_v1`: `46` `Pre-Alpha v0.1` + `46` `Alpha v0.2 (De-Modernized)`, `73` lossless 48 kHz `flac_url` links across `10` categories: `Cinema`, `Ancient Fable Album`, `Vedic & Indian`, `Dialects & Isolates`, `Ancient World Archive`, `Alpha v0.2 De-Modernized`, `Historical Soundscapes`, `Ancient War Chants`, `Modal-Physics Litmus`, and `Medieval Tavern & Work Songs`).
- [docs/data/prealpha-postmortem.json](docs/data/prealpha-postmortem.json): Pre-Alpha v0.1 Modernity Path-Lock postmortem (`schema_version: prealpha_v0p1_modernity_pathlock_postmortem_v1`, `n_songs_audited: 20`, `kv_or_seed_bleed_bug_found: false`).
- [docs/data/alpha-v0p2-delta.json](docs/data/alpha-v0p2-delta.json): Pre-registered lossless 48 kHz FLAC paired A/B delta (`schema_version: alpha_v0p2_vs_prealpha_v0p1_27song_lossless_delta_v2`, `n_paired_songs: 27`, `all_hard_gates_passed: true`, plus `54`-track FLAC vs 192k MP3 confound audit).
- [docs/index.html](docs/index.html) & [docs/flashlight/index.html](docs/flashlight/index.html): Zero-CDN interactive editorial lab pages with unified cross-site navigation, continuous auto-advancing playlist deck, session-only ephemeral queue (`#playlist=` hash sharing), release/category filters, and `MP3` / `FLAC 48k` toggle ([docs/tokens.css](docs/tokens.css), [docs/lab.css](docs/lab.css), light and dark themes).
- [SHA256SUMS.txt](SHA256SUMS.txt): Checksums for all `42` published files in this repository.

</details>

<details>
<summary><strong>Companion Repositories, License Boundaries & Opt-In Integration Hooks</strong></summary>

### Companion Repositories and License Boundaries

| Repository / Asset | License | Contents |
|---|---|---|
| **This repository (`Atlas3DSS/platos-phonograph`)** | **Apache-2.0** | Full narrative guide, interactive lab pages + 92-item gallery manifest + postmortem/delta JSONs, ethics/sovereignty policy, pure-NumPy spherical/script/music-gate/cinema operators, unit tests, zero model weights. |
| [Atlas3DSS/platos-key-swiglu-pullback](https://github.com/Atlas3DSS/platos-key-swiglu-pullback) | **Apache-2.0** | Plato's Flashlight speech prosody mosaic, 17/17 sparse SwiGLU switch pullbacks, 61.4 KB write heads, LPC whisper collar, global text falsifications. |
| [Atlas3DSS/open-voice-bank](https://github.com/Atlas3DSS/open-voice-bank) | **Apache-2.0** | Free, local voice preservation and dual-stream LoRA prosody/pronunciation tool on `Qwen3-TTS` (AS-IS non-medical utility). |
| [Atlas3DSS/ancient-script-and-voice-manifold-open-log](https://atlas3dss.github.io/ancient-script-and-voice-manifold-open-log/) | **Apache-2.0** (code/data) | Spoken reconstructions across historical and dialect tracks, Track 03 Linear A/B blind probe, Track 26 Livignasco, Track 27 Etruscan, verbatim JSONs and SHA-256 sums (zero `CC BY-NC 4.0` audio; Track 23 Maori audio voluntarily withdrawn pending community governance). |
| [Atlas3DSS/platos-flashlight-audio-manifold-demos](https://atlas3dss.github.io/platos-flashlight-audio-manifold-demos/) | **Apache-2.0** (code) / **CC BY 4.0** (FLEURS clips) | 102-language FLEURS spherical atlas (`world_102_atlas_summary.json`), Scottish/Irish LoRAs, and paralinguistic glide grids. |
| [Atlas3DSS/ancient-fable-songs-and-yue2-ledger-rft](https://atlas3dss.github.io/ancient-fable-songs-and-yue2-ledger-rft/) & [Hugging Face Dataset](https://huggingface.co/datasets/Atlas3D/ancient-fable-songs-and-yue2-ledger-rft) | **CC BY-NC 4.0** (strictly isolated) | All `44` Pre-Alpha v0.1 songs + `46` Alpha v0.2 & Modal-Physics tracks (`3` pilots, `27`-culture archive with `.abc` scores, `2` Bethlehem 1st-c. Soundscapes, `3` Ancient War Chants, `7` Medieval Tavern & Work Songs, and `4` Modal-Physics Litmus 48 kHz 24-bit FLAC demos), *Beowulf* 4:05, *The Kali Yuga* 3:55 & *Gujarati Pushtimarg Haveli Bhajan* 3:59 1080p H3 cinema, and `YuE2-3B` Verified-Ledger A/B pilot attributing `m-a-p/YuE2-3B` and `m-a-p/YuE2-Vae`. |

### Opt-In Integration Hooks

All code and data files in this repository are standard Apache-2.0 Python/NumPy modules, static HTML/CSS/JSON, and SHA-256 text with zero vendor lock-in:

- **Standalone local verification:** Run `sha256sum -c SHA256SUMS.txt` (`42` tracked files), `unittest`, or the two CLI repro scripts with zero external services.
- **Optional local inference (`atlas-ingine`):** Users running local speech or multimodal serving workflows can pair these Apache-2.0 operators with [`Atlas3DSS/atlas-ingine`](https://github.com/Atlas3DSS/atlas-ingine) (Apache-2.0 native C++/CUDA server with `Plato's Key` adapters and `Verified Ledger` collars); optional and not required here.
- **Optional omni-modal decision and verification tools (`omni`):** Users building local multimodal audit or custody pipelines can inspect [`Atlas3DSS/atlas-decision-966`](https://github.com/Atlas3DSS/atlas-decision-966) (omni-modal local decision cartridge and audio/text verifiers) and [`Atlas3DSS/atlas-omni-wallet`](https://github.com/Atlas3DSS/atlas-omni-wallet) (stateful hash-based authorization verification suite); standalone and opt-in with zero forced workflow.

Zero `CC BY-NC 4.0` model weights or `YuE2-3B` audio files are stored inside this Apache-2.0 repository. See [NOTICE.md](NOTICE.md), [ETHICS_AND_DATA_SOVEREIGNTY.md](ETHICS_AND_DATA_SOVEREIGNTY.md), and [LICENSE](LICENSE) for complete citations, governance boundaries, and upstream attributions.

</details>
