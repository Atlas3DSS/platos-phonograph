# Plato's Phonograph

**Reproducible spherical acoustic manifolds, blind ancient-script geometry, deterministic music verification, and decoupled cinema pipelines.**

*Companion to [Plato's Flashlight (`Atlas3DSS/platos-key-swiglu-pullback`)](https://github.com/Atlas3DSS/platos-key-swiglu-pullback), extending rigid speech-model geometry into 102 living languages, 27 historical and dialect reconstructions, blind epigraphic script probes, Verified-Ledger song selection, and 1080p lip-synced historical cinema.*

> **Scientific Honesty Notice:** Every historical voice reconstruction, living-dialect hypothesis, and sung ancient ballad linked from this repository is strictly labeled **SYNTHETIC AND PLAUSIBLE ONLY (NOT A HISTORICAL RECORDING)**. Zero ancient musical notation survives for Old English, Etruscan, or Bronze Age Aegean languages. Living speakers of living dialects and classical oral traditions are always the sole ground truth.

> **Interactive Lab Pages (Zero External CDN):**
> - **Plato's Phonograph Interactive Lab:** [atlas3dss.github.io/platos-phonograph/](https://atlas3dss.github.io/platos-phonograph/)
> - **Plato's Flashlight Interactive Lab:** [atlas3dss.github.io/platos-phonograph/flashlight/](https://atlas3dss.github.io/platos-phonograph/flashlight/)

---

## Visual Walkthrough (8 Animated Beats, 1440x1080 MP4 + GIF)

Click any animated preview to open the full 1440x1080 H.264 MP4. Every frame plots verified metrics directly from `docs/data/platos-phonograph.json` and `docs/data/platos-flashlight.json`.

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

---

## Overview: What the Songs Are and How We Got There

Audio reels alone do not explain where a reconstructed medieval Dutch reading, a zero-audio Alpine Livignasco folk song, a blind Etruscan/Lemnian script test, or a 4-minute Old English *Beowulf* film comes from. This repository documents the full chain from frozen speech-model geometry to finished audio and video, ships the runnable verification code under **Apache-2.0**, and reports every failed hypothesis alongside every passing gate.

### Summary of Measured Results and Exact Failure Boundaries

| Stage | Target / System | Measured Outcome | Exact Failure Boundary or Null |
|---|---|---|---|
| **1. Speech Prosody Geometry** (*Plato's Flashlight*) | `Whisper-small.en` (L8), `WavLM-base-plus-sv`, `Qwen3-TTS-Tok-12Hz` (L8) | Rigid `O(d)` alignment on nonsense `eenah`/`zohzoh` (`0.00e+00` text-LLM variance): `+0.3312` unseen carrier (`p=0.0042`), `+0.8431` unseen seed (`p=0.0030`), `Simultaneous-GPA +0.6423/+0.7248`, `100%` contour LOO, max orth err `5.52e-14`. | Breaks cleanly at voiceless `F0 = 0` (`shfsh`, `+0.2105`, `p=0.1722`). 1-hop `Text -> TTS` fails (`+0.1225/+0.1407, BOTH_NULL`). Global text manifolds `M1/M4/M5/M6` fail across `26,796` languages. |
| **2. Sparse Switches & Write Heads** | `0.6B -> 1.7B` frozen `Qwen3-TTS` (`0 B` donor kept) | Read side: `8,200 B/neuron` SwiGLU pullback unlocks `17/17` sparse switches (`+0.9159` median; `Whispering L26#1854 +0.9200` vs linear `+0.0843`). Write side: `61,448 B` Arm C heads cut naive `3,453,632 B` blowup (`+7.80s -> +0.20s`, overall WER `3.79x` from `0.0345 -> 0.0091`, max-family Edit400 WER `12.0x` from `0.1360 -> 0.0113`). | Uncollared `Whispering` write still fails (`87.5%` voiced). A 1980s order-28 LPC collar passed through `Qwen3-TTS-Tokenizer-12Hz` holds `0.0%` voicing and `0.0` WER, isolating the failure to the talker LM voiced prior. |
| **3. 102-Language Spherical Atlas & Dual-Stream LoRAs** | Google FLEURS (`102` languages) + `open-voice-bank` (`Apache-2.0`) | Spherical barycenter LOO calibration beats out-of-family controls (e.g. Romance `8/8`, `+4.949 deg`). Dual-stream LoRAs restore regional cadence across 27 tracks, including zero-audio Alpine Livignasco and non-IE Etruscan (explicitly typological, not genetic). | Bare barycenter blending alone scored **3/10** from a native Dutch/Flemish listener on Middle Dutch *Van den vos Reynaerde* (clipped German prosody instead of singing Dutch cadence). Dual-stream LoRA fixed cadence without altering frozen anchors. |
| **4. Blind Sublexical Script Manifolds** | Linear B (`141` words), Cypriot (`63`), Linear A (`106`), Etruscan + Lemnian vs IE controls | Blind Linear B recovers Kober same-consonant triplets (`71.43%`, `p=0.001`) and Ventris rows/columns (`p=0.001/0.004`). Linear A shows real stem alternation (`5` stems, `p=0.004`). Etruscan recovers blind morphology (`Z=9.902, p=0.001`), 5th-c. BCE syncope (`-10.2%` vowel ratio, `p=0.001`), and links the Lemnos Stele to Archaic Etruscan (`+0.0832, p=0.001`). | Linear A remains strictly `NOT_KNOWABLE_FROM_DISTRIBUTIONAL_MANIFOLD_ALONE`. Lemnian pure final-suffix profile is confounded by Greek omicron `o` orthography (`p=0.554`) while internal 2..3-grams cut through to Etruscan. Indus script logged `FETCH_UNAVAILABLE_NOT_FABRICATED`. |
| **5. Verified-Ledger Music Gate & Decoupled Cinema** | `YuE2-3B` (`CC BY-NC 4.0`, externally hosted) + `MiniMax-H3-Ref2VA` | Deterministic Best-of-3 music gating (24-key Krumhansl chroma, BPM, ABC validity, vocal ratio, `0` clips) lifted 12 ancient ballads from **`58.90` to `70.18`** (`+11.28 pts`; `75.14`, `+16.24 pts` on 9 gated winners). Decoupled `--phase sample-only` / `--phase decode-only` cinema cuts Phase 3 decode RAM to `1.675 GB` flat (4:05 *Beowulf* 1080p live). | Small-N (`n=9`) SFT-only AR LoRA (`5.32 MB`, NAR frozen) was a **single-shot mean null** (`63.842 -> 62.227`, `-1.615`, `5W/0T/3L`; damped `0.35` scale `60.619`, `-3.224`). Single-process Ref2VA + VAE decode OOMed at 7 GB cgroup limit before two-phase decoupling. |

---

## How the 5-Stage Pipeline Works

1. **Measure what is actually shared inside frozen speech models.** Using constant-carrier nonsense syllables (`eenah`, `zohzoh`), text-LLM semantic variance drops to exact `0.00e+00`. Fitting a rigid orthogonal matrix `Q` (`max |Q^T Q - I| = 5.52e-14`) aligns `Whisper`, `WavLM`, and `Qwen3-TTS` across unseen carriers (`p=0.0042`). Where voicing drops to zero (`shfsh`), alignment collapses (`p=0.1722`).
2. **Project 102 living languages onto a unit hypersphere.** Speaker-normalized embeddings from Google FLEURS (`CC BY 4.0`) map 102 spoken languages into one shared spherical coordinate system (`world_102_atlas_summary.json`). Before generating any dead or low-resource language, Leave-One-Out calibration checks whether the Riemannian Karcher mean (spherical barycenter) of living sisters sits closer to each held-out sister than to out-of-family controls.
3. **Add prosodic cadence via Apache-2.0 dual-stream LoRA (and separate genetic vs typological cases).** A native Dutch/Flemish audit proved that static anchor blending transfers timbre better than rhythm (`3/10`). Training a lightweight `open-voice-bank` dual-stream LoRA over the living sister cloud captures intonation and rhythm. For extinct non-Indo-European isolates with zero living descendants (**Track 27 Etruscan**), genetic interpolation is explicitly forbidden; we instead run competing **articulatory-typological** anchor hypotheses (`is_is + fi_fi + hy_am` for Archaic voiceless aspirates + initial stress vs `el_gr + hu_hu + it_it` for Late spirantized areal contact) directly beside a Stock Italian TTS negative control.
4. **Gate sung historical ballads deterministically instead of trusting raw samples or small-N SFT.** Ancient texts (Old English *Beowulf*, Tang/Liang poetry, Rigveda/Vishnu Purana Sanskrit, Gujarati/Kutchi *haveli* bhajans, Alpine Livignasco folk proverbs, Etruscan *Liber Linteus* formulas) are generated with `YuE2-3B` across multiple seeds and scored by `verified_ledger_music.py` (24-key chroma, BPM, ABC syntax, vocal ratio, zero clipping). Deterministic selection produces immediate `+11.28` to `+16.24` point lifts, whereas small-N SFT without negative-contrast DPO/GRPO produces a single-shot mean null (`-1.615`).
5. **Render long-form lip-synced historical cinema in two memory-isolated phases.** Keyframes are generated with period-grounded visual constraints and visually inspected on contact sheets. Ref2VA sampling runs in `--phase sample-only` (saving every shot latent to disk), then a fresh `--phase decode-only` process loads the Video VAE at `1.675 GB` flat RSS, assembles 1080p 24fps H.264 with 48 kHz mastered audio, and composites thumbnails with a `0.45..0.61` smoothstep seam so props never occlude faces.

---

## Quickstart: Reproduce the CPU Proofs in 3 Seconds

```bash
git clone https://github.com/Atlas3DSS/platos-phonograph.git
cd platos-phonograph
python3 -B -W error -m unittest discover -s tests -v
python3 -B scripts/reproduce_script_probes.py
python3 -B scripts/reproduce_music_gate.py
```

### Repository Layout

- `src/platos_phonograph/spherical_manifold.py`: Unit-sphere normalization, Riemannian Karcher barycenter, orthogonal Procrustes `O(d)`, Simultaneous-GPA, dual-weight SwiGLU pullback, and LOO sister calibration.
- `src/platos_phonograph/script_manifold.py`: Blind opaque-ID syllabary grid recovery (Linear B, Cypriot, Linear A) and sublexical n-gram morphology / syncope / Tyrsenian affinity tests (Etruscan, Lemnian, Latin, Umbrian, Archaic Greek).
- `src/platos_phonograph/verified_ledger_music.py`: Pure-NumPy 24-key Krumhansl-Schmuckler chroma scorer, octave-invariant onset BPM estimator, ABC notation checker, and zero-clipping QA gate.
- `src/platos_phonograph/cinema_pipeline.py`: Frame-aligned shot scheduler and non-overlapping smoothstep thumbnail compositor.
- `scripts/build_lab_data.py`: Exports verified JSON datasets (`docs/data/platos-phonograph.json`, `docs/data/platos-flashlight.json`) used by the interactive browser labs and agent consumers.
- `docs/index.html` & `docs/flashlight/index.html`: Zero-CDN interactive editorial lab pages built on the Atlas / Monkey Alignment design token system (`tokens.css`, light and dark themes).

---

## Companion Repositories and License Boundaries

| Repository / Asset | License | Contents |
|---|---|---|
| **This repository (`Atlas3DSS/platos-phonograph`)** | **Apache-2.0** | Full narrative guide, interactive lab pages, pure-NumPy spherical/script/music-gate/cinema operators, unit tests, zero model weights. |
| [Atlas3DSS/platos-key-swiglu-pullback](https://github.com/Atlas3DSS/platos-key-swiglu-pullback) | **Apache-2.0** | Plato's Flashlight speech prosody mosaic, 17/17 sparse SwiGLU switch pullbacks, 61.4 KB write heads, LPC whisper collar, global text falsifications. |
| [Atlas3DSS/open-voice-bank](https://github.com/Atlas3DSS/open-voice-bank) | **Apache-2.0** | Free, local voice preservation and dual-stream LoRA prosody/pronunciation tool on `Qwen3-TTS` (AS-IS non-medical utility). |
| [Atlas3DSS/ancient-script-and-voice-manifold-open-log](https://atlas3dss.github.io/ancient-script-and-voice-manifold-open-log/) | **Apache-2.0** (code/data) | Spoken reconstructions across 27 tracks, Track 03 Linear A/B blind probe, Track 26 Livignasco, Track 27 Etruscan, verbatim JSONs and SHA-256 sums. |
| [Atlas3DSS/platos-flashlight-audio-manifold-demos](https://atlas3dss.github.io/platos-flashlight-audio-manifold-demos/) | **Apache-2.0** (code) / **CC BY 4.0** (FLEURS clips) | 102-language FLEURS spherical atlas (`world_102_atlas_summary.json`), Scottish/Irish LoRAs, and paralinguistic glide grids. |
| [Atlas3DSS/ancient-fable-songs-and-yue2-ledger-rft](https://atlas3dss.github.io/ancient-fable-songs-and-yue2-ledger-rft/) & [Hugging Face Dataset](https://huggingface.co/datasets/Atlas3D/ancient-fable-songs-and-yue2-ledger-rft) | **CC BY-NC 4.0** (strictly isolated) | All sung ancient fable albums, Vedic hymns, Livignasco folk song, Etruscan ritual chant, *Beowulf* 1080p H3 cinema, and `YuE2-3B` Verified-Ledger A/B pilot attributing `m-a-p/YuE2-3B` and `m-a-p/YuE2-Vae`. |

Zero `CC BY-NC 4.0` model weights or `YuE2-3B` audio files are stored inside this Apache-2.0 repository. See [NOTICE.md](NOTICE.md) for complete citations and upstream attributions.
