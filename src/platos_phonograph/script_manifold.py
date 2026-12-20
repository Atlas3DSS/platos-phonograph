"""Blind distributional script and sublexical text manifold probes.

Implements both verified CPU script experiments from the Plato's Phonograph
open falsification log under Apache-2.0:
  1. Track 03: Blind opaque-ID syllabary grid recovery on Mycenaean Linear B
     (Ventris & Chadwick 1956), Cypriot Syllabary (Masson ICS), and
     undeciphered Linear A (GORILA/Younger HT + Libation Formula). All
     phonetic values are stripped to opaque IDs before manifold construction
     and only used post-hoc on positive controls. Linear A stays bounded as
     ``NOT_KNOWABLE_FROM_DISTRIBUTIONAL_MANIFOLD_ALONE``.
  2. Track 27 Part 1: Blind sublexical morphology, 5th-c. BCE vowel syncope
     quantification, and cross-corpus Tyrsenian affinity (Etruscan vs Lemnos
     Stele vs Latin/Umbrian/Greek controls).
"""
from __future__ import annotations

import collections
import math
import re
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

VOWELS = set("aeiou")

# Public-domain epigraphic corpora
# (Ventris & Chadwick 1956; Masson ICS; GORILA/Younger; Rix ET)
LINEAR_B_CORPUS: List[List[str]] = [
    ["ti", "ri", "po", "de"], ["ti", "ri", "po"], ["a", "i", "ke", "u"],
    ["ke", "re", "si", "jo"], ["we", "ke"], ["di", "pa"], ["me", "zo", "e"],
    ["me", "wi", "jo"], ["qe", "to", "ro", "we"], ["ti", "ri", "o", "we", "e"],
    ["a", "no", "we"], ["pe", "di", "ra"], ["ta", "ra", "nu"],
    ["ta", "ra", "nu", "we"], ["to", "pe", "za"], ["to", "no"],
    ["a", "ja", "me", "no"], ["a", "ja", "me", "na"], ["ku", "wa", "no"],
    ["ku", "ru", "so"], ["ku", "ru", "so", "jo"], ["a", "ku", "ro"],
    ["ka", "ko"], ["ka", "ke", "u"], ["ka", "ke", "we"], ["ka", "ke", "wi"],
    ["ko", "no", "so"], ["ko", "no", "si", "jo"], ["ko", "no", "si", "ja"],
    ["a", "mi", "ni", "so"], ["a", "mi", "ni", "si", "jo"],
    ["a", "mi", "ni", "si", "ja"], ["pa", "i", "to"], ["pa", "i", "ti", "jo"],
    ["pa", "i", "ti", "ja"], ["tu", "ri", "so"], ["tu", "ri", "si", "jo"],
    ["tu", "ri", "si", "ja"], ["ku", "do", "ni", "ja"],
    ["ku", "do", "ni", "jo"], ["ru", "ki", "to"], ["ru", "ki", "ti", "jo"],
    ["ru", "ki", "ti", "ja"], ["pu", "ro"], ["pu", "ri", "jo"],
    ["pu", "ri", "ja"], ["do", "e", "ro"], ["do", "e", "ra"],
    ["do", "e", "ro", "jo"], ["do", "e", "ra", "o"], ["ko", "wo"],
    ["ko", "wa"], ["ko", "wo", "i"], ["ko", "wa", "i"], ["te", "o"],
    ["te", "o", "jo"], ["te", "o", "i"], ["te", "a"], ["wa", "na", "ka"],
    ["wa", "na", "ka", "te"], ["wa", "na", "ka", "to"],
    ["wa", "na", "ka", "te", "ro"], ["ra", "wa", "ke", "ta"],
    ["ra", "wa", "ke", "si", "jo"], ["da", "mo"], ["da", "mo", "jo"],
    ["i", "je", "re", "u"], ["i", "je", "re", "ja"], ["i", "je", "re", "wo"],
    ["i", "je", "ro"], ["po", "ti", "ni", "ja"],
    ["po", "ti", "ni", "ja", "we", "jo"], ["po", "se", "da", "o", "ne"],
    ["po", "se", "da", "o", "no"], ["di", "we"], ["di", "wo"], ["e", "ra"],
    ["a", "ta", "na"], ["pa", "si", "te", "o", "i"], ["qe", "ro"],
    ["qe", "ra", "na"], ["pa", "ka", "na"], ["i", "qi", "ja"], ["i", "qo"],
    ["i", "qo", "jo"], ["a", "ni", "ja"], ["a", "ni", "ja", "pi"],
    ["a", "mo"], ["a", "mo", "ta"], ["a", "mo", "te"],
    ["a", "ra", "ro", "mo", "te", "me", "na"],
    ["a", "ra", "ro", "mo", "te", "me", "no"], ["ke", "ke", "me", "na"],
    ["ke", "ke", "me", "no"], ["ki", "ti", "me", "na"],
    ["ki", "ti", "me", "no"], ["ko", "to", "na"], ["ko", "to", "no"],
    ["o", "na", "to"], ["o", "na", "te", "re"], ["o", "na", "ta"],
    ["e", "ke"], ["e", "ko", "si"], ["di", "do", "si"], ["di", "do", "to"],
    ["a", "pu", "do", "si"], ["a", "pu", "do", "ke"], ["to", "so"],
    ["to", "sa"], ["to", "so", "de"], ["to", "sa", "de"], ["ku", "ro"],
    ["po", "ro"], ["me", "ri"], ["me", "ri", "to"], ["e", "ra", "wo"],
    ["si", "to"], ["si", "to", "po", "qo"], ["a", "to", "po", "qo"],
    ["re", "wo", "to", "ro", "ko", "wo"], ["pi", "ri", "je", "te"],
    ["pi", "ri", "je", "te", "re"], ["te", "ko", "to", "ne"],
    ["te", "ko", "to"], ["pa", "te"], ["ma", "te"], ["pa", "te", "re"],
    ["ma", "te", "re"], ["pe", "ma"], ["pe", "mo"], ["ka", "po"],
    ["wi", "ri", "no"], ["wi", "ri", "ni", "jo"], ["we", "to"],
    ["we", "te", "i"], ["me", "no"], ["me", "no", "jo"],
    ["sa", "ra", "pe", "da"], ["sa", "ra", "pe", "do"], ["a", "ke", "re"],
    ["a", "ke", "ro"],
]

CYPRIOT_CORPUS: List[List[str]] = [
    ["pa", "si", "le", "u", "se"], ["pa", "si", "le", "wo", "se"],
    ["pa", "si", "le", "wi"], ["po", "to", "li", "se"],
    ["po", "to", "li", "ne"], ["po", "to", "li", "wi"],
    ["e", "ta", "li", "e", "we", "se"], ["e", "ta", "li", "o", "ne"],
    ["e", "ta", "li", "wi"], ["o", "na", "si", "lo", "ne"],
    ["o", "na", "si", "lo", "se"], ["o", "na", "si", "lo", "i"],
    ["o", "na", "si", "ku", "po", "ro", "ne"],
    ["o", "na", "si", "ku", "po", "ro", "se"],
    ["ka", "si", "ke", "ne", "to", "se"],
    ["ka", "si", "ke", "ne", "to", "i", "se"],
    ["a", "ra", "ku", "ro", "ne"], ["a", "ra", "ku", "ro", "se"],
    ["a", "ra", "ku", "ro", "i"], ["ta", "la", "to", "ne"],
    ["ta", "la", "to", "se"], ["pa", "i", "to", "ne"],
    ["pa", "i", "to", "se"], ["te", "o", "i"], ["te", "o", "se"],
    ["te", "o", "ne"], ["a", "ta", "na", "i"], ["a", "ta", "na", "se"],
    ["a", "po", "lo", "ni"], ["a", "po", "lo", "no", "se"],
    ["pa", "pi", "a", "se"], ["pa", "pi", "a", "i"], ["ka", "po", "ne"],
    ["ka", "po", "se"], ["ka", "po", "i"], ["ke", "ne", "se"],
    ["ke", "ne", "i"], ["to", "ko", "ro", "ne"], ["to", "ko", "ro", "se"],
    ["to", "ko", "ro", "i"], ["ma", "to", "i"], ["ma", "to", "se"],
    ["ti", "mo", "ku", "po", "ro", "se"],
    ["ti", "mo", "ku", "po", "ro", "ne"],
    ["sa", "ta", "si", "ku", "po", "ro", "se"],
    ["sa", "ta", "si", "ku", "po", "ro", "ne"],
    ["pi", "lo", "ku", "po", "ro", "se"],
    ["pi", "lo", "ku", "po", "ro", "ne"],
    ["e", "u", "wa", "ko", "ro", "se"], ["e", "u", "wa", "ko", "ro", "ne"],
    ["a", "ri", "si", "to", "ku", "po", "ro", "se"],
    ["a", "ri", "si", "to", "ku", "po", "ro", "ne"],
    ["ko", "ro", "ne"], ["ko", "ro", "se"], ["mi", "si", "to", "ne"],
    ["mi", "si", "to", "se"], ["a", "to", "ro", "po", "se"],
    ["a", "to", "ro", "po", "ne"], ["a", "to", "ro", "po", "i"],
    ["we", "te", "i"], ["we", "to", "se"], ["me", "no", "se"], ["me", "ni"],
]

LINEAR_A_CORPUS: List[List[str]] = [
    ["a", "ta", "i", "301", "wa", "ja"], ["a", "ta", "i", "301", "wa", "e"],
    ["a", "ta", "i", "301", "de", "ka"], ["ja", "sa", "sa", "ra", "me"],
    ["a", "sa", "sa", "ra", "me"], ["ja", "sa", "sa", "ra", "ma", "na"],
    ["u", "na", "ka", "na", "si"], ["u", "na", "ru", "ka", "na", "ti"],
    ["i", "pi", "na", "ma"], ["si", "ru", "te"],
    ["ta", "na", "i", "301", "u", "ti", "nu"],
    ["ja", "di", "ki", "te", "te", "du", "pu2", "re"],
    ["i", "da", "ma", "te"], ["di", "ki", "te"], ["tu", "ru", "sa"],
    ["du", "pu2", "re"], ["ta", "nu", "a", "ti"], ["ku", "ro"],
    ["po", "to", "ku", "ro"], ["ki", "ro"], ["da", "ku", "se", "ne"],
    ["da", "ku", "se", "ne", "ti"], ["ka", "pa"], ["ka", "pa", "qe"],
    ["te", "tu"], ["sa", "ra2"], ["sa", "ra", "di"], ["a", "du"],
    ["a", "du", "ru"], ["a", "ka", "ru"], ["da", "ma", "te"],
    ["da", "mi", "nu"], ["da", "we", "da"], ["da", "re"], ["di", "de", "ru"],
    ["di", "na", "u"], ["du", "ru", "wi"], ["i", "ku", "pa3"],
    ["i", "ku", "ta"], ["ja", "mi", "da", "re"], ["ja", "ta", "no"],
    ["ka", "di"], ["ka", "du", "ma", "ne"], ["ka", "ni", "ja", "mi"],
    ["ka", "nu", "ti"], ["ka", "ru"], ["ka", "sa", "ru"], ["ka", "ti"],
    ["ka", "u", "de", "ta"], ["ki", "da", "ro"], ["ki", "re", "ta", "na"],
    ["ki", "ri", "ta2"], ["ku", "ni", "su"], ["ku", "pa", "nu"],
    ["ku", "pa3", "na", "tu"], ["ku", "pa3", "nu"], ["ku", "ra"],
    ["ma", "di"], ["ma", "ka", "ri", "te"], ["ma", "ri"], ["ma", "ru"],
    ["mi", "nu", "te"], ["mi", "ru", "ta", "ra", "re"], ["na", "da", "re"],
    ["pa", "de"], ["pa", "i", "to"], ["pa", "ja", "re"], ["pa", "se"],
    ["pa", "ta", "da"], ["pa", "ta", "ne"], ["pa", "ta", "qe"],
    ["pi", "ta", "ka", "se"], ["pi", "ta", "ke", "si"], ["qa", "qa", "da"],
    ["qa", "qa", "ru"], ["qa", "ra2", "wa"], ["qa", "ti", "ju"],
    ["qe", "ra2", "u"], ["qe", "ti"], ["ra", "ti", "se"], ["re", "za"],
    ["ri", "qe", "ti"], ["ru", "ma", "ta"], ["ru", "zu", "na"],
    ["sa", "ma"], ["sa", "ma", "ro"], ["sa", "ra", "ra"],
    ["se", "to", "i", "ja"], ["si", "da", "re"], ["si", "ki", "ra"],
    ["su", "ki", "ri", "ta"], ["su", "ki", "ri", "te", "i", "ja"],
    ["ta", "i", "na"], ["ta", "na", "ra", "te", "u", "ti", "nu"],
    ["ta", "ra", "nu"], ["te", "ki"], ["te", "re", "za"], ["ti", "ni", "ta"],
    ["tu", "ma", "i", "ta"], ["u", "mi", "na", "si"], ["u", "su"],
    ["wa", "du", "ni", "mi"], ["wi", "di", "na"], ["wi", "na", "du"],
    ["za", "mi", "so"], ["zu", "sa", "to"],
]

ETRUSCAN_ARCHAIC_TEXT = """
ita tmia ikak heramasva vatiekhe unial astres themiasa mekh thuta
thefariei velianas sal kluvenias turuke
munistas thuvas tamereska ilakve tulerase
nak ki avil khurvar tesiameitale ilakve alsase
nak atranes zilakal seleitala aknasvers
itanim heramve avil eniaka pulumkhva
nak thefarie veliiunas thamuke klelva etanal masan tiur unias shelake
vakhal tmial avilkhval amuke pulumkhva snuiafh
mi muluvannike mamarce velkhanas
mi venelusi aksis muluvanike
mi aviles apianas turuke
mi arathia velavesnas zamathi manurke mulvenike tursikina
mini muluvanike avile vipiiennas
mi larthia sethres suthina
mi tites latines muluvanike
mini spuriaza thuplthas alpan turke
mi arantha ramuthas vestirikinala muluvanike
mi velelias hirminaia turuke
ita eska thunias unial turuke
mi kalairu fuius
mini thania velaiena muluvanike
"""

ETRUSCAN_LATE_TEXT = """
etnam ikh matam kntiknth keia hia
etnam kiz vakl trin velethre kana klevsinsl thukte
kis saris esvita vakl tnam in krapsti
eiser sik seuk unum mlakh nunthen theta vinum trau prukuna
kisum pute tul thansur hathrthi repinthik
saknikleri kilthl spureri methlumerik enas
eiseras shuesh anshukh kletram shrenkhve
trin flere nethunsl une mlakh pute tul thansur
faniusei nunthen flere in krapsti
thunem kiz vakl ara nunthenene
farthan fleres nethunsl raikhva
vinum husina estak velkla
saknikstresh kilthsh spureshtresh enash
eulat tanna larezul amevakhr lautn velthinash
estla afunas sleleth karu tezan fushleri tesnsh teish rashnesh ipa ama hen
naper xii
velthinathuras arash perash kemulm leskul zukhi eneski
epltularu auleshi velthinash arznal klenshi
thii thil skuna kenuf eplk felik larthalsh afunesh
klenths khelsh tesne rashne kei tesnsh teish rashnesh
khimth spethlthuta shuthik veltur larisals
velthur partunus larisalisa klan ramthas kuclnial zilkh kekhaneri tenthas
avil svalthas lxxxii
laris pulenas larisal klan larthal papakhs velthurus nefts prumts pules
larisal kreikhes
ankan zikh nethshrak akasuke tamera zelarvenas luri mikh
spural marvas kalaturus phleres zikhukhe
tins thuftha selvares menrva turan nethuns marihs fufluns kath usil tivr
laran
"""

LEMNIAN_TEXT = """
holaies naphoth ziazi
maraz mav sialkhveis aviz evistho zeronaiith zivai
aker tavarzio vanalasial zeronai morinail
aker tavarzio holaiesi phokiasiale zeronaiith evistho toverona
rom haralio zivai eptezio arai tiz phoke
zivai aviz sialkhviz marazm aviz aomai
holaiezi phokiasiale zeronaiith evistho toveronai
sialkhviz aviz zivai morinail vanalasial
"""

LATIN_ARCHAIC_TEXT = """
iouesat deiuos qoi med mitat nei ted endo cosmis uirco sied
asted noisi ope toitesiai pakari uois
duenos med feked en manom einom duenoi ne med malostatod
sakros esed sorm recei loquod kalatorem hapad iouxmenta kapia dotau
honc oino ploirume cosentiont romai duonoro optumo fuise uiro
lucium scipione filios barbati consol censor aidilis hic fuet apud uos
hec cepit corsica aleriaque urbe dedet tempestatebus aide meretod
cornelius lucius scipio barbatus gnaiuod patre prognatus fortis uir
sapiensque
quoius forma uirtutei parisuma fuit consol censor aidilis quei fuit apud uos
taurasia cisauna samnio cepit subigit omne loucanam opsidesque abdoucit
neiquis eorum bacanal habuise uelet sei ques esent quei sibei deicerent
necusus ese bacanal habere eeis utei ad pr urbanum romam uenirent
deque eeis rebus ubei eorum uerba audita esent utei senatus noster
decerneret
"""

UMBRIAN_TEXT = """
este persklum aves anzeriates enetu pernaies pusnaes
preveres treplanes iuve krapuvi tre buf fetu arvia ustentu
vatuva ferine feitu heris vinu heri puni ukriper fisiu tutaper ikuvina
feitu
sevum kutef pesnimu arepes arves
pusveres treplanes tref sif kumiaf feitu trebe iuvie ukriper fisiu tutaper
ikuvina
supa sumtu arvia ustentu puni fetu kutef pesnimu arepes arves
preveres tesenakes tre buf fetu marte krapuvi fetu ukriper fisiu tutaper
ikuvina
arvia ustentu vatuva ferine fetu puni fetu kutef pesnimu arepes arves
pusveres tesenakes tref sif feliuf fetu fise sasi ukriper fisiu tutaper
ikuvina
preveres vehiies tref buf kale ruf fetu vufiune krapuvi ukriper fisiu
tutaper ikuvina
esunu fuia herter sume ustite sestentasiaru urnasiaru
huntak vuke prumu pehatu inuk uhturu urtes puntis frater ustentuta
"""

GREEK_ARCHAIC_TEXT = """
nestoros emi eupoton poterion hos d an tode piesi poterio autika kenon
himeros hairesei kallistephanou aphrodites
mantiklos m anetheke hekaboloi argurotoxoi tas dekatas tu de phoibe didoi
khariwettan amoiban
theoi hos k eleutheron e dolon mellei amphimolen pro dikas me agen
ai de k agei katadikaksato to eleuthero deka staterans to dolo pente hoti
agei
kai dikaksato lapasai en tais trisi amerais ai de me lapasei katadikaksato
to men eleuthero statera
to de dolo drakman tas ameras wekastas prin ka lapasei
to de khrono ton dikastan omnunta krinen
ai de k anienai me agen ton dikastan omnunta krinen ai me apophonioni
maitures
to men katakemenon me poilen mede katatithemen ai me ho passtas keletai
"""


def tokenize_ascii(text: str) -> List[str]:
    """Extract lowercase ASCII word tokens while excluding Roman numerals.

    Args:
        text: Raw transliterated epigraphic text string.

    Returns:
        List of alphabetic tokens of length at least 2 that are not pure
        Roman numerals.
    """
    toks = re.findall(r"[a-z]+", text.lower())
    return [
        t for t in toks if len(t) >= 2 and not re.fullmatch(r"[ivxlc]+", t)
    ]


def _split_cv(label: str) -> Tuple[str, str]:
    """Split a syllabogram transliteration into consonant onset and vowel.

    Args:
        label: Transliterated syllabary sign label (for example ``"ti"`` or
            ``"pu2"``).

    Returns:
        Tuple ``(consonant, vowel)`` where ``consonant`` is ``""`` for pure
        vowel signs and ``"?"`` marks unparsable segments.
    """
    s = "".join(ch for ch in label.lower() if ch.isalpha())
    if not s:
        return ("?", "?")
    if s[0] in VOWELS:
        return ("", s[0])
    for i, ch in enumerate(s):
        if ch in VOWELS:
            return (s[:i], ch)
    return (s, "?")


def run_blind_syllabary_probe(
    corpus: Sequence[Sequence[str]],
    evaluate_positive_control: bool = False,
    n_perm: int = 1000,
    seed: int = 20260301,
) -> Dict[str, Any]:
    """Run opaque-ID distributional grid recovery on a syllabary corpus.

    Converts sign strings to integer IDs before building positional and
    left/right transition features. Optionally evaluates post-hoc Ventris
    row/column lift and Kober alternation rate on deciphered controls.

    Args:
        corpus: Sequence of words, each a sequence of syllabogram labels.
        evaluate_positive_control: If True, score post-hoc consonant/vowel
            grid recovery using known phonetic values.
        n_perm: Number of permutation draws for empirical p-values.
        seed: Deterministic NumPy PRNG seed.

    Returns:
        Dictionary of corpus counts, label-free alternating-stem statistics,
        positional concentration, and optional ``positive_control_grid`` stats.
    """
    counts = collections.Counter(s for w in corpus for s in w)
    active = sorted(s for s, c in counts.items() if c >= 2)
    idx_map = {s: i for i, s in enumerate(active)}
    V = len(active)

    # Positional and left/right transition matrix using ONLY opaque indices.
    pos = np.zeros((V, 3), dtype=np.float64)
    left = np.zeros((V, V + 1), dtype=np.float64)
    right = np.zeros((V, V + 1), dtype=np.float64)
    stem_endings: Dict[Tuple[int, ...], set] = collections.defaultdict(set)
    for w in corpus:
        ids = [idx_map[s] for s in w if s in idx_map]
        for k, sid in enumerate(ids):
            if k == 0:
                pos[sid, 0] += 1.0
            elif k == len(ids) - 1:
                pos[sid, 2] += 1.0
            else:
                pos[sid, 1] += 1.0
            left[sid, ids[k - 1] if k > 0 else V] += 1.0
            right[sid, ids[k + 1] if k + 1 < len(ids) else V] += 1.0
        if len(ids) >= 3:
            stem_endings[tuple(ids[:-1])].add(ids[-1])

    feats = np.concatenate([
        pos / np.maximum(pos.sum(axis=1, keepdims=True), 1.0),
        left / np.maximum(left.sum(axis=1, keepdims=True), 1.0),
        right / np.maximum(right.sum(axis=1, keepdims=True), 1.0),
    ], axis=1)
    norms = np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    feats = feats / norms
    sim = feats @ feats.T

    alt_stems = {
        st: sorted(ends) for st, ends in stem_endings.items() if len(ends) >= 2
    }
    alt_pairs: List[Tuple[int, int]] = []
    for ends in alt_stems.values():
        for i in range(len(ends)):
            for j in range(i + 1, len(ends)):
                alt_pairs.append((ends[i], ends[j]))

    # Label-free positional concentration.
    pos_prob = pos / np.maximum(pos.sum(axis=1, keepdims=True), 1.0)
    obs_pos_conc = float(np.mean(np.max(pos_prob, axis=1)))
    rng = np.random.default_rng(seed)

    # Null for alternating stems: permute sign IDs preserving word lengths.
    flat = [idx_map[s] for w in corpus for s in w if s in idx_map]
    lengths = [sum(1 for s in w if s in idx_map) for w in corpus]
    null_alt = np.empty(n_perm, dtype=np.float64)
    for t in range(n_perm):
        perm = rng.permutation(flat)
        off = 0
        se: Dict[Tuple[int, ...], set] = collections.defaultdict(set)
        for length in lengths:
            w_p = perm[off:off + length]
            off += length
            if length >= 3:
                se[tuple(w_p[:-1])].add(int(w_p[-1]))
        null_alt[t] = sum(1 for v in se.values() if len(v) >= 2)
    p_alt = float((np.sum(null_alt >= len(alt_stems)) + 1.0) / (n_perm + 1.0))

    res: Dict[str, Any] = {
        "n_words": len(corpus),
        "n_tokens": len(flat),
        "n_vocab_active": V,
        "observed_alternating_stems": len(alt_stems),
        "null_mean_alternating_stems": round(float(np.mean(null_alt)), 3),
        "alternating_stems_p_value": round(p_alt, 5),
        "observed_positional_concentration": round(obs_pos_conc, 4),
    }

    if evaluate_positive_control:
        cvs = [_split_cv(s) for s in active]
        cs = np.asarray([c for c, _ in cvs])
        vs = np.asarray([v for _, v in cvs])
        triu = np.triu_indices(V, k=1)
        ps = sim[triu]

        def lift(arr: np.ndarray) -> float:
            """Compute same-group minus cross-group mean cosine similarity."""
            same = arr[triu[0]] == arr[triu[1]]
            return float(np.mean(ps[same]) - np.mean(ps[~same]))

        c_lift = lift(cs)
        v_lift = lift(vs)
        kober_rate = (
            float(np.mean([
                1.0 if cs[a] == cs[b] and cs[a] != "" else 0.0
                for a, b in alt_pairs
            ]))
            if alt_pairs
            else 0.0
        )
        nc = np.empty(n_perm)
        nv = np.empty(n_perm)
        nk = np.empty(n_perm)
        for t in range(n_perm):
            cp = rng.permutation(cs)
            vp = rng.permutation(vs)
            nc[t] = lift(cp)
            nv[t] = lift(vp)
            nk[t] = (
                float(np.mean([
                    1.0 if cp[a] == cp[b] and cp[a] != "" else 0.0
                    for a, b in alt_pairs
                ]))
                if alt_pairs
                else 0.0
            )
        p_c = float((np.sum(nc >= c_lift) + 1.0) / (n_perm + 1.0))
        p_v = float((np.sum(nv >= v_lift) + 1.0) / (n_perm + 1.0))
        p_k = float((np.sum(nk >= kober_rate) + 1.0) / (n_perm + 1.0))
        res["positive_control_grid"] = {
            "shared_consonant_sim_lift": round(c_lift, 5),
            "shared_consonant_p_value": round(p_c, 5),
            "shared_vowel_sim_lift": round(v_lift, 5),
            "shared_vowel_p_value": round(p_v, 5),
            "kober_alternation_pairs_total": len(alt_pairs),
            "kober_same_consonant_rate": round(kober_rate, 4),
            "kober_same_consonant_null_mean": round(float(np.mean(nk)), 4),
            "kober_same_consonant_p_value": round(p_k, 5),
        }
    return res


def _etruscan_morph_class(w: str) -> str | None:
    """Assign a post-hoc Etruscan morphological suffix class for evaluation.

    Args:
        w: Lowercase ASCII Etruscan word token.

    Returns:
        Morphological class label if matched, otherwise ``None``.
    """
    if len(w) < 4:
        return None
    if w.endswith(("khe", "ce", "ke", "ike", "uke", "ake")):
        return "verbal_past"
    if w.endswith(("khva", "rva", "ser", "sur", "ler", "tur", "ner")):
        return "plural_nominal"
    if w.endswith(("leri", "reri", "eri", "shi", "si", "ale", "le", "tale")):
        return "pertinentive_dative"
    if w.endswith(("al", "sl", "tl", "nl", "sh", "as", "es", "is", "us")):
        return "genitive"
    if w.endswith(("ik", "ek", "ak", "uk", "um", "am", "im", "em")):
        return "enclitic_or_loc"
    return None


def run_blind_etruscan_morphology(
    tokens: Sequence[str] | None = None,
    n_perm: int = 1000,
    seed: int = 20262701,
) -> Dict[str, Any]:
    """Test whether blind sublexical SVD separates Etruscan morphology.

    Args:
        tokens: Optional sequence of Etruscan tokens. Defaults to the combined
            Archaic and Late Etruscan epigraphic corpus.
        n_perm: Number of label permutations for the empirical null.
        seed: Deterministic NumPy PRNG seed.

    Returns:
        Dictionary containing unique word count, active feature count,
        observed similarity margin, z-score, p-value, and permutation count.
    """
    if tokens is not None:
        toks = list(tokens)
    else:
        toks = tokenize_ascii(
            ETRUSCAN_ARCHAIC_TEXT + "\n" + ETRUSCAN_LATE_TEXT
        )
    uniq = sorted(set(toks))
    doc_freq: collections.Counter = collections.Counter()
    per_w = []
    for w in uniq:
        s = f"^{w}$"
        fc: collections.Counter = collections.Counter()
        for n in (2, 3, 4):
            for i in range(len(s) - n + 1):
                fc[f"g{n}:{s[i:i + n]}"] += 1.0
        if len(w) >= 2:
            fc[f"beg2:{w[:2]}"] += 1.5
            fc[f"end2:{w[-2:]}"] += 2.0
        if len(w) >= 3:
            fc[f"end3:{w[-3:]}"] += 2.0
        per_w.append(fc)
        for k in fc:
            doc_freq[k] += 1
    active_keys = [k for k, df in sorted(doc_freq.items()) if df >= 2]
    vocab = {k: i for i, k in enumerate(active_keys)}
    X = np.zeros((len(uniq), len(vocab)), dtype=np.float64)
    n_docs = float(len(uniq))
    for i, fc in enumerate(per_w):
        for k, v in fc.items():
            j = vocab.get(k)
            if j is not None:
                idf = math.log((n_docs + 1.0) / (doc_freq[k] + 1.0)) + 1.0
                X[i, j] = v * idf
    X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    U, S, _ = np.linalg.svd(X, full_matrices=False)
    rank = min(12, U.shape[1])
    Z = U[:, :rank] * S[:rank]
    Z /= np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)
    sim = Z @ Z.T

    l_idx, labels = [], []
    for i, w in enumerate(uniq):
        c = _etruscan_morph_class(w)
        if c is not None:
            l_idx.append(i)
            labels.append(c)
    sub = sim[np.ix_(l_idx, l_idx)]
    la = np.asarray(labels)
    triu = np.triu_indices(len(la), k=1)
    ps = sub[triu]

    def margin(arr: np.ndarray) -> float:
        """Compute within-class minus between-class mean cosine similarity."""
        same = arr[triu[0]] == arr[triu[1]]
        return float(np.mean(ps[same]) - np.mean(ps[~same]))

    obs = margin(la)
    rng = np.random.default_rng(seed)
    null = np.asarray(
        [margin(rng.permutation(la)) for _ in range(n_perm)],
        dtype=np.float64,
    )
    z_score = float((obs - np.mean(null)) / max(float(np.std(null)), 1e-12))
    p_val = float((np.sum(null >= obs) + 1.0) / (n_perm + 1.0))
    return {
        "n_unique_words": len(uniq),
        "n_active_sublexical_features": len(vocab),
        "observed_margin": round(obs, 5),
        "z_score": round(z_score, 3),
        "p_value": round(p_val, 5),
        "n_permutations": n_perm,
    }


def run_syncope_shift_test(
    archaic: Sequence[str] | None = None,
    late: Sequence[str] | None = None,
    n_perm: int = 1000,
    seed: int = 20262703,
) -> Dict[str, Any]:
    """Quantify 5th-c. BCE Etruscan vowel syncope between Archaic and Late.

    Args:
        archaic: Optional Archaic Etruscan token list.
        late: Optional Late Etruscan token list.
        n_perm: Number of permutation draws for empirical p-values.
        seed: Deterministic NumPy PRNG seed.

    Returns:
        Dictionary reporting vowel-ratio drop, max consonant-cluster rise,
        and one-sided permutation p-values for both shifts.
    """
    a_toks = (
        list(archaic)
        if archaic is not None
        else tokenize_ascii(ETRUSCAN_ARCHAIC_TEXT)
    )
    l_toks = (
        list(late)
        if late is not None
        else tokenize_ascii(ETRUSCAN_LATE_TEXT)
    )
    av = [sum(1 for c in w if c in VOWELS) / max(1, len(w)) for w in a_toks]
    lv = [sum(1 for c in w if c in VOWELS) / max(1, len(w)) for w in l_toks]
    ac = [
        max((len(r) for r in re.findall(r"[^aeiou]+", w)), default=0)
        for w in a_toks
    ]
    lc = [
        max((len(r) for r in re.findall(r"[^aeiou]+", w)), default=0)
        for w in l_toks
    ]
    obs_v = float(np.mean(av) - np.mean(lv))
    obs_c = float(np.mean(lc) - np.mean(ac))
    cv = np.asarray(av + lv)
    cc = np.asarray(ac + lc)
    na = len(a_toks)
    rng = np.random.default_rng(seed)
    nv = np.empty(n_perm)
    nc = np.empty(n_perm)
    for t in range(n_perm):
        p = rng.permutation(len(cv))
        nv[t] = float(np.mean(cv[p[:na]]) - np.mean(cv[p[na:]]))
        nc[t] = float(np.mean(cc[p[na:]]) - np.mean(cc[p[:na]]))
    p_v = float((np.sum(nv >= obs_v) + 1.0) / (n_perm + 1.0))
    p_c = float((np.sum(nc >= obs_c) + 1.0) / (n_perm + 1.0))
    return {
        "vowel_ratio_drop_archaic_to_late": round(obs_v, 5),
        "vowel_ratio_drop_p_value": round(p_v, 5),
        "consonant_cluster_rise_archaic_to_late": round(obs_c, 4),
        "consonant_cluster_rise_p_value": round(p_c, 5),
    }


def _prof(tokens: Sequence[str], mode: str) -> Dict[str, float]:
    """Build an L1-normalized sublexical n-gram profile for a token sequence.

    Args:
        tokens: Sequence of lowercase ASCII words.
        mode: Feature subset selector: ``"all_sublexical"``, ``"char_23"``,
            or ``"final_suffix"``.

    Returns:
        Dictionary mapping feature keys to normalized relative frequencies.
    """
    c: collections.Counter = collections.Counter()
    for w in tokens:
        s = f"^{w}$"
        if mode in ("all_sublexical", "char_23"):
            for n in (2, 3):
                for i in range(len(s) - n + 1):
                    c[f"g{n}:{s[i:i + n]}"] += 1.0
        if mode in ("all_sublexical", "final_suffix"):
            if len(w) >= 2:
                c[f"e2:{w[-2:]}"] += 2.0
            if len(w) >= 3:
                c[f"e3:{w[-3:]}"] += 2.0
            c[f"e1:{w[-1:]}"] += 1.0
    tot = sum(c.values()) or 1.0
    return {k: v / tot for k, v in c.items()}


def _cos(a: Dict[str, float], b: Dict[str, float]) -> float:
    """Compute cosine similarity between two sparse feature dictionaries.

    Args:
        a: First feature weight mapping.
        b: Second feature weight mapping.

    Returns:
        Cosine similarity in ``[0.0, 1.0]`` for non-negative profiles.
    """
    num = sum(a[k] * b[k] for k in (set(a) & set(b)))
    na = math.sqrt(sum(v * v for v in a.values())) or 1e-12
    nb = math.sqrt(sum(v * v for v in b.values())) or 1e-12
    return num / (na * nb)


def run_cross_corpus_tyrsenian_test(
    n_perm: int = 1000,
    seed: int = 20262702,
) -> Dict[str, Any]:
    """Test Lemnian Stele sublexical affinity to Etruscan vs IE controls.

    Evaluates three feature regimes (``all_sublexical``, ``char_23``, and
    ``final_suffix``) to expose the Greek omicron orthographic confound on
    final suffixes while testing Tyrsenian affinity on internal 2..3-grams.

    Args:
        n_perm: Number of corpus-word permutation draws per feature mode.
        seed: Base deterministic NumPy PRNG seed.

    Returns:
        Dictionary keyed by feature mode reporting top-1 neighbor, cosine
        scores, Tyrsenian-over-IE margin, and empirical permutation p-value.
    """
    corpora = {
        "etruscan_archaic": tokenize_ascii(ETRUSCAN_ARCHAIC_TEXT),
        "etruscan_late": tokenize_ascii(ETRUSCAN_LATE_TEXT),
        "lemnian": tokenize_ascii(LEMNIAN_TEXT),
        "latin_archaic": tokenize_ascii(LATIN_ARCHAIC_TEXT),
        "umbrian": tokenize_ascii(UMBRIAN_TEXT),
        "greek_archaic": tokenize_ascii(GREEK_ARCHAIC_TEXT),
    }
    pool_names = [
        "etruscan_archaic",
        "etruscan_late",
        "latin_archaic",
        "umbrian",
        "greek_archaic",
    ]
    pool_words = [w for k in pool_names for w in corpora[k]]
    sizes = [len(corpora[k]) for k in pool_names]
    out: Dict[str, Any] = {}
    for midx, mode in enumerate(["all_sublexical", "char_23", "final_suffix"]):
        profs = {k: _prof(v, mode) for k, v in corpora.items()}
        sims = {k: _cos(profs["lemnian"], profs[k]) for k in pool_names}
        ranked = sorted(sims.items(), key=lambda kv: -kv[1])
        m_etr = 0.5 * (sims["etruscan_archaic"] + sims["etruscan_late"])
        m_ie = (
            sims["latin_archaic"] + sims["umbrian"] + sims["greek_archaic"]
        ) / 3.0
        obs = m_etr - m_ie
        rng = np.random.default_rng(seed + midx * 31)
        null = np.empty(n_perm)
        for t in range(n_perm):
            perm = rng.permutation(len(pool_words))
            off = 0
            sp = {}
            for k, sz in zip(pool_names, sizes):
                chunk = [pool_words[i] for i in perm[off:off + sz]]
                sp[k] = _cos(profs["lemnian"], _prof(chunk, mode))
                off += sz
            etr_null = 0.5 * (sp["etruscan_archaic"] + sp["etruscan_late"])
            ie_null = (
                sp["latin_archaic"] + sp["umbrian"] + sp["greek_archaic"]
            ) / 3.0
            null[t] = etr_null - ie_null
        p_val = float((np.sum(null >= obs) + 1.0) / (n_perm + 1.0))
        out[mode] = {
            "top1_neighbor": ranked[0][0],
            "top1_cosine": round(ranked[0][1], 5),
            "lemnian_to_etruscan_mean": round(m_etr, 5),
            "lemnian_to_ie_controls_mean": round(m_ie, 5),
            "tyrsenian_over_ie_margin": round(obs, 5),
            "p_value": round(p_val, 5),
        }
    return out
