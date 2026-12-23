# -*- coding: utf-8 -*-
"""Signal-agnostic confidence-span layer.

Thermo Chat colors text by per-token Shannon entropy — a purely statistical signal with no idea
where a claim came from. This module measures something different and, for a legal product, more
useful: PROVENANCE. For every sentence of the delivered answer, is it (1) quoted or very closely
paraphrased from an identified source, (2) the model's own conclusion but drawing on an identified
source, or (3) the model's own reasoning with no source behind it at all? Three categories, one
formula, no LLM judge call — see provenance_spans' docstring for the exact equations, specified
with the same rigor as Thermo Chat's own H_t/T_t (named constants, stated bounds, no hidden
tuning).

This is module history worth keeping, because the three earlier designs it replaced are each a
real, documented lesson:
  1. attribution_spans / citation_spans (citation-link and attribution-check reuse): only ever
     covered a sentence that happened to cite a source or attribute a statement to a document.
     Most answers, and every answer that cited nothing, got NOTHING from either — the opposite
     of what "work on reasoning models... luna and terra" requires.
  2. self_consistency_spans (K-sample resampling + one LLM judge call): fixed the coverage gap
     by sampling the same turn multiple times and asking a judge where the samples agreed,
     contradicted, or stayed silent. Real signal, but expensive (K extra generations + a judge
     call per turn, live-tested at roughly 4-5x cost) and an indirect proxy for the actual
     question a reader asks, which is provenance, not cross-sample agreement.
  3. provenance_spans (current): answers the provenance question directly, and with a formula
     instead of a second judge call — zero extra LLM cost, deterministic, testable without a
     fake judge. The tradeoff, stated plainly: lexical overlap is not semantic understanding. It
     can be fooled by coincidental word overlap, and it will miss a paraphrase that reuses none
     of a source's actual vocabulary. See provenance_spans' docstring for the formula and its
     stated, named constants — exactly the kind of thing that needs calibrating against real
     traffic before the thresholds below should be trusted (same posture the architecture doc's
     "Calibration" section already takes toward the entropy display bands).

Also still here: real per-token Shannon entropy from Chat Completions logprobs, for the dev
testers/staff only (gpt-4o*, gpt-4.1*, deepseek-chat -- see model_registry.supports_logprobs).

Reference:
  Kim, M. H. (2026). "Thermo Pulse: Entropy-Feedback Temperature Control for Autoregressive
  Language Model Decoding." Preprints.org, posted 4 November 2026.
  https://doi.org/10.20944/preprints202611.0277.v1 -- licensed CC BY 4.0.
token_entropy reimplements that paper's Eq. 1 (renormalized top-5 entropy, bounded by ln 5);
group_words follows its word-level display rule (a word's value is the MAX over its tokens). The
Thermo Chat demo package itself is All Rights Reserved; nothing here is copied from it.

What we can and cannot reproduce on OpenAI (each verified live, 2026-11-10):
  - CAN: H_t. top_logprobs=5 gives the five highest log-probs, which are pre-temperature (they
    barely move between temperature 0 and 1.8), i.e. the raw-logit distribution Eq. 1 requires.
    token_entropy matches an independent Eq. 1 implementation to ~5e-12 on live gpt-4o-mini
    tokens; mean H was 0.33 nats, in line with the preprint's 0.26-0.29.
  - CANNOT: the Thermo Pulse controller (Eq. 2, per-token temperature T_t) or its 5% cutoff.
    The API takes one fixed temperature per request (a per-token value is rejected outright),
    so there is no T_t here -- publishing a "temperature" we never applied would be
    fabrication. Only h (nats) and hn = h/ln5 (0-1) are emitted.
  - CANNOT on reasoning models: gpt-5.6-luna/terra reject logprobs on both APIs ("logprobs are
    not supported with reasoning models"), so production legal answers get no H_t at all --
    the reason provenance_spans exists as the signal that does work on them.
One deliberate divergence from the demo package: its remote/vLLM path computes entropy over the
raw top-5 probabilities WITHOUT renormalizing, a different quantity from Eq. 1. We renormalize,
as the paper and the package's own local engine do.

Fails open throughout: any error here must never alter or block an answer, only omit a span.
"""

from __future__ import annotations

import html
import json
import logging
import math
import os
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

SCHEMA_VERSION = 1
LN5 = math.log(5)


def confidence_enabled() -> bool:
    """CONFIDENCE_SPANS: ON by default, following the repo's own default-on idiom
    (LEGAL_USE_RESPONSES_API at the_server.py:2880, LEGAL_ATTRIBUTION_CHECK at
    attribution_check.py:104). Read fresh on every call so it is flippable without a restart.
    This is a behavior flag, not a secret: it must not be added to the committed .env."""
    return os.getenv("CONFIDENCE_SPANS", "true").strip().lower() not in ("0", "false", "no", "off")


@dataclass
class Span:
    quote: str
    tier: str  # "QUOTED" | "SOURCED" | "UNSOURCED"
    source: str  # "citation" | "provenance" | "entropy"
    why: str = ""
    ref: Optional[str] = None
    #: Short machine code for `why` ("quoted" | "sourced" | "unsourced" | "citation"), so a client
    #: can show its own localized hover text. Only the Korean path sets it today; left out of the
    #: dict when unset so PH/UK payloads are byte-for-byte what they were.
    why_code: Optional[str] = None

    def to_dict(self) -> dict:
        d = {
            "quote": self.quote,
            "tier": self.tier,
            "source": self.source,
            "why": self.why,
            "ref": self.ref,
        }
        if self.why_code:
            d["why_code"] = self.why_code
        return d


# ---------------------------------------------------------------------------
# Entropy (Chat Completions logprobs only -- see module docstring)
# ---------------------------------------------------------------------------

def token_entropy(logprobs: List[Optional[float]]) -> Optional[float]:
    """Renormalized top-5 Shannon entropy in nats (preprint Eq. 1: H_t = -sum(q_i * ln q_i),
    q renormalized so sum(q) = 1, bounded by ln(5) ~= 1.6094). `logprobs` is the list of raw
    logprob floats from one token's top_logprobs. Returns None if nothing usable is given --
    callers must treat None as "no signal", never as 0."""
    probs = [
        math.exp(min(lp, 0.0))
        for lp in (logprobs or [])
        if isinstance(lp, (int, float)) and math.isfinite(lp)
    ]
    if not probs:
        return None
    total = sum(probs)
    if total <= 0:
        return None
    q = [p / total for p in probs]
    return -sum(p * math.log(p + 1e-12) for p in q)


def group_words(entries: List[tuple]) -> List[dict]:
    """entries: [(token_text, h_or_None)] in emission order, built from logprobs.content[].token
    -- never from the yielded delta text, which the_server.py's streaming loop runs through
    .replace("~","-") and first-line REASON: buffering before it reaches the client. A new word
    starts whenever a token's text begins with whitespace/newline (matches the Thermo Chat
    reference's own client-side rule, and the preprint's stated word-level display). A word's
    score is the MAX h among its own tokens that have a measured h -- matching the reference
    exactly (its README: "the interface uses the maximum entropy ... observed among its measured
    tokens")."""
    words: List[dict] = []
    cur_text = ""
    cur_hs: List[Optional[float]] = []

    def flush():
        text = cur_text.strip()
        if not text:
            return
        measured = [h for h in cur_hs if h is not None]
        h = max(measured) if measured else None
        words.append({
            "w": text,
            "h": round(h, 4) if h is not None else None,
            "hn": round(h / LN5, 4) if h is not None else None,
            "n": len(cur_hs),
        })

    for token_text, h in entries:
        token_text = token_text or ""
        is_new_word = bool(token_text) and token_text[0] in (" ", "\n", "\t") and cur_text
        if is_new_word:
            flush()
            cur_text = ""
            cur_hs = []
        cur_text += token_text
        cur_hs.append(h)
    flush()
    return words


def entropy_payload(entries: List[tuple]) -> Optional[dict]:
    if not entries:
        return None
    words = group_words(entries)
    if not words:
        return None
    return {
        "unit": "nats",
        "ceiling": round(LN5, 4),
        "metric_source": "top5_renormalized",
        "words": words,
    }


def to_live_frame(token_text: str, h: Optional[float]) -> str:
    """One [CONF]...[/CONF] frame per token, sent only when ChatRequest.confidence_live is set
    (dev testers; the relay never sends this field -- see model_registry.supports_logprobs and
    ChatRequest.confidence_live). Mirrors the [TRACE] sentinel pattern exactly: the websocket
    handler must send_text() this and then `continue`, the same way it already does for [TRACE],
    so it never reaches full_response. That `continue` is the whole safety property the previous
    attempt's [METRIC] frames omitted."""
    payload = {
        "token": token_text,
        "h": round(h, 4) if h is not None else None,
        "hn": round(h / LN5, 4) if h is not None else None,
    }
    return "[CONF]" + json.dumps(payload, ensure_ascii=False) + "[/CONF]"


# ---------------------------------------------------------------------------
# Sentence extraction -- matches what marked.parse() actually renders
# ---------------------------------------------------------------------------
#
# A span's quote is matched CLIENT-SIDE against the text of the RENDERED markdown DOM, not
# final_text's raw markdown source (see confidence-render.js's render(): it always renders
# markdown first, via marked.parse(), then overlays spans by walking the result's text nodes).
# Markdown rendering strips "#"/"-"/">"/"**" markup and un-wraps "[label](url)" links to their
# label text, so a quote has to be built the SAME way -- cleaned, not verbatim -- or it will
# never be found in the DOM marked.parse() actually produces. _plain_for_match does exactly the
# same cleanup marked.js performs, so the two line up.

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_TABLE_ROW = re.compile(r"^\|(.+)\|\s*$")
_TABLE_SEP_CELL = re.compile(r"^:?-{1,}:?$")
_WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it of on or that the their this to was were "
    "which with should would could may can not no must also any each both same into than then there "
    "these those its his her him she he they them said says say do does did done be been being "
    "will shall if but so such more most other some such no nor only own same so than too very just "
    "about above after again against all am because before below between both down during "
    "further here how once under until while who whom why".split()
)


#: Markdown link whose label may contain ONE level of nested brackets -- UK neutral citations
#: put "[2010]" inside the label ("[Gold Group v BDW [2010] EWHC 323 Jurisprudence](url)"),
#: which a plain [^\]]+ label pattern stops at, leaving raw markdown in the quote (found live).
_MD_LINK_RE = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])+)\]\(([^)\s]+)\)")
_MD_HTTP_LINK_RE = re.compile(r"\[((?:[^\[\]]|\[[^\[\]]*\])+)\]\((https?://[^)\s]+)\)")
#: An embedded citation anchor (`<a href=...>...</a>`), stripped out of a line the same way
#: _MD_HTTP_LINK_RE strips a markdown link below -- the anchor's own text is left to
#: quoted_citation_spans (href-matched), but unlike the old whole-line skip, the prose sharing
#: that line with it is still a candidate. A heavily-cited answer (every line carries a citation)
#: previously lost ALL of its provenance coverage this way -- _candidate_sentences returned []
#: for the whole answer, so provenance_spans (by its own "if not sentences: return spans"
#: contract) returned [] too, with no error anywhere: the exact opposite of this module's
#: founding reason for existing (see the module docstring's lesson #1 -- "every answer that
#: cited nothing got NOTHING," now joined by "every answer that cited everywhere" got nothing
#: either). Found live, 2026-11-19: two real legal_uk turns (one DeepSeek-involved, one pure
#: gpt-5.6-luna -- confirmed model-independent) where every line of a long, citation-dense
#: answer had an inline anchor, so the confidence toggle never appeared despite a correct answer.
_HTML_ANCHOR_RE = re.compile(r"<a\b[^>]*>.*?</a>", re.IGNORECASE | re.DOTALL)


def _plain_for_match(s: str) -> str:
    """Cleans one line/sentence down to what marked.parse() will actually render as visible
    text, so a span's quote matches a real text node instead of silently never matching
    markdown-syntax characters that never reach the DOM."""
    s = re.sub(r"<[^>]+>", "", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = re.sub(r"^#{1,6}\s*", "", s)
    s = re.sub(r"^[-*+]\s+", "", s)
    # Ordered-list markers too: marked renders "1. " as <ol> numbering, never as text, so a
    # quote that kept it could never match the DOM (found live: spans silently dropped).
    s = re.sub(r"^\d{1,3}[.)]\s+", "", s)
    s = re.sub(r"^>\s?", "", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)", r"\1", s)
    s = re.sub(r"`([^`]+)`", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


#: Safety bound only -- NOT a coverage choice. An earlier hard limit of 80 left everything after
#: the first screenful of a long answer unshaded (found live: 54 of 407 blocks covered on a
#: 31K-char UK answer). Real answers stay far below this; it exists so a pathological output
#: can't produce an unbounded payload.
MAX_CANDIDATE_SENTENCES = 2000


def _candidate_sentences(text: str, limit: int = MAX_CANDIDATE_SENTENCES) -> List[str]:
    """Cleaned sentence/cell text, matching what the rendered DOM will contain -- NOT verbatim
    substrings of final_text's raw markdown source (see the module-level comment above for
    why). Nothing is skipped by line type: headings, bullets and blockquotes are all candidates,
    because leaving any of them uncolored reads as "this part was never checked" next to
    sentences that were -- the opposite of what coverage should communicate.

    One thing is still split out rather than matched here, for a structural reason rather than
    a content one: a markdown table row is split into its individual CELLS instead of treated as
    one sentence, since marked.js renders each cell as its own <td> with its own isolated text
    node, so only a per-cell quote can ever match.

    An embedded citation anchor (`<a href=...>...</a>`) is stripped out of its line rather than
    matched -- citation_spans already covers that link precisely via href matching, and a
    sentence spanning INTO an anchor element can never be found as one contiguous text node
    after rendering (the anchor's text lives in its own child text node, split off from the
    surrounding prose). Critically, this only removes the anchor itself: the rest of the line's
    prose is still a candidate, same as a markdown link's surrounding text below. An earlier
    version skipped the WHOLE line whenever it contained any anchor at all, which meant a
    citation-dense answer -- every line carrying a link -- got zero provenance coverage, not
    partial: found live on two real legal_uk turns, confirmed model-independent."""
    out: List[str] = []
    for line in (text or "").splitlines():
        stripped = line.lstrip()
        if not stripped:
            continue
        stripped = _HTML_ANCHOR_RE.sub("", stripped).strip()
        if not stripped:
            continue
        # Markdown http(s) links get the same treatment as embedded <a href> anchors: the link
        # is left to quoted_citation_spans (href-matched, styled in place), so it's removed
        # here rather than also wrapped in a <mark> inside its own <a>. Unlike the HTML case,
        # the surrounding prose on the line stays a candidate -- marked renders the link as a
        # separate inline element, so the prose before/after it is still matchable.
        stripped = _MD_HTTP_LINK_RE.sub("", stripped).strip()
        if not stripped:
            continue
        table_row = _TABLE_ROW.match(stripped)
        if table_row:
            for cell in table_row.group(1).split("|"):
                cleaned = _plain_for_match(cell)
                if cleaned and not _TABLE_SEP_CELL.match(cleaned):
                    out.append(cleaned)
                    if len(out) >= limit:
                        return out
            continue
        for raw_sentence in _SENT_SPLIT.split(stripped):
            cleaned = _plain_for_match(raw_sentence)
            if len(cleaned) >= 3:
                out.append(cleaned)
                if len(out) >= limit:
                    return out
    return out


#: Same character class legal_citations._normalize_quote_text strips. Sources built from the
#: legal pool come through collect_tool_result_text_corpus, which already removed these, so the
#: sentence side has to drop them too or a real quotation (“...”) can never verbatim-match.
_QUOTE_CHARS = re.compile(r'[\"“”‘’*_`「」『』〈〉《》]')


_MARKUP_TAG_RE = re.compile(r"<[^<>]{0,2000}>")


def _clean_source(text: str) -> str:
    """Source text as a reader would see it. National Archives judgments arrive as Akoma Ntoso
    XML with HTML entities (found live: Lord Radcliffe's dictum stored as
    '<p class=quote>&#8220;&#8230;frustration occurs ...'), so a verbatim quotation of it
    never matched, and markup words ("xmlns", "oasis", "akn") leaked into the vocabulary.
    Entities are decoded and tags dropped before any matching or scoring."""
    if not text:
        return ""
    text = html.unescape(_MARKUP_TAG_RE.sub(" ", html.unescape(str(text))))
    return re.sub(r"\s+", " ", text).strip()


def _normalize(text: str) -> str:
    # NFC first: Hangul can arrive decomposed (NFD jamo) from some sources, which would never
    # match the precomposed syllables the model writes. A no-op for ASCII.
    text = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", _QUOTE_CHARS.sub("", text)).strip().casefold()


def _toks(text: str) -> Set[str]:
    """Casefolded content words, stopwords and short tokens (<3 chars) dropped -- distinctive
    vocabulary only, the same idea attribution_check.py's own tokenizer uses for its excerpt
    relevance scoring."""
    return {w for w in _WORD_RE.findall((text or "").casefold()) if len(w) >= 3 and w not in _STOPWORDS}


# ---------------------------------------------------------------------------
# Claim-unit splitting -- breaks a compound sentence into atomic units at connectives
# before scoring, so a QUOTED clause trailing (or leading) an UNSOURCED one is never hidden
# behind a single whole-sentence verdict (found live: the masking case in provenance_spans'
# own docstring history). Validated as a branch prototype (prototypes/claim_split_batch.py)
# against 10 realistic + 14 adversarial cases -- see prototypes/NOTES.md for the full verdict
# -- before being folded in here.
# ---------------------------------------------------------------------------

# English connectives plausible in UK/legal prose. Sorted longest-first below so
# "provided that" matches before a bare "that" could ever be considered.
_CONNECTIVES = [
    "provided that", "except that", "on the other hand", "notwithstanding",
    "subject to", "save that", "nevertheless", "nonetheless", "accordingly",
    "however", "although", "therefore", "whereas", "meanwhile", "though",
    "unless", "hence", "thus", "while", "but", "yet",
]

# A connective only marks a genuine clause boundary when it follows a comma/semicolon --
# "but" mid-noun-phrase ("nothing but the truth") never does.
_CONN_RE = re.compile(
    r"[,;]\s+(" + "|".join(re.escape(c) for c in sorted(_CONNECTIVES, key=len, reverse=True)) + r")\b,?\s*",
    re.IGNORECASE,
)

# These five subordinators are the ones adversarial testing caught opening a reduced,
# verbless aside ("although serious,", "while sympathetic...,") rather than a genuine
# subordinate clause. The others (but, however, therefore, ...) were never observed
# misfiring this way, even with an unrelated later comma inside the clause they open, so
# they are left unguarded rather than adding a check with no observed failure to fix.
_RISKY_SUBORDINATORS = frozenset({"although", "though", "while", "whereas", "yet"})

# A reduced aside omits its own subject ("[being] delayed", "[though it was] sympathetic")
# and launches straight into an adjective/participle/adverb; a genuine subordinate clause
# always opens with its own subject (determiner, pronoun, quantifier, or proper noun) first.
_SUBJECT_STARTERS = frozenset(
    "the a an this these that those his her their its our your my many some most each "
    "every any no such he she it they we you i one".split()
)
_WORD_FINDER = re.compile(r"[a-zA-Z']+")


def _opens_subjectless_aside(sentence: str, after: int) -> bool:
    """True when the text from `after` (just past a matched connective) to the next comma
    does NOT open with its own subject -- the structural signature of a reduced
    parenthetical aside ("although delayed,", "while sympathetic...,") rather than a
    genuine subordinate clause ("although the claimant appealed,"). Known residual gap,
    accepted rather than fixed (prototypes/NOTES.md): a genuine clause whose subject is a
    bare common noun immediately followed by an unrelated comma (e.g. an appositive) is
    indistinguishable from an aside by this heuristic and gets missed -- that only ever
    falls back to whole-sentence scoring for the clause in question, never to a wrong tier."""
    next_comma = sentence.find(",", after)
    if next_comma == -1:
        return False
    window_words = _WORD_FINDER.findall(sentence[after:next_comma])
    if not window_words:
        return True
    first = window_words[0].lower()
    if first in _SUBJECT_STARTERS:
        return False
    # A capitalised first word this far into the sentence is almost certainly a proper
    # noun acting as a subject ("while Parliament intended..."), not an adjective.
    return not window_words[0][0].isupper()


def _split_into_claim_units(sentence: str) -> List[str]:
    """Breaks one candidate sentence into atomic claim units at connectives, so a compound
    sentence is scored per clause instead of hidden behind one whole-sentence verdict. The
    connective word stays at the START of the unit it introduces ("X, but Y" -> ["X", "but
    Y"]). Guarded by _opens_subjectless_aside for the five risky subordinators, so a
    parenthetical aside ("X, although Y, Z") is never torn out as its own confidently-tagged
    unit. Returns [sentence] unchanged when no genuine boundary is found -- the common case,
    since most candidate sentences aren't compound."""
    parts: List[str] = []
    last = 0
    for m in _CONN_RE.finditer(sentence):
        word = m.group(1).lower()
        if word in _RISKY_SUBORDINATORS and _opens_subjectless_aside(sentence, m.end()):
            continue  # parenthetical aside -- not a genuine clause boundary, skip it
        head = sentence[last:m.start()].strip(" ,;")
        if head:
            parts.append(head)
        last = m.start(1)  # next unit starts AT the connective word, not after it
    tail = sentence[last:].strip(" ,;")
    if tail:
        parts.append(tail)
    return parts if len(parts) > 1 else [sentence]


# ---------------------------------------------------------------------------
# Provenance spans -- the formula
# ---------------------------------------------------------------------------

#: QUOTED requires a near-verbatim match at least this many characters long, so two short,
#: generic phrases ("the employer") that happen to coincide don't register as a quotation.
QUOTE_MIN_CHARS = 20

#: SOURCED requires the IDF-weighted coverage score C(S) (see provenance_spans' docstring for
#: the formula) to reach this fraction. STARTING VALUE, stated plainly like Thermo Chat's own
#: preprint states its alpha/beta/H* constants: "fixed without a separate tuning set... a
#: systematic search is left for future work." Calibrate against real traffic before trusting
#: this number -- see the architecture doc's "Calibration" section, which already takes this
#: posture toward the entropy display bands and should take the same one here.
SOURCED_COVERAGE_THRESHOLD = 0.45


#: QUOTE_MIN_CHARS is tuned for English. A Hangul syllable carries roughly two English letters'
#: worth of content, so a Hangul-heavy sentence clears the bar at fewer characters. STARTING
#: VALUE, to calibrate on dev KR traffic like every other constant here.
QUOTE_MIN_CHARS_HANGUL = 12

_HANGUL_CHAR_RE = re.compile(r"[\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")
_LATIN_OR_HANGUL_RE = re.compile(r"[A-Za-z\uac00-\ud7a3\u1100-\u11ff\u3130-\u318f]")


def is_hangul_heavy(text: str) -> bool:
    """True when most of the letters in `text` are Hangul."""
    letters = _LATIN_OR_HANGUL_RE.findall(text or "")
    if not letters:
        return False
    return len(_HANGUL_CHAR_RE.findall(text)) * 2 > len(letters)


def _quote_min_chars(norm_s: str) -> int:
    return QUOTE_MIN_CHARS_HANGUL if is_hangul_heavy(norm_s) else QUOTE_MIN_CHARS


def _verbatim_source_index(sentence: str, sources: List[str], *, normalized: bool = False) -> int:
    """Index of the first source `sentence` is a near-verbatim match of, or -1. See
    _is_verbatim_match for the rule; this is the same check, returning WHICH source matched so
    the Korean path can name it in the span's `why`."""
    norm_s = _normalize(sentence)
    min_chars = _quote_min_chars(norm_s)
    if len(norm_s) < min_chars:
        return -1
    # An elided quotation ("…frustration occurs … radically different …") is QUOTED when every
    # substantive fragment appears in ONE source -- never stitched across different sources.
    # Fragments shorter than the minimum are connective ("and", "a thing") and are ignored,
    # but at least one fragment must clear that bar.
    fragments = [f.strip(" ,;:.") for f in _ELLIPSIS_RE.split(norm_s)]
    fragments = [f for f in fragments if len(f) >= min_chars]
    if not fragments:
        return -1
    elided = len(fragments) > 1 or _ELLIPSIS_RE.search(norm_s) is not None
    for i, src in enumerate(sources):
        norm_src = src if normalized else _normalize(src)
        if not norm_src:
            continue
        if norm_s in norm_src:
            return i
        if elided and all(f in norm_src for f in fragments):
            return i
        if len(norm_src) >= min_chars and norm_src in norm_s:
            return i
        if _long_verbatim_run(norm_s, norm_src):
            return i
    return -1


def _is_verbatim_match(sentence: str, sources: List[str], *, normalized: bool = False) -> bool:
    """Q(S) in the module docstring's formula: 1 if the normalized sentence (or a long enough
    normalized source passage) is a substring of the other, else 0. QUOTE_MIN_CHARS keeps a
    short, generic sentence from registering as a "quotation" of an unrelated source purely by
    coincidence (QUOTE_MIN_CHARS_HANGUL for a Hangul-heavy sentence).

    `normalized=True` means `sources` were already passed through _normalize -- provenance_spans
    does that once per turn, since sources are now full statute/judgment texts and
    re-normalizing every one of them for every sentence would be quadratic in answer length."""
    return _verbatim_source_index(sentence, sources, normalized=normalized) >= 0


#: A long sentence is also QUOTED when one contiguous verbatim run covers at least this share of
#: it AND at least QUOTE_RUN_MIN_CHARS -- for a quotation whose only retrieved copy is a snippet
#: cut mid-sentence (found live: "eing performed because ..."). 100 identical characters in a row
#: is far beyond coincidental overlap. Uncalibrated, like the other constants here.
QUOTE_RUN_MIN_SHARE = 0.5
QUOTE_RUN_MIN_CHARS = 100
_RUN_WINDOW, _RUN_STEP = 40, 8


#: QUOTE_RUN_MIN_CHARS for a Hangul-heavy sentence, on the same two-to-one reasoning as
#: QUOTE_MIN_CHARS_HANGUL ("「근로기준법」 제23조제1항은 '...'라고 규정합니다" quotes ~60 characters).
QUOTE_RUN_MIN_CHARS_HANGUL = 50


def _long_verbatim_run(norm_s: str, norm_src: str) -> bool:
    """Longest run of consecutive 40-char windows of the sentence that all occur in the source,
    each found right after the previous one (so the run is contiguous in the source too)."""
    min_run = QUOTE_RUN_MIN_CHARS_HANGUL if is_hangul_heavy(norm_s) else QUOTE_RUN_MIN_CHARS
    need = max(min_run, int(QUOTE_RUN_MIN_SHARE * len(norm_s)))
    if len(norm_s) < need or len(norm_src) < need:
        return False
    best = 0
    i = 0
    while i + _RUN_WINDOW <= len(norm_s):
        pos = norm_src.find(norm_s[i:i + _RUN_WINDOW])
        if pos == -1:
            i += _RUN_STEP
            continue
        start, j = i, i
        while j + _RUN_STEP + _RUN_WINDOW <= len(norm_s) and \
                norm_src.startswith(norm_s[j + _RUN_STEP:j + _RUN_STEP + _RUN_WINDOW], pos + (j + _RUN_STEP - start)):
            j += _RUN_STEP
        # Extend to the true end of the matching stretch (up to one step beyond the last window).
        end = j + _RUN_WINDOW
        while end < len(norm_s) and pos + (end - start) < len(norm_src) and norm_s[end] == norm_src[pos + (end - start)]:
            end += 1
        best = max(best, end - start)
        if best >= need:
            return True
        i = j + _RUN_STEP
    return False


_ELLIPSIS_RE = re.compile(r"\s*(?:…|\.\.\.|\[\.\.\.\]|\[…\])\s*")


def _coverage_score(sentence_toks: Set[str], idf: Dict[str, float]) -> float:
    """C(S) in the module docstring's formula: the IDF-weighted fraction of the sentence's own
    distinctive vocabulary that also appears somewhere in the source corpus.

        C(S) = sum(idf(w) for w in T(S) if w in corpus vocabulary) / sum(idf(w) for w in T(S))

    where T(S) is the sentence's distinctive (non-stopword) word set. A word idf() has no entry
    for (meaning it never appeared in the corpus at all) contributes 0 to the numerator and
    idf.get(w, 1.0) to the denominator -- an unseen word still counts against coverage with a
    neutral weight, rather than being silently dropped from the computation, which would let a
    sentence made entirely of corpus-absent words score an undefined or inflated ratio. Returns
    0.0 for a sentence with no distinctive vocabulary at all (nothing to evaluate -- treated as
    not covered, never as covered by default)."""
    if not sentence_toks:
        return 0.0
    total = sum(idf.get(w, 1.0) for w in sentence_toks)
    if total <= 0:
        return 0.0
    covered = sum(idf.get(w, 1.0) for w in sentence_toks if w in idf)
    return covered / total


def _source_idf(sources: List[str]) -> Dict[str, float]:
    """idf(w) = ln(1 + N / df(w)), N = number of source documents, df(w) = how many of them
    contain w -- the exact formula attribution_check.py's own _idf already uses for excerpt
    relevance scoring, applied here to whole source documents instead of passage windows."""
    doc_toks = [_toks(s) for s in sources if s and s.strip()]
    n = max(1, len(doc_toks))
    df: Dict[str, int] = {}
    for toks in doc_toks:
        for w in toks:
            df[w] = df.get(w, 0) + 1
    return {w: math.log(1 + n / c) for w, c in df.items()}


def provenance_spans(
    final_text: str,
    sources: List[str],
    *,
    threshold: float = SOURCED_COVERAGE_THRESHOLD,
) -> List[Span]:
    """Classifies every sentence of `final_text` into exactly three tiers, by formula, no LLM
    call:

      QUOTED    -- Q(S) = 1 (see _is_verbatim_match): the sentence is a near-verbatim match of
                   something in `sources`.
      SOURCED   -- Q(S) = 0 and C(S) >= threshold (see _coverage_score): the sentence is the
                   model's own wording, but its distinctive vocabulary substantially overlaps
                   the source corpus's vocabulary.
      UNSOURCED -- Q(S) = 0 and C(S) < threshold: the sentence shares little or no distinctive
                   vocabulary with any available source.

    `sources` is plain text: whatever was actually available when this turn was generated
    (retrieved case law/legislation snippets for legal personas, exhibit texts, or the client's
    own prior messages for intake) -- built by the caller, since what counts as "a source" is
    different per persona. An empty `sources` list means every sentence falls to UNSOURCED
    (C(S) is 0 against an empty corpus by construction), which is correct: nothing was available
    to draw on.

    Every sentence gets a tier; none are ever omitted -- an earlier version of this module
    omitted an "unaddressed" verdict, which produced large uncolored stretches of real answers
    indistinguishable from "checked and clean" (found live, during testing). There is no such
    gap here: the formula always returns a definite classification.

    Each candidate sentence is first broken into atomic claim units at connectives (see
    _split_into_claim_units) and classified per unit, not per whole sentence -- a compound
    sentence like "X, but [unsourced opinion]." previously let one clause's QUOTED/SOURCED
    match cover the other, entirely unrelated, clause (found live, confirmed on a branch
    prototype before this was folded in). A sentence with no connective boundary yields
    exactly one unit, so this never changes anything for the common, non-compound case.

    Deterministic and free: no network call, no judge, so no "fails open on exception" story is
    needed for the classification step itself -- the only failure mode is a bug, not a flaky
    dependency. Still wrapped by the caller in the same try/except discipline as every other
    confidence.py function, as defence in depth."""
    spans: List[Span] = []
    if not final_text:
        return spans
    sentences = _candidate_sentences(final_text)
    if not sentences:
        return spans
    sources = [_clean_source(s) for s in (sources or [])]
    idf = _source_idf(sources)
    norm_sources = [_normalize(s) for s in sources]
    for sentence in sentences:
        for unit in _split_into_claim_units(sentence):
            if _is_verbatim_match(unit, norm_sources, normalized=True):
                spans.append(Span(quote=unit, tier="QUOTED", source="provenance",
                                   why="near-verbatim match of an available source"))
                continue
            score = _coverage_score(_toks(unit), idf)
            if score >= threshold:
                spans.append(Span(quote=unit, tier="SOURCED", source="provenance",
                                   why=f"{score:.0%} of its distinctive terms appear in the available sources"))
            else:
                spans.append(Span(quote=unit, tier="UNSOURCED", source="provenance",
                                   why="no available source shares this sentence's distinctive vocabulary"))
    return spans


# ---------------------------------------------------------------------------
# Citation links -- QUOTED when a link resolves, zero computation (exact, not scored)
# ---------------------------------------------------------------------------

_LEGAL_REF_ANCHOR_RE = re.compile(
    r'<a href="([^"]+)" class="legal-ref (law|jurisprudence)"[^>]*>(.*?)</a>', re.S
)


def quoted_citation_spans(text: str, search_results) -> List[Span]:
    """Citation links already embedded as `<a class="legal-ref ...">` HTML by
    legal_citations.format_legal_citation_links (which runs INSIDE _finalize_legal_response,
    before this function or anything else ever sees final_text) get QUOTED when their href
    resolves to one of the turn's actually-retrieved sources -- an exact, zero-cost check
    (classify_href), not a formula needing a threshold. A link that does NOT resolve gets no
    span at all: this module now has exactly three tiers with no separate "flagged as wrong"
    case, so an unresolved link's surrounding sentence is classified like any other text by
    provenance_spans instead.

    Fails open: any exception is logged and simply omits this part of the signal."""
    spans: List[Span] = []
    if not text:
        return spans
    try:
        from legal_citations import allowed_url_set, classify_href
        allowed = allowed_url_set(search_results)
        links = [(href, re.sub(r"<[^>]+>", "", raw_label).strip())
                 for href, _kind, raw_label in _LEGAL_REF_ANCHOR_RE.findall(text)]
        # Markdown-form citations too: UK answers can carry "[label Jurisprudence](url)" instead
        # of legal-ref <a> HTML (found live; the UK regression suite accepts both forms).
        links += [(href, _plain_for_match(raw_label).strip("*_ ")) for raw_label, href in _MD_HTTP_LINK_RE.findall(text)]
        seen = set()
        for href, label in links:
            if not label or (href, label) in seen:
                continue
            seen.add((href, label))
            if classify_href(href, allowed) == "ok":
                spans.append(Span(quote=label, tier="QUOTED", source="citation",
                                   why="citation link resolves to a retrieved source", ref=href))
    except Exception as e:
        logging.warning("confidence.quoted_citation_spans failed (no spans produced): %s", e)
    return spans


# ---------------------------------------------------------------------------
# Korean (legal_kr) -- code splits the sentences, one low-effort model call labels them
# ---------------------------------------------------------------------------
#
# The English formula above can't read Korean: _WORD_RE only knows ASCII words, _SENT_SPLIT only
# splits before A-Z/0-9, and the connectives are English. A Korean answer came out as one
# UNSOURCED span covering the whole paragraph (checked locally, 2026-12-18). So for legal_kr:
#   1. sentences are split by code (korean_sentences), so every quote is a verbatim slice of the
#      rendered answer and still matches in the app;
#   2. a sentence that is a near-verbatim quote of a retrieved source is QUOTED by the same
#      deterministic check as PH/UK, with no model call;
#   3. every other sentence is labelled SOURCED or UNSOURCED by ONE model call per turn
#      (gpt-5.6-luna on low effort by default -- see the_server._kr_confidence_labeller);
#   4. statute and case citations by name (「근로기준법」 제23조, 대법원 2023다12345) that match a
#      retrieved Korean Law MCP result become citation spans with a stable `kr:` ref key, which
#      ilovelawyer-api turns into a KR Library link.
# Fails open: a timeout, an error or unparseable model output means NO payload for the turn,
# never a turn painted UNSOURCED. A sentence the model skips simply gets no span.

#: Sentence end inside a Korean paragraph: . ! ? (or their full-width forms) followed by
#: whitespace, where the next character starts a new sentence -- Hangul, 「, (, a quote mark,
#: or (as in English) a capital letter or digit.
_KR_SENT_END = re.compile(r"[.!?。！？]\s+(?=[\uac00-\ud7a3\u1100-\u11ff「『(（\"'“‘A-Z0-9])")
#: Korean dates ("2026. 1. 29.") -- a period inside or at the end of one never ends a sentence.
_KR_DATE_RE = re.compile(r"\d{4}\.\s*\d{1,2}\.\s*\d{1,2}\.")
#: A period right after an article/paragraph/item number ("제23조.", "제1항.", "제2호.") is a
#: listing, not a sentence end -- Korean sentences end on a verb (…다.).
_KR_PROVISION_END_RE = re.compile(r"(?:제\s*\d+\s*조(?:\s*의\s*\d+)?|\d+\s*항|\d+\s*호)$")


def korean_sentences(text: str) -> List[str]:
    """Splits one line of Korean prose into sentences. Unlike _SENT_SPLIT, splits when the next
    sentence starts with Hangul, and never inside a date or right after a provision number."""
    text = text or ""
    protected = [(m.start(), m.end()) for m in _KR_DATE_RE.finditer(text)]
    out: List[str] = []
    start = 0
    for m in _KR_SENT_END.finditer(text):
        dot = m.start()
        if any(s <= dot < e for s, e in protected):
            continue
        if _KR_PROVISION_END_RE.search(text[start:dot]):
            continue
        piece = text[start:dot + 1].strip()
        if piece:
            out.append(piece)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


# Citations by name. ilovelawyer-api's KR citation-link rewrite (legal-citation-link-rewrite.ts)
# uses the SAME patterns and the same key format -- change both together.
#
#   statute: 「근로기준법」 제23조, 「근로기준법」 제23조제1항, 근로기준법 제23조의2 제3호
#   case:    대법원 2023다12345, 2023두54914, 서울고등법원 2019나2034567, 2020헌마123
#
# A bare (unbracketed) statute name must be one Hangul word ending in 법/법률/령/규칙, so ordinary
# prose before "제N조" isn't swallowed into the name.
KR_STATUTE_CITATION_RE = re.compile(
    r"(?:「(?P<bname>[^」\n]{1,60})」|(?<![\uac00-\ud7a3])(?P<name>[\uac00-\ud7a3]{1,30}(?:법률|법|령|규칙)))"
    r"\s*제\s*(?P<art>\d+)\s*조(?:\s*의\s*(?P<sub>\d+))?"
    r"(?:\s*제?\s*(?P<para>\d+)\s*항)?(?:\s*제?\s*(?P<item>\d+)\s*호)?"
)
KR_CASE_CITATION_RE = re.compile(
    r"(?:(?P<court>대법원|헌법재판소|[\uac00-\ud7a3]{2,10}(?:고등|지방|행정|가정|회생)법원(?:\s*[\uac00-\ud7a3]{1,6}지원)?)\s*)?"
    r"(?<![\d\uac00-\ud7a3])(?P<num>\d{2,4}[\uac00-\ud7a3]{1,3}\d{1,7})(?!\d)"
)


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", s or ""))


@dataclass
class KrCitation:
    label: str  # the citation exactly as written in the answer
    key: str    # "kr:law:근로기준법:제23조" | "kr:case:2023다12345"
    kind: str   # "law" | "case"
    name: str   # statute name, or the case number
    article: Optional[str] = None  # "제23조" / "제23조의2"


def find_kr_citations(text: str) -> List[KrCitation]:
    """Every statute or case citation by name in `text`, in order (duplicates kept)."""
    found: List[Tuple[int, KrCitation]] = []
    taken: List[Tuple[int, int]] = []
    for m in KR_STATUTE_CITATION_RE.finditer(text or ""):
        name = _compact(m.group("bname") or m.group("name"))
        art = f"제{m.group('art')}조" + (f"의{m.group('sub')}" if m.group("sub") else "")
        label = m.group(0).strip()
        found.append((m.start(), KrCitation(label=label, key=f"kr:law:{name}:{art}", kind="law", name=name, article=art)))
        taken.append((m.start(), m.end()))
    for m in KR_CASE_CITATION_RE.finditer(text or ""):
        if any(s <= m.start("num") < e for s, e in taken):
            continue
        num = _compact(m.group("num"))
        # A bare "2023년" or "12개" is not a case number: require a case-type marker of the
        # usual 1-3 Hangul letters that isn't a counter word.
        marker = re.sub(r"\d", "", num)
        if marker in _NOT_CASE_MARKERS:
            continue
        found.append((m.start(), KrCitation(label=m.group(0).strip(), key=f"kr:case:{num}", kind="case", name=num)))
    found.sort(key=lambda t: t[0])
    return [c for _, c in found]


#: Hangul that can follow a number in ordinary prose and would otherwise read as a case-type
#: marker ("2023년", "3개월", "10일").
_NOT_CASE_MARKERS = frozenset(
    "년 월 일 개 개월 명 회 건 원 만원 억 억원 시 분 초 세 살 차 층 호 항 조 장 절 편 관 번 위 등 퍼센트 배 주 주일 년도 년간 일간".split()
)


def _kr_entry_matches(citation: KrCitation, title: str, text: str) -> bool:
    hay = _compact(f"{title}\n{text}")
    if citation.kind == "law":
        return citation.name in hay and (citation.article or "") in hay
    return citation.name in hay


def kr_citation_spans(text: str, pool_entries: List[dict]) -> List[Span]:
    """A citation by name gets a QUOTED citation span when a retrieved Korean Law MCP result is
    that statute article or that decision (its title or text names both). `ref` is the stable
    `kr:` key ilovelawyer-api maps to a KR Library link; a citation with no matching result gets
    no span, same as an unresolved PH/UK link."""
    spans: List[Span] = []
    seen: Set[str] = set()
    entries = [
        (str(e.get("title") or ""), str(e.get("text") or ""))
        for e in (pool_entries or []) if isinstance(e, dict)
    ]
    for c in find_kr_citations(text):
        if c.key in seen:
            continue
        for title, body in entries:
            if _kr_entry_matches(c, title, body):
                seen.add(c.key)
                spans.append(Span(quote=c.label, tier="QUOTED", source="citation",
                                  why=title or c.label, ref=c.key, why_code="citation"))
                break
    return spans


def kr_candidate_sentences(text: str, limit: int = MAX_CANDIDATE_SENTENCES) -> List[str]:
    """_candidate_sentences for Korean: the same line handling and markdown cleanup (so quotes
    match the rendered DOM), with korean_sentences in place of the English splitter and no
    connective splitting -- the model labels each whole sentence. Citations by name are left IN
    the quote: ilovelawyer-api removes a citation's text from the quotes only when it actually
    turns it into a link (the app skips link text when matching), so an unlinked citation still
    matches as plain prose."""
    out: List[str] = []
    for line in (text or "").splitlines():
        stripped = line.lstrip()
        if not stripped:
            continue
        stripped = _HTML_ANCHOR_RE.sub("", stripped).strip()
        stripped = _MD_HTTP_LINK_RE.sub("", stripped).strip()
        if not stripped:
            continue
        table_row = _TABLE_ROW.match(stripped)
        if table_row:
            for cell in table_row.group(1).split("|"):
                cleaned = _plain_for_match(cell)
                if cleaned and not _TABLE_SEP_CELL.match(cleaned):
                    out.append(cleaned)
                    if len(out) >= limit:
                        return out
            continue
        # Clean the whole line first, then split: list markers and bold never straddle a split.
        for sentence in korean_sentences(_plain_for_match(stripped)):
            if len(sentence) >= 2:
                out.append(sentence)
                if len(out) >= limit:
                    return out
    return out


@dataclass
class KrSource:
    title: str
    text: str
    kind: str = "other"  # "statute" | "decision" | "other" -- statute/decision text goes first


#: Characters of source text sent to the labeller, in total and per source. Statute and decision
#: text first, so a long research turn can't crowd out the authorities. Calibrate on dev.
KR_LABEL_SOURCE_BUDGET = int(os.getenv("CONFIDENCE_KR_SOURCE_BUDGET", "24000") or 24000)
KR_LABEL_SOURCE_MAX = 8000
#: At most this many sentences go to the model in one call; any past it get no span.
KR_LABEL_MAX_SENTENCES = 200

_KIND_ORDER = {"statute": 0, "decision": 1, "other": 2}

KR_LABEL_SYSTEM = (
    "You check a Korean legal answer against the sources that were available when it was written. "
    "For each numbered sentence, decide:\n"
    "- SOURCED: what the sentence states is supported by one of the numbered sources (it may be "
    "paraphrased, summarised or applied to the user's facts, but the legal content comes from that source).\n"
    "- UNSOURCED: no source supports it (the writer's own reasoning, general knowledge, advice, "
    "or a claim the sources don't contain).\n"
    "Judge only against the sources given. Headings, greetings and pure transitions are UNSOURCED.\n"
    'Reply with JSON only, no prose: {"labels": [{"i": <sentence number>, "label": "SOURCED" | "UNSOURCED", '
    '"source": <source number or null>}]}, one entry per sentence.'
)


def _budgeted_sources(sources: List[KrSource]) -> List[Tuple[int, KrSource, str]]:
    """(original index, source, excerpt) within the character budget, statutes/decisions first."""
    order = sorted(range(len(sources)), key=lambda i: (_KIND_ORDER.get(sources[i].kind, 2), i))
    remaining = KR_LABEL_SOURCE_BUDGET
    picked: List[Tuple[int, KrSource, str]] = []
    for i in order:
        if remaining <= 0:
            break
        src = sources[i]
        body = _clean_source(src.text)
        if not body:
            continue
        excerpt = body[:min(KR_LABEL_SOURCE_MAX, remaining)]
        remaining -= len(excerpt)
        picked.append((i, src, excerpt))
    return picked


def build_kr_label_prompt(sentences: List[str], sources: List[KrSource]) -> Tuple[str, List[int]]:
    """The labeller's user message, and for each source number shown (1-based) the index into
    `sources` it stands for."""
    picked = _budgeted_sources(sources)
    lines = ["SOURCES:"]
    shown: List[int] = []
    for n, (i, src, excerpt) in enumerate(picked, start=1):
        shown.append(i)
        lines.append(f"[{n}] {src.title or '(untitled)'}\n{excerpt}")
    if not picked:
        lines.append("(none)")
    lines.append("\nSENTENCES:")
    for n, s in enumerate(sentences, start=1):
        lines.append(f"{n}. {s}")
    return "\n".join(lines), shown


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.S)


def parse_kr_labels(raw: str, n_sentences: int, n_sources: int) -> Optional[Dict[int, Tuple[str, Optional[int]]]]:
    """{sentence index (0-based): (label, source number 1-based or None)}, or None when the
    output isn't the JSON asked for. Entries out of range or with an unknown label are skipped
    (that sentence gets no span); a source number out of range is dropped, keeping the label."""
    if not raw:
        return None
    m = _JSON_OBJ_RE.search(raw)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except (ValueError, TypeError):
        return None
    labels = data.get("labels") if isinstance(data, dict) else None
    if not isinstance(labels, list):
        return None
    out: Dict[int, Tuple[str, Optional[int]]] = {}
    for item in labels:
        if not isinstance(item, dict):
            continue
        i, label, src = item.get("i"), item.get("label"), item.get("source")
        if not isinstance(i, int) or isinstance(i, bool) or not 1 <= i <= n_sentences:
            continue
        label = str(label or "").upper()
        if label not in ("SOURCED", "UNSOURCED"):
            continue
        if not (isinstance(src, int) and not isinstance(src, bool) and 1 <= src <= n_sources):
            src = None
        out[i - 1] = (label, src)
    return out


def korean_provenance_spans(
    final_text: str,
    sources: List[KrSource],
    labeller: Optional[Callable[[str, str], str]],
) -> Optional[List[Span]]:
    """legal_kr provenance spans (see this section's header comment). Returns None when the turn
    should get NO payload: no labeller available, or the labeller raised (timeout) or returned
    something unparseable. Otherwise every sentence QUOTED by the verbatim check, plus the
    model's SOURCED/UNSOURCED for the rest (a sentence it skipped gets no span)."""
    if not final_text:
        return []
    sentences = kr_candidate_sentences(final_text)
    if not sentences:
        return []
    cleaned = [_clean_source(s.text) for s in sources]
    norm_sources = [_normalize(t) for t in cleaned]
    spans_by_index: Dict[int, Span] = {}
    to_label: List[int] = []
    for idx, sentence in enumerate(sentences):
        hit = _verbatim_source_index(sentence, norm_sources, normalized=True)
        if hit >= 0:
            spans_by_index[idx] = Span(quote=sentence, tier="QUOTED", source="provenance",
                                       why=sources[hit].title or "near-verbatim match of an available source",
                                       why_code="quoted")
        else:
            to_label.append(idx)
    to_label = to_label[:KR_LABEL_MAX_SENTENCES]
    if to_label:
        if labeller is None:
            return None
        batch = [sentences[i] for i in to_label]
        user, shown = build_kr_label_prompt(batch, sources)
        try:
            raw = labeller(KR_LABEL_SYSTEM, user)
        except Exception as e:  # timeout, API error -- fail open: no payload this turn
            logging.warning("confidence.korean_provenance_spans: labeller failed, no payload: %s", e)
            return None
        labels = parse_kr_labels(raw, len(batch), len(shown))
        if labels is None:
            logging.warning("confidence.korean_provenance_spans: unparseable labeller output, no payload")
            return None
        for pos, (label, src_no) in labels.items():
            idx = to_label[pos]
            src = sources[shown[src_no - 1]] if src_no else None
            if label == "SOURCED":
                spans_by_index[idx] = Span(quote=sentences[idx], tier="SOURCED", source="provenance",
                                           why=(src.title if src and src.title else "supported by an available source"),
                                           why_code="sourced")
            else:
                spans_by_index[idx] = Span(quote=sentences[idx], tier="UNSOURCED", source="provenance",
                                           why="no available source supports this sentence",
                                           why_code="unsourced")
    return [spans_by_index[i] for i in sorted(spans_by_index)]


# ---------------------------------------------------------------------------
# Payload assembly
# ---------------------------------------------------------------------------

def build_payload(
    persona: str,
    model: Optional[str],
    spans: List[Span],
    *,
    tokens: Optional[dict] = None,
    checked: bool = False,
    legend: str = "provenance",
) -> dict:
    """`coverage` is the honesty field: "none" means no check ran at all (never shown as clean
    unmarked text implying classification happened), "partial" means one of (provenance
    classification, entropy telemetry) ran, "full" means both. `checked` is passed by the caller
    to distinguish "ran and found nothing to flag" (spans == [] but checked == True) from
    "never ran" (checked == False, "none") -- an empty span list alone cannot tell those apart."""
    spans = spans or []
    if checked and tokens:
        coverage = "full"
    elif checked or tokens:
        coverage = "partial"
    else:
        coverage = "none"
    return {
        "type": "confidence",
        "v": SCHEMA_VERSION,
        "persona": persona,
        "model": model,
        "coverage": coverage,
        "legend": legend,
        "spans": [s.to_dict() for s in spans],
        "tokens": tokens,
    }


def to_frame(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False)
