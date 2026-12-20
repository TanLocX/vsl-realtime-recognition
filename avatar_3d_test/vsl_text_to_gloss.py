"""Tier 1: Vietnamese Text -> VSL Gloss + NMM + OOV Fingerspelling translator.

Follows the vivo CCL24 sign language avatar pipeline (Text -> Gloss/NMM -> Motion Blending)
and natural Vietnamese Sign Language (NNKH) grammar patterns:
- Strip VSL-omitted function words (là, của, những, các, rất, quá, lắm, thì, mà, đang, đã, sẽ, với, ở, tại...)
- Move temporal adverbs (hôm nay, ngày mai, hôm qua, bây giờ) to sentence start
- S + V + O -> S + O + V reordering for core known verb + object patterns
- Negation handling (không muốn -> khong_muon [SHAKE], không hiểu -> khong_hieu [SHAKE, BROW_DOWN],
  or V + khong [SHAKE])
- Yes/No questions -> attach [BROW_UP] at end; WH-questions -> move WH word to end + [BROW_DOWN]
- OOV fallback -> decompose Vietnamese words into 29 QIPEDC base letter glosses (chu_*)
- Estimate vowel visemes (aa, ih, ou, ee, oh) for subtle avatar lip-sync/mouthing
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

# Multi-word phrases checked via longest-match first.
# Each entry maps normalized lowercase phrase -> (gloss, display_vi, default_nmm, role)
# role: "noun", "pronoun", "verb", "adj", "neg", "wh", "time", "social", "num", "question"
PHRASE_LEXICON: list[tuple[str, str, str, list[str], str]] = [
    ("người khiếm thính", "diec", "Điếc / Khiếm thính", [], "adj"),
    ("người điếc", "diec", "Điếc", [], "adj"),
    ("khiếm thính", "diec", "Khiếm thính", [], "adj"),
    ("có cần không", "can_khong", "Cần không?", ["BROW_UP"], "question"),
    ("cần không", "can_khong", "Cần không?", ["BROW_UP"], "question"),
    ("không hiểu", "khong_hieu", "Không hiểu", ["SHAKE", "BROW_DOWN"], "verb"),
    ("không muốn", "khong_muon", "Không muốn", ["SHAKE"], "verb"),
    ("xin chào", "xin_chao", "Xin chào", ["SMILE", "NOD"], "social"),
    ("cảm ơn", "cam_on", "Cảm ơn", ["SMILE", "NOD"], "social"),
    ("cám ơn", "cam_on", "Cảm ơn", ["SMILE", "NOD"], "social"),
    ("xin lỗi", "xin_loi", "Xin lỗi", ["SAD"], "social"),
    ("gia đình", "gia_dinh", "Gia đình", [], "noun"),
    ("giúp đỡ", "giup_do", "Giúp đỡ", [], "verb"),
    ("hôm nay", "hom_nay", "Hôm nay", [], "time"),
    ("ngày mai", "ngay_mai", "Ngày mai", [], "time"),
    ("hôm qua", "hom_qua", "Hôm qua", [], "time"),
    ("bây giờ", "bay_gio", "Bây giờ", [], "time"),
    ("tại sao", "tai_sao", "Tại sao?", ["BROW_DOWN"], "wh"),
    ("bao nhiêu", "bao_nhieu", "Bao nhiêu?", ["BROW_DOWN"], "wh"),
    ("ở đâu", "o_dau", "Ở đâu?", ["BROW_DOWN"], "wh"),
    ("điếc", "diec", "Điếc", [], "adj"),
    ("chào", "xin_chao", "Chào", ["SMILE", "NOD"], "social"),
    ("giúp", "giup_do", "Giúp", [], "verb"),
    ("tôi", "toi", "Tôi", [], "pronoun"),
    ("mình", "toi", "Tôi", [], "pronoun"),
    ("em", "toi", "Tôi", [], "pronoun"),
    ("tao", "toi", "Tôi", [], "pronoun"),
    ("bạn", "ban", "Bạn", [], "pronoun"),
    ("cậu", "ban", "Bạn", [], "pronoun"),
    ("anh", "ban", "Bạn", [], "pronoun"),
    ("chị", "ban", "Bạn", [], "pronoun"),
    ("cha", "cha", "Cha", [], "noun"),
    ("bố", "cha", "Cha", [], "noun"),
    ("ba", "cha", "Cha", [], "noun"),
    ("mẹ", "me_ma", "Mẹ", [], "noun"),
    ("má", "me_ma", "Mẹ", [], "noun"),
    ("nhà", "nha", "Nhà", [], "noun"),
    ("có", "co", "Có", ["NOD"], "verb"),
    ("không", "khong", "Không", ["SHAKE"], "neg"),
    ("chưa", "khong", "Chưa / Không", ["SHAKE"], "neg"),
    ("cần", "can_khong", "Cần", [], "verb"),
    ("muốn", "muon", "Muốn", [], "verb"),
    ("thích", "thich", "Thích", ["SMILE"], "verb"),
    ("hiểu", "hieu", "Hiểu", ["NOD"], "verb"),
    ("ai", "ai", "Ai?", ["BROW_DOWN"], "wh"),
    ("gì", "gi", "Gì?", ["BROW_DOWN"], "wh"),
    ("đâu", "o_dau", "Đâu?", ["BROW_DOWN"], "wh"),
    ("một", "so_1", "1", [], "num"),
    ("hai", "so_2", "2", [], "num"),
    ("bốn", "so_4", "4", [], "num"),
    ("năm", "so_5", "5", [], "num"),
    ("sáu", "so_6", "6", [], "num"),
    ("bảy", "so_7", "7", [], "num"),
    ("tám", "so_8", "8", [], "num"),
    ("chín", "so_9", "9", [], "num"),
    ("1", "so_1", "1", [], "num"),
    ("2", "so_2", "2", [], "num"),
    ("3", "so_3", "3", [], "num"),
    ("4", "so_4", "4", [], "num"),
    ("5", "so_5", "5", [], "num"),
    ("6", "so_6", "6", [], "num"),
    ("7", "so_7", "7", [], "num"),
    ("8", "so_8", "8", [], "num"),
    ("9", "so_9", "9", [], "num"),
]

# Pre-sort longest phrase first for greedy matching.
PHRASE_LEXICON.sort(key=lambda item: (-len(item[0].split()), -len(item[0])))

# Function words commonly omitted in natural VSL.
OMITTED_FUNCTION_WORDS = {
    "là",
    "của",
    "những",
    "các",
    "rất",
    "quá",
    "lắm",
    "thì",
    "mà",
    "đang",
    "đã",
    "sẽ",
    "với",
    "ở",
    "tại",
    "tên",
    "một cách",
    "nhé",
    "nha",
    "ạ",
    "ơi",
    "à",
    "đấy",
    "đó",
    "này",
    "nọ",
}

# Mapping of the 29 Vietnamese base letters (without tone marks) -> QIPEDC gloss folder name.
VI_LETTER_TO_GLOSS: dict[str, str] = {
    "a": "chu_a",
    "ă": "chu_aw",
    "â": "chu_aa",
    "b": "chu_b",
    "c": "chu_c",
    "d": "chu_d",
    "đ": "chu_dd",
    "e": "chu_e",
    "ê": "chu_ee",
    "g": "chu_g",
    "h": "chu_h",
    "i": "chu_i",
    "k": "chu_k",
    "l": "chu_l",
    "m": "chu_m",
    "n": "chu_n",
    "o": "chu_o",
    "ô": "chu_oo",
    "ơ": "chu_ow",
    "p": "chu_p",
    "q": "chu_q",
    "r": "chu_r",
    "s": "chu_s",
    "t": "chu_t",
    "u": "chu_u",
    "ư": "chu_uw",
    "v": "chu_v",
    "x": "chu_x",
    "y": "chu_y",
    # Safe fallbacks for loan letters
    "f": "chu_p",
    "j": "chu_i",
    "w": "chu_u",
    "z": "chu_d",
}

# Combining tone marks in Unicode NFD (preserve circumflex \u0302, breve \u0306, horn \u031b!)
TONE_MARKS = {
    "\u0300",  # grave (huyền)
    "\u0301",  # acute (sắc)
    "\u0303",  # tilde (ngã)
    "\u0309",  # hook above (hỏi)
    "\u0323",  # dot below (nặng)
}

REORDERABLE_VERBS = {"thich", "muon", "hieu", "giup_do", "can_khong", "co"}
OBJECT_ROLES = {"noun", "pronoun", "num"}


def strip_vietnamese_tone(ch: str) -> str:
    """Remove only Vietnamese tonal marks while keeping ă, â, đ, ê, ô, ơ, ư intact."""
    low = ch.lower()
    if low == "đ":
        return "đ"
    decomposed = unicodedata.normalize("NFD", low)
    filtered = "".join(c for c in decomposed if c not in TONE_MARKS)
    return unicodedata.normalize("NFC", filtered)


def estimate_visemes(text: str) -> list[str]:
    """Estimate a simple sequence of VRM vowel visemes (aa, ih, ou, ee, oh) from Vietnamese text."""
    visemes: list[str] = []
    for ch in text.lower():
        base = strip_vietnamese_tone(ch)
        v: str | None = None
        if base in {"a", "ă", "â"}:
            v = "aa"
        elif base in {"i", "y"}:
            v = "ih"
        elif base in {"u", "ư"}:
            v = "ou"
        elif base in {"e", "ê"}:
            v = "ee"
        elif base in {"o", "ô", "ơ"}:
            v = "oh"
        if v and (not visemes or visemes[-1] != v):
            visemes.append(v)
    return visemes[:4] if visemes else ["aa"]


def word_to_fingerspell_tokens(word: str) -> list[dict[str, Any]]:
    """Decompose an OOV Vietnamese word into 29-letter QIPEDC fingerspelling tokens."""
    tokens: list[dict[str, Any]] = []
    for ch in word:
        if not ch.isalpha():
            continue
        base = strip_vietnamese_tone(ch)
        gloss = VI_LETTER_TO_GLOSS.get(base)
        if not gloss:
            continue
        tokens.append(
            {
                "gloss": gloss,
                "display_vi": f"{ch.upper()} ({base})",
                "source": "fingerspell",
                "role": "letter",
                "nmm": [],
                "visemes": estimate_visemes(base),
                "duration_scale": 0.72,
            }
        )
    return tokens


def _normalize_text(text: str) -> tuple[str, bool, bool]:
    raw = text.strip()
    is_question = "?" in raw
    is_exclam = "!" in raw
    cleaned = re.sub(r"[.,!?;:\"'()\[\]{}…–—]+", " ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, is_question, is_exclam


def _merge_nmm(base: list[str], extra: list[str]) -> list[str]:
    out = list(base)
    for tag in extra:
        if tag not in out:
            out.append(tag)
    return out


def _match_words(
    words: list[str],
    available_glosses: set[str] | None,
    mode: str,
    rules_applied: list[str],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    i = 0
    n = len(words)

    while i < n:
        low_w = words[i].lower()

        # Check custom exact gloss override first (single word matching folder name)
        if available_glosses and low_w in available_glosses and low_w not in {"a", "e", "o"}:
            items.append(
                {
                    "gloss": low_w,
                    "display_vi": words[i],
                    "source": "lexicon",
                    "role": "noun",
                    "nmm": [],
                    "visemes": estimate_visemes(words[i]),
                    "duration_scale": 1.0,
                }
            )
            i += 1
            continue

        # Special disambiguation: "ba" meaning number 3 vs "cha" when preceded by "số" or followed by noun?
        # Keep simple: if previous word was "số", treat "ba" as so_3.
        if low_w == "ba" and i > 0 and words[i - 1].lower() == "số":
            items.append(
                {
                    "gloss": "so_3",
                    "display_vi": "3",
                    "source": "lexicon",
                    "role": "num",
                    "nmm": [],
                    "visemes": ["aa"],
                    "duration_scale": 0.9,
                }
            )
            i += 1
            continue

        # Greedy longest-match against PHRASE_LEXICON
        matched = None
        for phrase, gloss, display_vi, nmm, role in PHRASE_LEXICON:
            p_words = phrase.split()
            p_len = len(p_words)
            if i + p_len <= n and [w.lower() for w in words[i : i + p_len]] == p_words:
                # Special case in VSL: "có cần ... không" -> skip leading "có" when followed by "cần"
                if phrase == "có" and mode == "vsl" and i + 1 < n and words[i + 1].lower() == "cần":
                    if any(w.lower() == "không" for w in words[i + 1 :]):
                        rules_applied.append("Cấu trúc hỏi 'có ... không' → lược từ 'có', gắn [BROW_UP]")
                        i += 1
                        matched = ("SKIP", 0)
                        break
                # Special case: "người" before "điếc" / "khiếm thính" is already handled by longest-match
                matched = (
                    {
                        "gloss": gloss,
                        "display_vi": display_vi,
                        "source": "lexicon",
                        "role": role,
                        "nmm": list(nmm),
                        "visemes": estimate_visemes(display_vi),
                        "duration_scale": 1.0,
                    },
                    p_len,
                )
                break

        if matched is not None:
            payload, consumed = matched
            if payload == "SKIP":
                continue
            items.append(payload)  # type: ignore[arg-type]
            i += consumed
            continue

        # Skip omitted words in natural VSL mode
        if mode == "vsl" and (
            low_w in OMITTED_FUNCTION_WORDS
            or (low_w == "người" and i + 1 < n and words[i + 1].lower() in {"điếc", "khiếm"})
            or (low_w == "số" and i + 1 < n and words[i + 1].lower().isdigit())
        ):
            rules_applied.append(f"Lược hư từ '{words[i]}' theo cú pháp NNKH")
            i += 1
            continue

        # Otherwise OOV word -> Fingerspelling (29 Vietnamese letters)
        fs_tokens = word_to_fingerspell_tokens(words[i])
        if fs_tokens:
            if len(fs_tokens) > 1:
                rules_applied.append(f"Từ ngoài từ điển '{words[i]}' → đánh vần {len(fs_tokens)} chữ cái")
            else:
                rules_applied.append(f"Từ ngoài từ điển '{words[i]}' → đánh vần chữ cái")
            items.extend(fs_tokens)
        i += 1

    return items


def translate_text_to_vsl(
    text: str,
    mode: str = "vsl",
    available_glosses: set[str] | None = None,
) -> dict[str, Any]:
    """Translate Vietnamese text into a sequence of VSL gloss tokens with NMM and visemes."""
    mode = "signed_vi" if mode == "signed_vi" else "vsl"
    cleaned, is_question, is_exclam = _normalize_text(text)
    if not cleaned:
        return {
            "original_text": text,
            "mode": mode,
            "rules_applied": [],
            "tokens": [],
        }

    rules_applied: list[str] = []
    words = cleaned.split()

    if mode == "signed_vi":
        rules_applied.append("Chế độ Signed Vietnamese: giữ nguyên trật tự từ tiếng Việt")

    tokens = _match_words(words, available_glosses, mode, rules_applied)

    if mode == "vsl" and tokens:
        # 1. Handle "cần ... không" split Yes/No question (e.g., "bạn cần giúp đỡ không?")
        if len(tokens) >= 2 and tokens[-1]["gloss"] == "khong":
            can_idx = next(
                (idx for idx, t in enumerate(tokens[:-1]) if t["gloss"] == "can_khong" and t["display_vi"] == "Cần"),
                None,
            )
            if can_idx is not None:
                obj_slice = tokens[can_idx + 1 : -1]
                prefix = tokens[:can_idx]
                q_tok = {
                    "gloss": "can_khong",
                    "display_vi": "Cần không?",
                    "source": "lexicon",
                    "role": "question",
                    "nmm": ["BROW_UP"],
                    "visemes": estimate_visemes("cần không"),
                    "duration_scale": 1.15,
                }
                tokens = prefix + obj_slice + [q_tok]
                is_question = True
                rules_applied.append("Gộp 'cần ... không' → đưa đối tượng lên trước và kết câu bằng [can_khong + BROW_UP]")

        # 2. Temporal adverb fronting (TIME -> start of sentence)
        time_tokens = [t for t in tokens if t["role"] == "time"]
        if time_tokens and tokens[0]["role"] != "time":
            rest_tokens = [t for t in tokens if t["role"] != "time"]
            tokens = time_tokens + rest_tokens
            t_names = ", ".join(t["display_vi"] for t in time_tokens)
            rules_applied.append(f"Đưa trạng ngữ thời gian ({t_names}) lên đầu câu (TIME-TOPIC-COMMENT)")

        # 3. Negation fusion: khong + V -> V + khong [SHAKE] (when not already fused as khong_muon / khong_hieu)
        i = 0
        new_tokens: list[dict[str, Any]] = []
        while i < len(tokens):
            cur = tokens[i]
            if cur["gloss"] == "khong" and i + 1 < len(tokens):
                nxt = tokens[i + 1]
                if nxt["gloss"] == "muon":
                    new_tokens.append(
                        {
                            "gloss": "khong_muon",
                            "display_vi": "Không muốn",
                            "source": "lexicon",
                            "role": "verb",
                            "nmm": ["SHAKE"],
                            "visemes": estimate_visemes("không muốn"),
                            "duration_scale": 1.0,
                        }
                    )
                    rules_applied.append("Hợp nhất phủ định: 'không' + 'muốn' → khong_muon [SHAKE]")
                    i += 2
                    continue
                if nxt["gloss"] == "hieu":
                    new_tokens.append(
                        {
                            "gloss": "khong_hieu",
                            "display_vi": "Không hiểu",
                            "source": "lexicon",
                            "role": "verb",
                            "nmm": ["SHAKE", "BROW_DOWN"],
                            "visemes": estimate_visemes("không hiểu"),
                            "duration_scale": 1.0,
                        }
                    )
                    rules_applied.append("Hợp nhất phủ định: 'không' + 'hiểu' → khong_hieu [SHAKE, BROW_DOWN]")
                    i += 2
                    continue
                if nxt["role"] in {"verb", "adj"}:
                    nxt = dict(nxt)
                    nxt["nmm"] = _merge_nmm(nxt["nmm"], ["SHAKE"])
                    cur = dict(cur)
                    cur["nmm"] = _merge_nmm(cur["nmm"], ["SHAKE"])
                    new_tokens.extend([nxt, cur])
                    rules_applied.append(f"Đẩy phủ định ra cuối cụm: 'không {nxt['display_vi']}' → {nxt['gloss']} + khong [SHAKE]")
                    i += 2
                    continue
            new_tokens.append(cur)
            i += 1
        tokens = new_tokens

        # 4. Simple S + V + O -> S + O + V reordering for core known verb + object patterns
        for idx in range(len(tokens) - 1):
            t_cur = tokens[idx]
            t_nxt = tokens[idx + 1]
            if (
                t_cur["role"] == "verb"
                and t_cur["gloss"] in REORDERABLE_VERBS
                and t_nxt["role"] in OBJECT_ROLES
                and idx > 0
                and tokens[idx - 1]["role"] in {"pronoun", "noun"}
                and t_cur["gloss"] != "can_khong"
            ):
                tokens[idx], tokens[idx + 1] = t_nxt, t_cur
                rules_applied.append(
                    f"Đảo trật tự S-V-O → S-O-V: '{t_cur['gloss']} {t_nxt['gloss']}' → '{t_nxt['gloss']} {t_cur['gloss']}'"
                )
                break

        # 5. WH-questions -> move WH words to end + [BROW_DOWN]
        wh_tokens = [t for t in tokens if t["role"] == "wh"]
        if wh_tokens:
            non_wh = [t for t in tokens if t["role"] != "wh"]
            for wt in wh_tokens:
                wt["nmm"] = _merge_nmm(wt["nmm"], ["BROW_DOWN"])
            tokens = non_wh + wh_tokens
            rules_applied.append("Đưa từ để hỏi WH về cuối câu kèm nhíu mày [BROW_DOWN]")
        elif is_question:
            # Yes/No question -> attach BROW_UP to the final token
            tokens[-1]["nmm"] = _merge_nmm(tokens[-1]["nmm"], ["BROW_UP"])
            rules_applied.append("Câu hỏi Yes/No → gắn nhướng mày [BROW_UP] ở cuối câu")

        if is_exclam and "SMILE" not in tokens[-1]["nmm"] and "SHAKE" not in tokens[-1]["nmm"]:
            tokens[-1]["nmm"] = _merge_nmm(tokens[-1]["nmm"], ["NOD"])

    # Deduplicate rules while preserving order
    seen_rules: set[str] = set()
    unique_rules: list[str] = []
    for r in rules_applied:
        if r not in seen_rules:
            seen_rules.add(r)
            unique_rules.append(r)

    # Return clean public token fields
    clean_tokens = [
        {
            "gloss": t["gloss"],
            "display_vi": t["display_vi"],
            "source": t["source"],
            "nmm": t["nmm"],
            "visemes": t["visemes"],
            "duration_scale": t["duration_scale"],
        }
        for t in tokens
    ]

    return {
        "original_text": text,
        "mode": mode,
        "rules_applied": unique_rules,
        "tokens": clean_tokens,
    }


if __name__ == "__main__":
    samples = [
        "Xin chào, tôi là người khiếm thính",
        "Tôi không muốn",
        "Bạn cần giúp đỡ không?",
        "Cảm ơn gia đình",
        "Tôi không hiểu",
        "Tên tôi là An",
        "Tôi thích gia đình",
    ]
    for s in samples:
        res = translate_text_to_vsl(s, mode="vsl")
        gloss_str = " -> ".join(
            f"{t['gloss']}{'[' + ','.join(t['nmm']) + ']' if t['nmm'] else ''}" for t in res["tokens"]
        )
        print(f"IN : {s}")
        print(f"OUT: {gloss_str}")
        if res["rules_applied"]:
            print(f"RULE: {' | '.join(res['rules_applied'])}")
        print()
