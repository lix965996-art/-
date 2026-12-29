# -*- coding: utf-8 -*-
"""
中文语音识别的文本归一化与分词工具。

计算口径（重要）：
1. 基础归一化 (normalize_text)：
   - 去除标点符号（中英文标点均去除）与所有空白字符；
   - 英文字母统一转小写；
   - 保留汉字、阿拉伯数字、英文字母。
2. 数字归一化 (normalize_digits)：
   - 在基础归一化之后，将常见中文数字表达（如“二十六”“三十”“一百二”）按语义转换为阿拉伯数字，
     用于“数字归一参考口径”，区分“数字格式书写差异”与“真实识别错误”。
3. CER（字错误率）：基于归一化后的【字符序列】计算 Levenshtein 距离，公式：
      CER = (替换 S + 删除 D + 插入 I) / 参考文本总字符数 N
   使用 JiWER 的字符处理接口（jiwer.process_characters）获得精确 S/D/I 统计。
4. WER（词错误率）：中文不天然以空格分词，因此先用 jieba 分词，再对【词序列】调用 JiWER 的
   process_words / wer 计算：
      WER = (词的替换 S_w + 删除 D_w + 插入 I_w) / 参考文本词数 N_w
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent.parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import re
import unicodedata
from functools import lru_cache
from typing import Dict, List

import jieba
import jiwer

# 关闭 jieba 首次加载时的冗余日志
jieba.setLogLevel(20)

# 仅保留：汉字（含扩展A区常用汉字）、字母、数字，以及数字间小数点的临时哨兵符 \u0001
_KEEP_PATTERN = re.compile(r"[^0-9a-z\u3400-\u4dbf\u4e00-\u9fff\u0001]")

_CN_DIGIT = {
    "零": 0, "〇": 0,
    "一": 1, "幺": 1,
    "二": 2, "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_UNIT = {"十": 10, "百": 100, "千": 1000, "万": 10000}


@lru_cache(maxsize=4096)
def traditional_to_simplified(text: str) -> str:
    """繁体中文转简体中文（基于轻量纯 Python 库 zhconv）。"""
    if not text:
        return ""
    import zhconv
    return zhconv.convert(text, "zh-cn")


def normalize_text(text: str | None) -> str:
    """
    严格基础归一化：去除标点与空白、英文转小写，保留汉字/字母/数字，
    但保留【两个数字之间的小数点 .】（例如胎压 2.3 与 23 相差10倍，小数点不可简单删除；
    句末句号与千分位/电话分隔连字符仍去除）。
    """
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = re.sub(r"(?<=\d)\.(?=\d)", "\u0001", s)
    s = _KEEP_PATTERN.sub("", s)
    return s.replace("\u0001", ".")


def _cn_number_to_arabic(token: str) -> str:
    """把连续中文数字串（含 十/百/千/万，如 一万零八十六、二十六、一百零五）转成阿拉伯数字字符串。"""
    total = 0
    section = 0
    number = 0
    for ch in token:
        if ch in _CN_DIGIT:
            number = _CN_DIGIT[ch]
        elif ch == "万":
            section += number
            total += section * 10000
            section = 0
            number = 0
        elif ch in _CN_UNIT:
            unit = _CN_UNIT[ch]
            if number == 0:
                number = 1
            section += number * unit
            number = 0
    section += number
    total += section
    return str(total)


def _cn_numeric_expr_to_arabic(expr: str) -> str:
    """处理含可选“点”的中文数字表达式（如 三、二十六、三点五）。"""
    if "点" in expr:
        a, b = expr.split("点", 1)
        int_part = _cn_number_to_arabic(a) if a else "0"
        frac_part = "".join(str(_CN_DIGIT[c]) for c in b if c in _CN_DIGIT)
        return f"{int_part}.{frac_part}" if frac_part else int_part
    return _cn_number_to_arabic(expr)


def normalize_digits(normalized_text: str) -> str:
    """
    将文本中的中文数字转为阿拉伯数字（用于参考对比口径）：
    - 保留已有小数点 .；
    - 百分之四十 / 百分之三点五 -> 40 / 3.5（与非中文百分号 40% 去除标点后的形式一致）；
    - 非数字结构的“百分之多少/百分之几”保持原样，不破坏疑问词。
    """
    if not normalized_text:
        return ""
    s = normalized_text
    # 1. 保护非数值疑问短语“百分之多少/百分之几”中的“百分之”
    s = re.sub(r"百分之(?=多少|几)", "\u0003", s)
    digit_chars = "零〇一幺二两三四五六七八九十百千万"
    # 2. 整体替换数值型百分比（在通用整数/小数替换之前，避免“百”被拆开）
    s = re.sub(
        rf"百分之([{digit_chars}]+(?:点[{digit_chars}]+)?)",
        lambda m: _cn_numeric_expr_to_arabic(m.group(1)),
        s,
    )
    # 3. 小数：X点Y -> X.Y
    s = re.sub(
        rf"([{digit_chars}]+)点([{digit_chars}]+)",
        lambda m: _cn_numeric_expr_to_arabic(m.group(1) + "点" + m.group(2)),
        s,
    )
    # 4. 其余整数段（不含“点”）
    s = re.sub(rf"[{digit_chars}]+", lambda m: _cn_number_to_arabic(m.group(0)), s)
    # 5. 还原疑问短语保护符
    return s.replace("\u0003", "百分之")


def to_char_sequence(text: str | None, digit_norm: bool = False) -> List[str]:
    s = normalize_text(text)
    if digit_norm:
        s = normalize_digits(s)
    return list(s)


@lru_cache(maxsize=4096)
def tokenize_words(text: str | None) -> List[str]:
    """jieba 分词，返回非空词列表（用于中文 WER）。"""
    s = normalize_text(text)
    if not s:
        return []
    words = [w.strip() for w in jieba.lcut(s) if w and w.strip()]
    return words


def safe_div(numerator: float, denominator: float) -> float:
    """分母为 0 时返回 0.0（若分子也为 0 表示完全正确；若参考为空而识别非空属于纯插入）。"""
    if denominator == 0:
        return 0.0 if numerator == 0 else 1.0
    return numerator / denominator


def _char_stats(ref_s: str, hyp_s: str) -> tuple[int, int, int, int, float]:
    """对两个已归一字符串计算字符级 (S, D, I, N, CER)，安全处理空串边界。"""
    n = len(ref_s)
    if n == 0 and len(hyp_s) == 0:
        return 0, 0, 0, 0, 0.0
    if n == 0:
        i = len(hyp_s)
        return 0, 0, i, 0, safe_div(i, n)
    if len(hyp_s) == 0:
        return 0, n, 0, n, 1.0
    out = jiwer.process_characters(ref_s, hyp_s)
    s, d, i = int(out.substitutions), int(out.deletions), int(out.insertions)
    return s, d, i, n, safe_div(s + d + i, n)


def compute_pair_metrics(reference: str | None, hypothesis: str | None) -> Dict[str, object]:
    """
    用 JiWER 计算单条样本的 WER、CER、S/D/I 等详细指标。
    提供三套口径，全部基于真实输入计算、互不覆盖：
    1) 严格口径：normalize_text（去标点空白含句末句号、英文小写、保留数字间小数点）
    2) 数字归一参考口径：在 1) 基础上把中文数字/百分比转成阿拉伯数值
    3) 业务等价参考口径 (cer_biz_norm)：在 2) 基础上再做繁体转简体（zhconv），用于剥离简繁书写差异
    """
    ref_s = normalize_text(reference)
    hyp_s = normalize_text(hypothesis) or ""

    cer_s, cer_d, cer_i, cer_n, cer = _char_stats(ref_s, hyp_s)

    ref_dn = normalize_digits(ref_s)
    hyp_dn = normalize_digits(hyp_s)
    cs_dn, cd_dn, ci_dn, cn_dn, cer_dn = _char_stats(ref_dn, hyp_dn)

    ref_biz = normalize_digits(traditional_to_simplified(ref_s))
    hyp_biz = normalize_digits(traditional_to_simplified(hyp_s))
    cs_biz, cd_biz, ci_biz, cn_biz, cer_biz = _char_stats(ref_biz, hyp_biz)

    # 词级 WER（jieba 分词后按空格连接成单句字符串交给 JiWER）
    ref_words = tokenize_words(reference)
    hyp_words = tokenize_words(hypothesis)
    wer_n = len(ref_words)
    if wer_n == 0 and len(hyp_words) == 0:
        wer_s = wer_d = wer_i = 0
        wer = 0.0
    elif wer_n == 0:
        wer_s, wer_d, wer_i = 0, 0, len(hyp_words)
        wer = safe_div(wer_i, wer_n)
    elif len(hyp_words) == 0:
        wer_s, wer_d, wer_i = 0, wer_n, 0
        wer = safe_div(wer_d, wer_n)
    else:
        word_out = jiwer.process_words(" ".join(ref_words), " ".join(hyp_words))
        wer_s, wer_d, wer_i = int(word_out.substitutions), int(word_out.deletions), int(word_out.insertions)
        wer = safe_div(wer_s + wer_d + wer_i, wer_n)

    return {
        "wer": round(wer, 4),
        "cer": round(cer, 4),
        "cer_digit_norm": round(cer_dn, 4),
        "cer_biz_norm": round(cer_biz, 4),
        "cer_substitutions": int(cer_s),
        "cer_deletions": int(cer_d),
        "cer_insertions": int(cer_i),
        "ref_char_count": int(cer_n),
        "cer_substitutions_dn": int(cs_dn),
        "cer_deletions_dn": int(cd_dn),
        "cer_insertions_dn": int(ci_dn),
        "ref_char_count_dn": int(cn_dn),
        "cer_substitutions_biz": int(cs_biz),
        "cer_deletions_biz": int(cd_biz),
        "cer_insertions_biz": int(ci_biz),
        "ref_char_count_biz": int(cn_biz),
        "wer_substitutions": int(wer_s),
        "wer_deletions": int(wer_d),
        "wer_insertions": int(wer_i),
        "ref_word_count": int(wer_n),
        "exact_match": bool(ref_s == hyp_s),
        "exact_match_digit_norm": bool(ref_dn == hyp_dn),
        "exact_match_simp_only": bool(traditional_to_simplified(ref_s) == traditional_to_simplified(hyp_s)),
        "exact_match_biz_norm": bool(ref_biz == hyp_biz),
    }


def describe_char_errors(reference: str | None, hypothesis: str | None, max_items: int = 6) -> str:
    """
    生成人类可读的字符级差异摘要（如 替换[窗→床]；漏识别[度]），辅助人工复核。
    兼容不同版本 jiwer 的 AlignmentChunk 属性（ref_start/ref_end/hyp_start/hyp_end 或 ref/hyp）。
    """
    ref_str = normalize_text(reference)
    hyp_str = normalize_text(hypothesis)
    if not ref_str or not hyp_str:
        if ref_str == hyp_str:
            return ""
        notes = []
        if ref_str and not hyp_str:
            return f"整句漏识别[{ref_str}]"
        if hyp_str and not ref_str:
            return f"整句多识别[{hyp_str}]"
    out = jiwer.process_characters(ref_str, hyp_str)
    ref_tokens = out.references[0] if len(out.references) else []
    hyp_tokens = out.hypotheses[0] if len(out.hypotheses) else []
    notes: List[str] = []
    try:
        chunks = out.alignments[0] if len(out.alignments) else []
        for al in chunks:
            al_type = getattr(al, "type", "")
            if al_type == "equal":
                continue
            if hasattr(al, "ref_start_idx"):
                r0, r1 = al.ref_start_idx, al.ref_end_idx
                h0, h1 = al.hyp_start_idx, al.hyp_end_idx
                ref_seg = "".join(ref_tokens[r0:r1])
                hyp_seg = "".join(hyp_tokens[h0:h1])
            elif hasattr(al, "ref_start"):
                ref_seg = "".join(ref_tokens[al.ref_start:al.ref_end]) if al.ref_start is not None and al.ref_end is not None else ""
                hyp_seg = "".join(hyp_tokens[al.hyp_start:al.hyp_end]) if al.hyp_start is not None and al.hyp_end is not None else ""
            else:
                ref_seg = "".join(str(getattr(al, "reference", ""))) if al_type != "insert" else ""
                hyp_seg = "".join(str(getattr(al, "hypothesis", ""))) if al_type != "delete" else ""
            if al_type == "substitute":
                notes.append(f"替换[{ref_seg}→{hyp_seg}]")
            elif al_type == "delete":
                notes.append(f"漏识别[{ref_seg}]")
            elif al_type == "insert":
                notes.append(f"多识别[{hyp_seg}]")
            if len(notes) >= max_items:
                break
    except Exception:
        return f"替换{out.substitutions}处/漏字{out.deletions}处/多字{out.insertions}处"
    return "；".join(notes) if notes else ""
