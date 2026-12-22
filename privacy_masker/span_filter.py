"""NER の検出スパンを、境界補正の前後に規則で絞り込む。"""
from __future__ import annotations

import dataclasses
import re
import unicodedata
from typing import Callable, Iterable

from .entity_types import _NER_TYPES
from .exceptions import ConfigurationError
from .refiner_affix import DEFAULT_LEGAL_SUFFIX_PATTERNS, DEFAULT_PREFIXES
from .types import Entity

_DEPARTMENT_TYPES = frozenset(("ORG", "FACILITY"))
_KANA_RE = re.compile(r"[ぁ-ゖゝ-ゟァ-ヺー-ヿㇰ-ㇿｦ-ﾝ]")
_DIGIT_RE = re.compile(r"[0-9０-９]")

_DEPARTMENT_FUNCTIONS = frozenset("""
    営業 総務 人事 経理 財務 会計 法務 広報 宣伝 企画 経営企画 事業企画 総合企画 商品企画
    開発 研究開発 企画開発 新規事業開発 技術 製造 生産 生産管理 品質保証 品質管理 購買 調達 資材 物流 国際物流
    情報システム システム システム管理 情報セキュリティ 管理 業務 業務管理 監査 内部監査 経営管理 秘書
    販売 販売促進 マーケティング カスタマーサポート カスタマーサクセス カスタマーサービス お客様相談 顧客サービス
    設計 施工 工事 工事管理 保守 運用 運用監視 運営 安全管理 環境 知的財産 人材開発 人事教育 教育 教育推進
    研修 研修推進 海外事業 国際事業 国際営業 建設事業 新規事業 事業推進 債権管理 リスク管理 審査 本部審査
    契約 契約サービス 編集 制作 プロダクト CX IR DX推進 看護 薬剤 栄養管理 健康管理 地域連携 施設管理
    施設維持 商業施設運営 賃貸仲介 加盟店支援 財政 行政 交通 予防 資料 教務 進路指導 市民相談 市民協働
    法務相談 土木整備 環境衛生 上下水道 給付金審査 技術サポート 開設準備 国際交流支援 総務運営 民事 刑事 都市計画
""".split())
_DEPARTMENT_ORDINAL = r"第[0-9０-９〇零一二三四五六七八九十百千万億兆壱弐参肆伍陸漆捌玖拾佰仟萬]+"
_DEPARTMENT_RE = re.compile(
    rf"(?:{_DEPARTMENT_ORDINAL}|国際|海外|国内)?"
    rf"(?:{'|'.join(sorted(_DEPARTMENT_FUNCTIONS))})"
    rf"(?:統括|推進|管理|企画|事業|本)?(?:(?:本部)?{_DEPARTMENT_ORDINAL})?"
    r"(?:部|課|室|係|グループ|チーム|本部|統括部|事業部)長?\Z"
)
_LEGAL_FORMS = frozenset(
    prefix for prefix in DEFAULT_PREFIXES if prefix.endswith(("法人", "法人社団", "法人財団", "会社"))
)
_LEGAL_FORM_RE = re.compile(
    r"(?:[（(][株有合][）)]|[㈱㈲㈴]|" + "|".join(DEFAULT_LEGAL_SUFFIX_PATTERNS) + ")"
)

# ISO 4217 の現行コード（資金・貴金属等も含む）と、通貨表記に使われる CNH / RMB。
_CURRENCY_CODES = frozenset("""
    AED AFN ALL AMD AOA ARS AUD AWG AZN BAM BBD BDT BHD BIF BMD BND BOB BOV BRL BSD BTN BWP BYN BZD
    CAD CDF CHE CHF CHW CLF CLP CNH CNY COP COU CRC CUP CVE CZK DJF DKK DOP DZD EGP ERN ETB EUR
    FJD FKP GBP GEL GHS GIP GMD GNF GTQ GYD HKD HNL HTG HUF IDR ILS INR IQD IRR ISK
    JMD JOD JPY KES KGS KHR KMF KPW KRW KWD KYD KZT LAK LBP LKR LRD LSL LYD
    MAD MDL MGA MKD MMK MNT MOP MRU MUR MVR MWK MXN MXV MYR MZN NAD NGN NIO NOK NPR NZD
    OMR PAB PEN PGK PHP PKR PLN PYG QAR RMB RON RSD RUB RWF SAR SBD SCR SDG SEK SGD SHP SLE SOS
    SRD SSP STN SVC SYP SZL THB TJS TMT TND TOP TRY TTD TWD TZS UAH UGX USD USN UYI UYU UYW UZS
    VED VES VND VUV WST XAD XAF XAG XAU XBA XBB XBC XBD XCD XCG XDR XOF XPD XPF XPT XSU XTS XUA
    XXX YER ZAR ZMW ZWG
""".split())
_AMBIGUOUS_CURRENCY_CODES = frozenset("AMD NIO PHP ALL TOP CUP PEN SOS MAD TRY BOB GEL".split())
_CURRENCY_TOKEN_RE = re.compile(r"(?<![A-Za-z])[A-Z]{3}(?![A-Za-z])")


def _merge_single_chars(ents: list[Entity]) -> list[Entity]:
    """元のスパン間で、1 字を含む接触・重複の連鎖をまとめる。"""
    indices = sorted(
        (i for i, ent in enumerate(ents) if ent.entity_type in _NER_TYPES),
        key=lambda i: ents[i].start,
    )
    parents = {i: i for i in indices}

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    active: list[int] = []
    for i in indices:
        ent = ents[i]
        active = [j for j in active if ents[j].end >= ent.start]
        for j in active:
            other = ents[j]
            if ent.end - ent.start == 1 or other.end - other.start == 1:
                parents[root(i)] = root(j)
        active.append(i)

    groups: dict[int, list[int]] = {}
    for i in indices:
        groups.setdefault(root(i), []).append(i)

    replacements = {}
    absorbed = set()
    for group in groups.values():
        if len(group) == 1:
            continue
        members = [ents[i] for i in group]
        lengths = [e.end - e.start for e in members]
        # 開始位置順なので、同じ長さなら左のスパンの型・付随情報を使う。
        longest = max(members, key=lambda e: e.end - e.start)
        first = min(group)
        replacements[first] = dataclasses.replace(
            longest,
            start=members[0].start,
            end=max(e.end for e in members),
            score=sum(e.score * length for e, length in zip(members, lengths)) / sum(lengths),
        )
        absorbed.update(group)
        absorbed.remove(first)
    return [replacements.get(i, ent) for i, ent in enumerate(ents) if i not in absorbed]


def _is_kana(ch: str) -> bool:
    return bool(_KANA_RE.fullmatch(ch)) or unicodedata.name(ch, "").startswith(
        ("HIRAGANA LETTER ", "KATAKANA LETTER ", "HENTAIGANA LETTER "),
    )


def _is_latin(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L") and "LATIN" in unicodedata.name(ch, "")


def _drop_isolated_single_chars(
    text: str, ents: list[Entity], should_drop: Callable[[str], bool],
) -> list[Entity]:
    """前後の NER スパンから離れた 1 字のうち、条件に合うものを除外する。"""
    indices = sorted(
        (i for i, ent in enumerate(ents) if ent.entity_type in _NER_TYPES),
        key=lambda i: ents[i].start,
    )
    dropped = set()
    previous_end = -1
    for pos, i in enumerate(indices):
        ent = ents[i]
        next_start = ents[indices[pos + 1]].start if pos + 1 < len(indices) else len(text) + 1
        if (ent.end - ent.start == 1 and previous_end < ent.start and ent.end < next_start
                and should_drop(text[ent.start])):
            dropped.add(i)
        previous_end = max(previous_end, ent.end)
    return [ent for i, ent in enumerate(ents) if i not in dropped]


def _currency_context(text: str, start: int, end: int, code: str) -> bool:
    left, right = start, end
    while left > 0 and text[left - 1].isspace():
        left -= 1
    while right < len(text) and text[right].isspace():
        right += 1
    if (left > 0 and text[left - 1] in "/=＝") or text.startswith(("/", "=", "＝", "建", "換算", "相当"), right):
        return True

    for side in (range(left - 1, -1, -1), range(right, len(text))):
        count = 0
        for pos in side:
            ch = text[pos]
            if ch.isspace():
                continue
            if _DIGIT_RE.fullmatch(ch):
                return True
            count += 1
            if count == 3:
                break

    # 窓の端でもコード全体の英字境界を調べる。
    for low, high in ((max(0, start - 6), start), (end, end + 6)):
        for match in _CURRENCY_TOKEN_RE.finditer(text, low, high + 1):
            if match.end() <= high and match[0] != code and match[0] in _CURRENCY_CODES:
                return True
    return False


def _is_currency_code(text: str, ent: Entity) -> bool:
    surface = text[ent.start:ent.end]
    code = surface.strip()
    if code not in _CURRENCY_CODES:
        return False
    if code not in _AMBIGUOUS_CURRENCY_CODES:
        return True
    start = ent.start + len(surface) - len(surface.lstrip())
    return _currency_context(text, start, start + len(code), code)


def _trim_department(text: str, ent: Entity) -> Entity | None:
    surface = text[ent.start:ent.end].rstrip()
    match = _DEPARTMENT_RE.search(surface)
    if match is None:
        return ent
    end = match.start()
    while end and (surface[end - 1].isspace() or surface[end - 1] in "の・･"):
        end -= 1
    name = surface[:end].strip()
    if not name:
        return None
    if name in _LEGAL_FORMS or _LEGAL_FORM_RE.fullmatch(name):
        return ent
    return dataclasses.replace(ent, start=ent.start + end - len(name), end=ent.start + end)


class SpanFilter:
    """NER スパンの連結と、孤立したかな・英字 1 字、通貨コード、部署名の除外。"""

    def __init__(
        self,
        keep_departments: bool = True,
        drop_isolated_kana: bool = True,
        merge_single_char: bool = True,
        drop_currency_codes: bool = True,
        drop_isolated_latin: bool = True,
    ) -> None:
        options = {
            "keep_departments": keep_departments,
            "drop_isolated_kana": drop_isolated_kana,
            "merge_single_char": merge_single_char,
            "drop_currency_codes": drop_currency_codes,
            "drop_isolated_latin": drop_isolated_latin,
        }
        for name, value in options.items():
            if not isinstance(value, bool):
                raise ConfigurationError(f"span_filter.{name} must be a boolean")
        self.keep_departments = keep_departments
        self.drop_isolated_kana = drop_isolated_kana
        self.merge_single_char = merge_single_char
        self.drop_currency_codes = drop_currency_codes
        self.drop_isolated_latin = drop_isolated_latin

    def before_refine(self, text: str, ents: Iterable[Entity]) -> list[Entity]:
        """1 字を含む NER スパンをつなぎ、孤立したかな・英字 1 字を除外する。"""
        result = list(ents)
        if not any(ent.end - ent.start == 1 and ent.entity_type in _NER_TYPES for ent in result):
            return result
        if self.merge_single_char:
            result = _merge_single_chars(result)
        if self.drop_isolated_kana or self.drop_isolated_latin:
            result = _drop_isolated_single_chars(
                text,
                result,
                lambda ch: (self.drop_isolated_kana and _is_kana(ch))
                or (self.drop_isolated_latin and _is_latin(ch)),
            )
        return result

    def after_refine(self, text: str, ents: Iterable[Entity]) -> list[Entity]:
        """通貨コードを除外し、部署名をスパンから除く。"""
        result: list[Entity] = []
        for ent in ents:
            if self.drop_currency_codes and ent.entity_type in _NER_TYPES and _is_currency_code(text, ent):
                continue
            if self.keep_departments and ent.entity_type in _DEPARTMENT_TYPES:
                trimmed = _trim_department(text, ent)
                if trimmed is None:
                    continue
                ent = trimmed
            result.append(ent)
        return result
