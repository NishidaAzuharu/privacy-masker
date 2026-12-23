# privacy-masker

**English** | [日本語](https://github.com/NishidaAzuharu/privacy-masker/blob/main/README.ja.md)

A Python library that detects personally identifiable information (PII) in Japanese text and tokenizes, pseudonymizes or anonymizes it.
Detection (Detector), rules (Policy) and transformation (Operator) are separate, so you can use it to protect LLM inputs,
anonymize training data, or pseudonymize logs and business documents.

The design documents in `docs/` and the changelog are in Japanese.

## Features

- **Choose your detectors**: combine Hugging Face token-classification models, a character-level NER model of your own, regular expressions (phone numbers and Japan-specific identifiers such as My Number, corporate numbers and residence card numbers), and a username (handle) detector.
- **Three kinds of tokens**: numbered within a document (`<PERSON_001>`), keyed HMAC tokens that stay the same across documents (`<PERSON_MFZWK4TB>`), and vault tokens that `restore()` turns back into the original.
- **Replacement with meaningful fake names (Surrogate)**: person names keep their gender tendency and family-name links (the same family name always gets the same fake one). Organizations, facilities, places and addresses become realistic alternatives in the same broad category (a hospital becomes another hospital name, a manufacturer another manufacturer, a city in Tohoku another city in Tohoku). A fake name never contains the distinctive part of the original, and does not collide with words in the document or with the names of publicly known entities. With the vault strategy, fake names can be restored to the original values by exact match.
- **Identifiability-based anonymization**: the `standard` level keeps public figures and publicly known places, facilities and organizations, and anonymizes only what identifies private individuals. The default, `strict`, masks everything.
- **Boundary correction for Japanese**: honorifics and particles that the NER model swallowed are trimmed, and category suffixes and corporate designators that it dropped (〜病院, 株式会社〜) are added back. Correction based on morphological analysis (fugashi / Janome) is also available.
- **Built for operation**: per-type confidence thresholds, allow / deny lists, explanations of each decision (without the original text), column-wise transformation of dicts and DataFrames, batched inference, YAML / JSON configuration, and evaluation on documents with gold labels.
- **Zero-dependency core**: regular expressions, tokenization and Surrogate work without extra packages. Add `[transformers]` for NER, `[crypto]` for reversible encryption, and `[mecab]` or `[janome]` for morphological analysis.

## Installation

```bash
pip install privacy-masker                   # core (no dependencies)
pip install 'privacy-masker[transformers]'   # NER (transformers + torch)
pip install 'privacy-masker[crypto]'         # vault strategy and Encrypt (cryptography)
pip install 'privacy-masker[mecab]'          # fast backend for MorphologicalRefiner (fugashi + IPADIC)
pip install 'privacy-masker[janome]'         # pure-Python backend for the same
```

Requires Python 3.10 or later.

## Quick start

```python
from privacy_masker import PrivacyEngine, Policy
from privacy_masker.detectors import CharHeadNerDetector, HandleDetector, RegexDetector

engine = PrivacyEngine(
    detectors=[
        CharHeadNerDetector(model="az225/privacy-masker-ja-pii-ner-30m"),   # our character-level NER (downloaded from the Hub; see below)
        RegexDetector.default_ja(),   # phone numbers, email, My Number, corporate numbers, etc.
        HandleDetector(),             # @handle, speaker names at line start, user= values → USERNAME (covers what NER misses)
    ],
    policy=Policy.preset("llm_input"),   # everything becomes a <TYPE_001> token
)

result = engine.transform("山田太郎さんは株式会社ABCに勤務しており、東京都新宿区に住んでいる。")
print(result.text)
# <PERSON_001>さんは<ORG_001>に勤務しており、<LOCATION_001>に住んでいる。
```

To try everything locally, run `examples/quickstart.py`. It prints, in order: numbered tokens → meaningful fake names → a vault round trip → the `standard` level → `detect()`. By default it downloads the Hub model above (`az225/privacy-masker-ja-pii-ner-30m`); `--model` accepts a folder or a Hub repository ID.

`engine.detect(text)` returns the detections only. For many documents, use `engine.transform_batch(texts)`: inference is batched, and the results are identical to processing them one by one.

### About the NER model

The library itself does not ship a model. Use one of the following.

- **A Hugging Face token-classification model**: `TransformersNerDetector(model=..., label_map=...)`. Map its labels to `PERSON` / `ORG` / `ADDRESS` / `LOCATION` / `FACILITY`.
- **Our model with a character-level head**: `CharHeadNerDetector(model=<folder or Hugging Face Hub repository ID>)`. It outputs character-level spans that do not depend on Japanese subword boundaries. Given a Hub repository ID (`owner/name`), it downloads and caches only the files needed for inference (pin a version with `revision=`, work offline with `local_files_only=True`). The model we trained from `cl-nagoya/ruri-v3-30m` is available on the Hugging Face Hub as [`az225/privacy-masker-ja-pii-ner-30m`](https://huggingface.co/az225/privacy-masker-ja-pii-ner-30m) (Apache-2.0): `CharHeadNerDetector(model="az225/privacy-masker-ja-pii-ner-30m")`. The model card describes the architecture, training data and evaluation; the evaluation scripts are in `tools/`.

Whichever model you use, we recommend evaluating it on your own documents before adopting it (see [Evaluation](#evaluation-measure-on-your-own-data)).

## How it works

```
text → Detector (NER, regex, handles) → SpanFilter → Refiner (boundary correction) → SpanFilter → Resolver (overlap resolution)
     → Annotator (identifiability, optional) → Policy (an Operator per type) → transformed text
```

- **Refiner**: the default `SpanRefiner` uses character-type rules to trim whitespace, honorifics and particles at the edges, and to take in adjacent category suffixes, corporate designators and address endings. It never changes a span in a way that drops PII. `MorphologicalRefiner` decides by part of speech and aligns spans to morpheme boundaries.
- **SpanFilter** works on NER spans. Before boundary correction, it joins one-character spans that touch or overlap another span (`merge_single_char=True`), then drops isolated single kana (`drop_isolated_kana=True`) and isolated single Latin letters (`drop_isolated_latin=True`).
  Initials such as the `K` in 「K氏」 are also dropped when they are detected as an isolated one-character span.
  After correction, it drops currency codes (`drop_currency_codes=True`) and leaves generic department names and job titles (部長, 課長 and so on) unmasked (`keep_departments=True`), including when they follow an organization or facility name.
  To mask department names and job titles as well, use `PrivacyEngine(..., span_filter=SpanFilter(keep_departments=False))`. To turn off all of these rules, use `span_filter=None` (`span_filter: none` in a configuration file).
- **Resolver**: overlapping detections are resolved by type priority (MY_NUMBER > CREDIT_CARD > EMAIL > PHONE_NUMBER > PERSON > ADDRESS > …), then by score within the same type, then by length. A detection that lies entirely inside a URL or EMAIL (the card number in `?card=4111…`, twelve digits in the local part of an email address) is absorbed into the outer one regardless of priority, so URLs and email addresses are not split (disable with `EntityResolver(container_types=())`).
- **Policy**: assigns an Operator to each type. The presets are `llm_input` / `strict` (numbered tokens), `dataset` (HMAC tokens), and `standard` / `minimal` (publicly known entities are kept).

## Three tokenization strategies

| strategy | Example output | Deterministic | Reversible |
|---|---|---|---|
| `sequential` | `<PERSON_001>` | Within a document (scope) only | No |
| `hmac` | `<PERSON_MFZWK4TB>` | Always the same value for the same key (+ scope) | Relies on the key staying secret; whoever holds the key can match values by exhaustive search |
| `vault` | `<PERSON_…>` (random) | Within a scope only | `engine.restore(text, scope_id=...)` |

## Replacement with meaningful fake names (Surrogate)

```python
from privacy_masker.operators import Surrogate

policy = Policy(rules={
    "PERSON":   Surrogate(kind="person"),    # 山田太郎 → 佐藤健一 (keeps gender tendency; 「山田」 in the signature also becomes 「佐藤」)
    "ORG":      Surrogate(kind="org"),       # 株式会社大和電機 → 株式会社◯◯精機 (also a manufacturer)
    "FACILITY": Surrogate(kind="facility"),  # 大江戸記念病院 → ◯◯中央クリニック
    "LOCATION": Surrogate(kind="location"),  # 奈良市 → another city in Kinki
    "ADDRESS":  Surrogate(kind="address"),   # another realistic address (keeps the 丁目 notation)
})
# Surrogate(kind="auto") picks person / org / facility / location / address from the entity_type
```

**How the category is decided**: by rules on category words. Organizations: medical corporations, school corporations, educational institutions (universities, graduate schools, schools and so on), government offices (ministries, bureaus, assemblies, public committees and so on), media (newspapers, broadcasters, sports teams), political parties, associations (協会, 組合, 連合, 同盟, 協議会, 労組, 労連, 〜の会), departments (〜部, 〜課), transport, manufacturing, IT, finance, retail and construction; anything else is an organization of unknown industry. Facilities: medical, educational, transport, commercial, public, buildings and cultural. Places: countries (a list of country names and abbreviations), prefectures, districts (〜地区, electoral districts), foreign places (katakana place names and foreign cities written in kanji), municipalities, town names and natural features. Whatever the rules cannot decide falls back to the default generator for its type.

For educational institutions, government offices and associations, when the category word at the end matches a closed vocabulary, that word (大学, 省, 市役所, 協会 and so on) is kept and the distinctive part is replaced with an invented name.
When the category word cannot be identified, 大学 is used for education, 省, 庁 or 市役所 for government offices, and 協会 for associations. If no safe candidate is found, the value falls back to a token.

For finance, facilities, districts and the building part of addresses, the following closed vocabularies and fixed formats are also kept, and only the distinctive part is replaced with an invented name.

| Target | Category words and formats that are kept |
|---|---|
| Finance | 銀行, 信用金庫, 信金, 信用組合, 証券／證券, 生命保険, 損害保険, 火災保険, 保険, リース, ファイナンス, カード, キャピタル. Direction prefixes and corporate designators are handled as before |
| Facilities | A closed set of category words across all categories, such as 小学校, 高校, 高等学校, 幼稚園, 駅, 空港, 港, 総合病院, 図書館 and ビル. The founding body of a school (県立, 市立, 私立, 都立, 府立, 道立, 国立, 町立, 村立, 区立) is kept only when the original has it |
| Facility endings | Exactly one of 前; 北口, 南口, 東口, 西口, 中央口, 正面口; 本館, 別館, 新館, 分館; `N階`, `NF`, `地下N階`, `N号館`, `N号棟` |
| Districts | 駅前, 商店街, 地区, 繁華街, 界隈. The core before 駅前 does not include 町 or 丁目 |
| Buildings in addresses | ビル, マンション, ハイツ, コーポ, メゾン, レジデンス, タワー, ハウス and so on, before or after the name, with `N階`, `NF`, `N号室` or no ending. Whether there is a space between the lot number and the building, and between the building and its ending, is also kept |

Numbers are replaced with a different number from 1 to 12. The prefecture and municipality of an address share the place-name mapping described below.
Values that do not fit these vocabularies and formats fall back to the earlier generation within the category. When there is a word that can be kept, candidates are redrawn in the same format, and if no safe candidate is found the value falls back to a token.

**Linked place names (`semantic=True`)**: 1,892 municipalities derived from Japan Post data are loaded lazily and cached. If the data is missing or corrupted, a `ConfigurationError` is raised.
The original prefecture is mapped to another prefecture in the same regional block (Hokkaido maps to Tohoku), and the municipality is chosen within that prefecture. With hmac, prefectures are mapped by rotating the key-ordered prefectures within a block, so no prefecture maps to itself and different prefectures do not share a target (when no document text is given, an overlap between Hokkaido and one Tohoku prefecture is allowed). LOCATION, ADDRESS, `LOCATION_PUBLIC` and so on use the same mapping, and in compound names such as `宮城県仙台市` the prefecture and city are linked.
When the text contains several prefecture names, targets are assigned in keyed rotation order while avoiding the prefectures in the text and those already assigned. If the text has many prefectures from one region and the region runs out, prefectures from another region are used (overlap between Hokkaido and Tohoku is avoided here too). When no text is given, or only one prefecture appears, the hmac output is the same as before. If safe unused candidates also run out when assigning several prefectures, the value falls back to a token.

| Original type | Replacement type (fallback when candidates are short or excluded) |
|---|---|
| City (市) / town (町) | City / town |
| Village (村) | Village (town) |
| Designated city (政令市) | Designated city (city) |
| Ward of a designated city / special ward (特別区) | Ward of a designated city (city) |

For municipalities, hmac sorts both the list of same-type municipalities in the original prefecture and the target candidates by key, and assigns the candidate at the matching rank. Candidates that fail the safety conditions, and those already assigned to earlier ranks, are skipped; fallback types are appended to the end of the candidates. When a prefecture with three designated cities maps to one with a single designated city, the rest become ordinary cities. Designated cities are reserved before ordinary cities, and overlaps between types are also avoided. When candidates run short, overlap with other types is allowed first, then reuse within the same type, so a fully one-to-one mapping is not guaranteed. The result does not depend on the order of appearance in the text.

The full name of a designated-city ward becomes city + ward, and a short form such as 「青葉区」 becomes the ward alone. A special ward becomes the full city + ward of its target (or the city, if it has no wards).
Towns and villages written with their district (郡) keep a district, and those written without it stay without it. The existing behavior of adding a prefecture to addresses that lack one, and `keep="city"`, are unchanged.
When several municipalities share a name, it is first resolved if exactly one candidate's municipality name itself (including the form without the district) appears in the text, then by the prefecture name or the name of the parent designated city. For station-name stems only, if that is still not enough and there is exactly one city, designated city or special ward while the rest are towns and villages, that city or ward is used. For example, 「横浜市の横浜駅」 is linked to 横浜市, and 「横浜駅」 without a clue such as a prefecture also selects 横浜市.
Names that cannot be resolved or are not in the list fall back to ordinary generation. Because candidates may also be excluded by the safety filter, hmac place names are deterministic for the same key, scope, value and text. When the fixed target of a prefecture collides with a prefecture name in the text or a forbidden word, the mapping is not changed and the value falls back to a token. For example, when four of the seven Kanto prefectures appear in the text, they cannot be mapped to four different prefectures while avoiding collisions with the text.

random / vault choose from unused candidates (prefectures in the same block, municipalities of the same original prefecture) by consulting the internal mappings and the ordinary LOCATION mappings in the store. Even if the prefecture mapping has not been saved, it is shared when the target prefecture follows uniquely from a saved city mapping. Saved values that include a prefecture are reused as well. Saved mappings take precedence, so existing duplicates are not corrected, and the value falls back to a token when candidates run out. New assignments depend on call order and the store. A one-to-one mapping is not guaranteed across independent stores, or between cities when Hokkaido and a Tohoku prefecture map to the same prefecture.

A FACILITY made of a municipality name + 役所／役場 (including 市役所, 区役所, 町役場 and 村役場) is built from the type of the replacement municipality. Ward offices use the ward name only.
A name + 駅 (including the fixed endings above) is treated as a station whether it was detected as FACILITY or LOCATION. If the stem is a municipality name, or one without its final 市, 区, 町 or 村, it is linked to the place name; otherwise it becomes an invented station name. 「駅」 and 北口, 西口, 前 and so on are kept, and numbers in fixed endings change by the same rule as for facilities. Stations with the same value share generation and storage across types. However, the token used when hmac runs out of candidates carries the type originally detected.
When the target is a ward of a designated city, the station uses the stem of the parent city. For example, if the city mapping is 仙台市→川崎市, then 仙台市役所→川崎市役所, 仙台駅→川崎駅 and 仙台駅前→川崎駅前.
Station names whose stem would be a single character, or whose candidates cannot be narrowed down because of shared names, are not covered. Stations that do not match a municipality name, such as 新大久保駅, and universities, hospitals, post offices, schools and so on continue to get invented names as before.
Only the offices, stations and 駅前 areas on this linked path may take real names, to stay consistent with the place names, and they are not filtered by the public-knowledge data or the bundled deny list. The collision checks against the original value, its distinctive part and the text, and your own `denylist=`, still apply.
random / vault share the internal mappings through the store. Internal mappings carry no restore value, and only the strings actually substituted can be restored, so internal mappings are not counted in the numbers of transformed or restored items.
When different original strings would get the same fake name and their restore targets would collide, the later string falls back to a token.

Organizations whose industry cannot be determined (default category `service`) use an invented core that combines 24 first halves with 12 second halves drawn from nature, weather, time and color.
After excluding collisions with Wikipedia headwords, common words and so on, 258 kanji cores and 253 katakana cores are available. Educational institutions, government offices and associations use these cores as well.
A `service` organization without a corporate designator always gets one of 8 company-like endings such as グループ or ホールディングス (2,064 kanji and 2,024 katakana combinations).
With a corporate designator, one of 9 endings including none is chosen (2,322 kanji and 2,277 katakana combinations with the designator and its position fixed). The kind and position of the designator, and three-letter Latin abbreviations, work as before.
Even with the same key, input and scope, the hmac output differs from 0.13.0 for organizations of unknown industry, government offices, associations, and organizations whose classification changed under the new rules. Mappings already saved in a vault are reused as they are.
From 0.15.0, even with the same key, input and scope, fake names differ from 0.14.0 for financial institutions, facilities, districts and addresses with buildings, and for place names, addresses, and offices and stations named after a municipality.
Other categories and the output of `semantic=False` are unchanged (`證券` and `信用組合` are classified as finance). Mappings already saved in a vault do not change.

**Safety**: a fake name depends on the original value only through its category and surface features (character type, corporate designator, closed category words, address granularity, regional block and so on), the lookup of its prefecture and notation in the municipality list, and a seed from a keyed HMAC. Only candidates that meet all of the following conditions are used.

- It is not the same as the original value. It does not contain the original family or given name, the core word of the organization or facility, the municipality or town name of the address, the distinctive part of a building that could be parsed, or the stem of the place name. Country names contained in the original, and the standard name of the same country for an abbreviation (米国 → アメリカ), are not used either.
- It is not a word that already appears in the document being transformed (this prevents it from merging with a real name that detection missed).
- Invented names are not in the bundled deny list (generated candidates that collide with Wikipedia headwords) or in the public-knowledge data passed at run time with `knowledge=`. Real place names and the linked offices, stations and 駅前 areas above are not checked against public knowledge. Your own `denylist=` applies to everything.

When candidates run out, the value falls back to a `<TYPE_xxxxxxxx>` token. **There is no path that returns the original value as is.**
We did not adopt the approach of choosing a candidate close to the embedding of the original value, because an attacker with the same model and candidate set could reproduce the mapping.

**Round trip**: `Surrogate(kind=..., strategy="vault")` and `engine.restore()` turn fake names back into the original values. This is for giving an LLM a document with fake names and then restoring the names in its response.

```python
policy = Policy(rules={"PERSON": Surrogate(kind="person", strategy="vault")}, ...)
result = engine.transform(text, scope_id="case_1")          # replace with fake names
back = engine.restore(llm_response, scope_id="case_1")       # fake names → original values (exact match only)
```

Restoration is by exact string match and does not consider context or coreference. If the LLM response happens to contain the same name for another reason, that occurrence is also replaced with the original value.
With `semantic=False`, you get the older generation that ignores categories (fake names that match the type, preserved surface features, and family-name links).

## Identifiability-based anonymization (strict / standard / minimal)

The default, `strict`, anonymizes every detected entity, so 「安倍元総理」 turns into another person's name and 「東京都庁」 into a fictitious company name.
`standard` **anonymizes only what identifies private individuals, and keeps public figures and publicly known places, facilities and organizations as they are**.

```python
from privacy_masker import IdentifiabilityAnnotator, MorphologicalRefiner, PrivacyEngine, Policy, PublicKnowledge
from privacy_masker.detectors import CharHeadNerDetector, RegexDetector
from privacy_masker.operators import Surrogate

ner = CharHeadNerDetector(model="az225/privacy-masker-ja-pii-ner-30m")
KEY = b"replace-with-your-own-secret-key"      # key that makes Surrogate deterministic (load it from an environment variable or similar in production)

knowledge = PublicKnowledge.load()                          # bundled public-knowledge data (headwords of Japanese Wikipedia)
policy = Policy.preset("standard")                           # *_PUBLIC → Keep, everything else is tokenized
policy.rules.update({
    "PERSON":  Surrogate(kind="person", key=KEY),
    "ADDRESS": Surrogate(kind="address", key=KEY, keep="city"),   # keep the municipality, replace the rest
})
engine = PrivacyEngine(
    detectors=[ner, RegexDetector.default_ja()], refiner=MorphologicalRefiner(), policy=policy,
    annotators=[IdentifiabilityAnnotator(level="standard", knowledge=knowledge)],
)
engine.transform("安倍元総理は奈良市で演説し、田中さんは新宿駅で待った。").text
# → 安倍元総理, 奈良市 and 新宿駅 stay as they are; only 田中 becomes a fake family name
```

The public-knowledge data is bundled with the package (about 22 MB). `PublicKnowledge.load()` looks for an explicit `path`, then the environment variable `PRIVACY_MASKER_KNOWLEDGE`, then the bundled data.
To use the bundled data regardless of the environment variable, call `PublicKnowledge.packaged()`. The bundled data is read once per process, and the same instance is returned.
To build one from your own vocabulary, use `tools/build_knowledge.py --src PATH --out PATH` or `PublicKnowledge.from_iterable()`.
In a configuration file, `knowledge: bundled` selects the bundled data. With `knowledge=None` on the annotator, or when `knowledge` is omitted from the configuration, no public-knowledge data is used, as before.

- A person is treated as a public figure only when a public-office title (総理, 大臣, 知事, 議員 and so on) is adjacent, or when the full name matches the public-knowledge data. A company title or a family name alone is not enough.
- Publicly known places, facilities and organizations are kept only when they match a Wikipedia headword and are not attributed to a private individual (the station in 「田中さんの最寄りは◯◯駅」 is anonymized).
- **Something is kept only when there is positive evidence.** If the Policy has no rule for `*_PUBLIC`, it is masked as usual.
- Known limitations: with `standard`, a private individual who shares a full name with a famous person may be kept. In a sentence where appearing together with a public figure is itself a clue, the private name is anonymized but the context can still narrow down who it is. If that is not acceptable, use `strict`.

For `standard`, you can add an optional **context-based check** so that private individuals who share a name with a public figure are not kept.
Even when a person name matches the public-knowledge data, the match is cancelled if the role head's public probability is below the threshold.
The head alone never makes a person public, and it does not apply to decisions based on a public-office title. The match is also cancelled when there is no vector or no decision can be made,
and the person is then treated as private when deciding whether nearby facilities, places and so on belong to them. The behavior of `strict` / `minimal` does not change.
This check is **off by default** and is active only when you pass `person_role` to the annotator.

The table shows results for the head in the distributed model (default threshold 0.8), run through the same sequence as the library from detection to decision. The numbers are person names kept as public figures.

| Documents | Person names | Rules only | With the head |
|---|---|---|---|
| Names in documents about private individuals, replaced with ordinary full names that match a headword | 152 | 152 | 1 |
| Names in documents about private individuals, replaced with names of famous people | 152 | 152 | 4 |
| Person names in news text (public figures) | 62 | 41 | 36 |

On synthetic sentences built from templates and names not used in training, at threshold 0.8, 0.40% of mentions of private individuals were judged to be public figures, and 87.0% of mentions of public figures were kept.
The documents above were also used for checks during development and the counts are small, so treat these numbers as a rough guide. In short sentences or mentions with little context, a public figure may be masked, and a private individual with the same name as a famous person may be kept.

```python
ner = CharHeadNerDetector(model="model-dir", person_role_head=True)
annotator = IdentifiabilityAnnotator(
    level="standard", knowledge=knowledge,
    person_role=ner.person_role_head,
    # person_role_threshold=0.8,  # defaults to the head's own threshold
)
```

The threshold is taken from `person_role_threshold`, then `person_role.threshold`, and must be a number in [0, 1].
A probability exactly equal to the threshold remains a candidate to keep. If a head is given but no threshold can be obtained, a `ConfigurationError` is raised.
`span_vectors=True` (the default) is required. When used together with a classification head, the detector also selects the context vectors it needs.
The model folder or Hub model must contain `person_role_head.json` and `person_role_head.safetensors`;
older model versions without the head cannot use this feature. The detector's `person_role_head="auto"` (the default) loads the head if the JSON file exists,
`True` requires it, and `False` does not load it. With `True`, a missing file raises `FileNotFoundError`.
Even when the head is loaded automatically, the check stays off unless you pass it to the annotator.
If the head is in a separate folder, load it directly with `PersonRoleHead.load(model_dir, head_dir=None)`.

In a configuration file, set `person_role_head: true` on the `char_head` detector and
`person_role: detector` on the `identifiability` annotator. `person_role_threshold` overrides the threshold.
If there is no head to refer to, or there are several and one cannot be chosen, a `ConfigurationError` is raised.
The evaluation tool `tools/eval_identifiability.py standard model-dir --person-role-head` compares the number of names kept with that of the rules alone.
`--person-role-threshold` overrides the threshold; when the head option is omitted, or with `--no-person-role-head`, only the rules are used. It does not output any text or entity strings.

## Supported types

- **Regular expressions** `RegexDetector.default_ja()`: EMAIL, PHONE_NUMBER (full-width, international and space-separated numbers), POSTAL_CODE, CREDIT_CARD (leading digits of major brands + Luhn), IP_ADDRESS (IPv4 / IPv6), MAC_ADDRESS, URL, MY_NUMBER (check digit), CORPORATE_NUMBER, PASSPORT, RESIDENCE_CARD, and DRIVERS_LICENSE, PENSION_NUMBER and BANK_ACCOUNT, which require a context word. `default_ja(dates=True)` also detects DATE and AGE. Full-width input is matched after a length-preserving conversion to half-width, so forms such as `０４８－２２２－７８１５` are detected as they are.
- **Scores for number types**: CREDIT_CARD, MY_NUMBER and CORPORATE_NUMBER score 0.5 when only the check digit matches, and 1.0 when a context word (カード, クレジット / マイナンバー, 個人番号 / 法人番号, 登録番号, `T` …) appears within 30 characters on either side. By default (threshold 0), matches with either score are masked. Raising the threshold, for example `score_threshold={"MY_NUMBER": 0.6, "CREDIT_CARD": 0.6}`, removes digit strings such as slip numbers that match the check digit by chance. Digit strings directly attached to letters, `_`, `/` or a decimal point (`ID_4111…`, URL paths, `0.4111…`) are not treated as these numbers.
- **NER**: PERSON / ADDRESS / ORG / FACILITY / LOCATION.
- **Handles** `HandleDetector`: USERNAME. It uses rules to pick up only forms that are clearly handles: `@yuki_t`, speaker names at the start of a line (`yuki_t: …`, `[09:12] yuki_t: …`), and values of keys such as `user=yuki_t`. It does not pick up a handle written directly in a sentence (「担当 yuki_t」), so use it together with NER. When NER also detects the same place, it is treated as PERSON.
- Add your own types with, for example, `RegexPattern("PROJECT", re.compile(r"PJ-\d{4}"), score=0.6, context=("案件",))`. Context words are normalized with NFKC, lowercased, and compared with the 30 characters on either side (`context_window`). Words made only of letters and digits (`T`, `tel`) match only as whole words with no letters or digits next to them (Japanese words match as substrings).

## Options per call

```python
engine.transform(
    text,
    entities=["PERSON", "ADDRESS"],                   # choose targets by detected type
    score_threshold={"DEFAULT": 0.7, "PERSON": 0.5},  # confidence threshold per type
    allow_list=["株式会社アオバ"],                     # always kept even if detected (allow_list_match="regex" is also available)
    deny_list={"ハヤブサ計画": "PROJECT"},             # always masked → passed to the Policy as the given type
    explain=True,                                     # attach the decision history to each entity
)
result.entities[0].explanation
# 'detector=transformers_ner(0.98); refined 18-22→18-20; annotator PERSON→PERSON_PUBLIC; operator=keep'
```

The `explain` string contains only detector names, scores, positions and types, and none of the original characters. Passing the same arguments to `PrivacyEngine(...)` sets the defaults.
Adding `ContextEnhancer()` raises the score when a cue word for the type (氏名, 住所, 電話 …) appears near the span. Combined with `score_threshold`, it lets you drop only low-score detections that have no supporting context. Cue words are matched by the same rules as the context words of `RegexPattern`.

## Operators

| Operator | Output | Reversible | Deterministic |
|---|---|---|---|
| `Tokenize(strategy="sequential" / "hmac" / "vault")` | `<PERSON_001>` / `<PERSON_MFZWK4TB>` / random token | `restore()` for vault only | Depends on the strategy |
| `Surrogate(kind=...)` | Realistic alternative name (meaning preserved, family names linked) | `restore()` with vault | Always the same for the same key (+ scope) |
| `Hash(algorithm, salt, length)` | Hexadecimal digest | No | Always the same |
| `Encrypt(key)` | Fernet ciphertext | `decrypt_text(text, key)` | Different every time |
| `Mask(char, keep_prefix, keep_suffix)` | `03-****-5678` | No | — |
| `Replace(text)` / `Redact()` / `Keep()` | Fixed string / removed / unchanged | — | — |
| `Custom(fn)` | Return value of `fn(value, entity)` | Depends on fn | Depends on fn |
| `DateShift(days= / max_days=)` | Shifts dates by a fixed number of days (order and intervals are kept) | No | Always the same for the same key |
| `Bucketize(size)` | Generalizes numbers into ranges (34歳 → 30-39歳) | No | — |
| `FormatPreserving(key)` | Pseudonym with the same length and character types (03-1234-5678 → 07-9302-4416) | No | Always the same for the same key |

## Structured data

```python
from privacy_masker.structured import transform_records, transform_dataframe
rows = transform_records(engine, records)   # list[dict] → list[dict] (only string fields are transformed)
df2  = transform_dataframe(engine, df)      # pandas DataFrame → new DataFrame
```

`column_types="auto"` (the default) runs detection on a sample of each column, and when almost all values match a single type (a name column or an address column), the whole column is treated as that type. The column stays protected even if NER misses some short values. You can also specify types explicitly with `column_types={"name": "PERSON"}`.

## Building an engine from a configuration file

```python
from privacy_masker.config import load_engine
engine = load_engine("privacy_masker.yaml")   # .yaml requires PyYAML; .json also works. See the docstring of privacy_masker/config.py for the format
```

You can declare detectors (including character-head models on the Hub with `char_head`), the Refiner, Enhancer and Annotator, the Policy (preset + rules), call options, and the names of the environment variables that hold keys.

## Evaluation: measure on your own data

Accuracy varies widely with the kind of document and writing style. Evaluate on your own documents before adopting the library. Gold documents are JSONL with one document per line, containing `text`, `entities` (`[start, end, label]` in character offsets) and optionally `neutral` (ranges that are not scored).

```python
from privacy_masker.evaluation import evaluate, load_jsonl
report = evaluate(load_jsonl("gold.jsonl"), engine)
print(report.to_markdown())        # character coverage / danger (under 50% covered) / complete misses / leaks of 1+ characters / over-masked characters
report.by_label["PERSON"].danger   # per label. The list of leaks has positions only, not the original text
```

Look first at **complete misses** and **danger** for PERSON / ADDRESS (information leaks), then at **over-masked characters** (too much is removed). Span F1 cannot tell a boundary shift from a leak, so use it only as a secondary measure.

For reference, here are the results of our character-level model (`ruri-v3-30m` family, with regular expressions, handles, SpanFilter and Refiner). None of these documents were used for training. "Danger" is the number of gold entities less than 50% covered, and "complete misses" the number with zero coverage, regardless of type. Generic department names are out of scope by policy, so they are excluded from the gold labels.

| Evaluation set | Danger | Complete misses | Over-masked characters |
|---|---|---|---|
| Fixed OOD (327 documents in 11 genres, including forms, chats and emails) | 13 | 13 | 183 |
| UD Japanese GSD test (543 documents) | 16 | 15 | 84 |
| OpenPII Japanese (1,000 documents) | 8 | 5 | — |

In addition, the final decision on a model is made on a blind set that is never consulted during development. Misses are not zero, so plan for human review alongside the library.

## Performance

NER accounts for almost all of the processing time (Apple Silicon, documents of 337 characters on average, `transform_batch`).

| Setup | CPU | MPS |
|---|---|---|
| 30m model + regex + SpanRefiner | 13.8 ms/doc | 7.5 ms/doc |
| Same + fugashi (`[mecab]`) | 14.2 ms/doc | 7.7 ms/doc |
| Same + Janome (`[janome]`) | 19.1 ms/doc | 12.4 ms/doc |
| Regex + handles only | 0.5 ms/doc | — |

- `CharHeadNerDetector` runs on `cpu` by default. Specify `device="mps"` on Apple Silicon or `"cuda"` on NVIDIA. If you omit `device` for `TransformersNerDetector`, transformers picks CUDA → MPS → CPU in that order. The default precision is float32; bf16 / fp16 is not faster on MPS or CPU.
- If you need morphological analysis, we recommend `[mecab]` (fugashi). Janome is pure Python and adds about 5 ms/doc.
- For the detector's `batch_size`, 8 to 16 on CPU and 32 or more on GPU is a good starting point.
- `CharHeadNerDetector(device="cuda", dtype="float16")` runs the forward pass in half precision (the weights and the head's softmax stay in fp32). The default `dtype` is `None` (fp32). Half precision is not faster on MPS / CPU.

Notebook for measuring on a Colab T4: [examples/colab_t4_benchmark.ipynb](https://github.com/NishidaAzuharu/privacy-masker/blob/main/examples/colab_t4_benchmark.ipynb)

## Caveats (threat model)

- The `hmac` strategy is **pseudonymization that relies on the key staying secret**. Whoever holds the key can recover low-entropy values such as phone numbers by exhaustive search. It does not guarantee compliance with the standards for anonymously processed information (匿名加工情報) under Japan's Act on the Protection of Personal Information.
- The mapping table (Store), secret_key, HMAC keys and Fernet keys are information that can lead to restoration, and need to be covered by your security controls.
- NER and regular expressions can miss things. Check beforehand with `detect()` and combine the library with human review.
- Surrogate uses deny lists to keep fake names from coinciding with real people and organizations, but does not guarantee that the lists are exhaustive.

## Development

```bash
pip install -e '.[transformers,crypto,janome,dev]'
PYTHONPATH=. python -m pytest -q
```

Design documents (in Japanese) are in `docs/`: architecture `docs/superpowers/specs/2026-08-08-privacy-masker-design.md`, identifiability-based anonymization `docs/design_identifiability.md`, and meaning-preserving replacement `docs/superpowers/specs/2026-09-24-semantic-surrogate-design.md`. The changelog is `CHANGELOG.md`.

## License

MIT License

The bundled public-knowledge data `privacy_masker/data/public_knowledge_ja.pmk` consists of 64-bit hashes of the headwords of Japanese Wikipedia (ns0, from the dump obtained on 2026-09-02, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) and does not contain the headword strings. Its origin, counts and hashes are recorded in `public_knowledge_ja.manifest.json` in the same folder.

The bundled `privacy_masker/data/surrogate_denylist.pmk` (a deny list that keeps fake names from colliding with the names of publicly known entities) consists of 64-bit hashes of the generated candidates that collide with headwords of Japanese Wikipedia (ns0, from the dump obtained on 2026-09-02, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)) and does not contain the headword text.

The bundled `privacy_masker/data/ja_municipalities.tsv` contains 1,892 prefecture–municipality pairs extracted without duplicates from [Japan Post's postal code data (UTF-8)](https://www.post.japanpost.jp/service/search/zipcode/download/utf/zip/utf_ken_all.zip) (obtained on 2026-09-22).
Japan Post does not claim copyright over its postal code data. The date obtained, source URL, and sha256 of the original zip and the TSV are recorded in `ja_municipalities.manifest.json`.
To regenerate it, run `tools/build_municipalities.py --src input.csv --acquired-date YYYY-MM-DD --source-sha256 SHA256`. By default it reads columns 7 and 8 of the official CSV, without a header. For an already extracted CSV, specify `--pref-column 1 --city-column 2 --header`.
