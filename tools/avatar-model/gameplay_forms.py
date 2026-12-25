"""Mechanics-grounded `gameplay_form_id` resolution for FGO playable servants.

Combines:
1. Curated multi-form definitions verified against Chaldea master data and
   FGAA `chaldea_data.rs::build_combat_forms` (18 multi-form servants / 37 forms).
2. Automatic detection of newly released future servants whose Chaldea master
   record exhibits genuine ascension-dependent gameplay switches (distinct skill
   or NP sets by priority/ascension, or `ascensionAdd.attribute` change across
   ascensions 1-2 vs 3-4) so GitHub Actions automatically handles new multi-form
   servants without requiring manual allowlist updates.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


# Curated icon-to-form mapping for known gameplay-distinct multi-form servants.
# Each entry maps `entity_id -> {form_key: [icon_ids...]}` plus metadata.
CURATED_MULTIFORM_SPECS: List[Dict[str, Any]] = [
    # === Category A: Hard Kit / Skill / NP / Rarity / Cost Form Switches ===
    {
        "entity_id": "svt_800100",
        "name": "マシュ・キリエライト",
        "category": "hard_kit_switch",
        "forms": {
            "base": [
                "svt_800100_asc1", "svt_800100_asc2", "svt_800100_asc3", "svt_800100_asc4",
                "svt_800100_cos800130", "svt_800100_cos800160", "svt_800100_cos800170",
            ],
            "ortinax": ["svt_800100_cos800140", "svt_800100_cos800150", "svt_800100_cos800151"],
            "paladin": ["svt_800100_cos800190", "svt_800100_cos800200", "svt_800100_cos800210"],
        },
        "default_costume_form": "base",
    },
    {
        "entity_id": "svt_304800",
        "name": "メリュジーヌ",
        "category": "hard_kit_switch",
        "forms": {
            "st": [
                "svt_304800_asc1", "svt_304800_asc2",
                "svt_304800_cos304830", "svt_304800_cos304840",
            ],
            "aoe": ["svt_304800_asc3", "svt_304800_asc4", "svt_304800_cos304850"],
        },
        "default_costume_form": "st",
    },
    {
        "entity_id": "svt_205000",
        "name": "プトレマイオス",
        "category": "hard_kit_switch",
        "forms": {
            "young_st": ["svt_205000_asc1", "svt_205000_asc2"],
            "elder_aoe": ["svt_205000_asc3", "svt_205000_asc4"],
        },
        "default_costume_form": "young_st",
    },
    {
        "entity_id": "svt_4000100",
        "name": "Ｕ－オルガマリー",
        "category": "hard_kit_switch",
        "forms": {
            "president": ["svt_4000100_asc1", "svt_4000100_asc2", "svt_4000100_cos4000130"],
            "animusphere": ["svt_4000100_asc3", "svt_4000100_asc4"],
        },
        "default_costume_form": "president",
    },
    # === Category B: Ascension-Dependent Attribute / Alignment / Combat-Critical Trait Switches ===
    {
        "entity_id": "svt_505500",
        "name": "久遠寺有珠",
        "category": "attribute_and_trait_switch",
        "forms": {
            "asc12": ["svt_505500_asc1", "svt_505500_asc2"],
            "asc34": ["svt_505500_asc3", "svt_505500_asc4"],
        },
    },
    {
        "entity_id": "svt_1001700",
        "name": "ひびき＆千鍵",
        "category": "attribute_and_trait_switch",
        "forms": {
            "asc12": ["svt_1001700_asc1", "svt_1001700_asc2"],
            "asc34": ["svt_1001700_asc3", "svt_1001700_asc4"],
        },
    },
    {
        "entity_id": "svt_306400",
        "name": "デメテル",
        "category": "attribute_and_trait_switch",
        "forms": {
            "asc12": ["svt_306400_asc1", "svt_306400_asc2", "svt_306400_cos306430"],
            "asc34": ["svt_306400_asc3", "svt_306400_asc4"],
        },
    },
    {
        "entity_id": "svt_603700",
        "name": "カーマ",
        "category": "combat_trait_switch",
        "forms": {
            "child": ["svt_603700_asc1", "svt_603700_asc2"],
            "adult": ["svt_603700_asc3", "svt_603700_asc4"],
        },
    },
    {
        "entity_id": "svt_1100700",
        "name": "魔王信長",
        "category": "combat_trait_switch",
        "forms": {
            "asc12": ["svt_1100700_asc1", "svt_1100700_asc2"],
            "asc34": ["svt_1100700_asc3", "svt_1100700_asc4"],
        },
    },
    {
        "entity_id": "svt_505300",
        "name": "雨の魔女トネリコ",
        "category": "combat_trait_switch",
        "forms": {
            "aesc": ["svt_505300_asc1", "svt_505300_asc2"],
            "morgan": ["svt_505300_asc3", "svt_505300_asc4"],
        },
    },
    {
        "entity_id": "svt_3300200",
        "name": "エレシュキガル",
        "category": "combat_trait_switch",
        "forms": {
            "anki": ["svt_3300200_asc1", "svt_3300200_asc2"],
            "space": ["svt_3300200_asc3", "svt_3300200_asc4"],
        },
    },
    {
        "entity_id": "svt_3300100",
        "name": "ソドムズビースト／ドラコー",
        "category": "combat_trait_switch",
        "forms": {
            "child": ["svt_3300100_asc1", "svt_3300100_asc2"],
            "adult": ["svt_3300100_asc3", "svt_3300100_asc4"],
        },
    },
    {
        "entity_id": "svt_2300600",
        "name": "ＢＢドバイ",
        "category": "combat_trait_switch",
        "forms": {
            "asc12": ["svt_2300600_asc1", "svt_2300600_asc2"],
            "asc34": ["svt_2300600_asc3", "svt_2300600_asc4"],
        },
    },
    {
        "entity_id": "svt_2301100",
        "name": "玉兎",
        "category": "combat_trait_switch",
        "forms": {
            "asc12": ["svt_2301100_asc1", "svt_2301100_asc2", "svt_2301100_cos2301130"],
            "asc34": ["svt_2301100_asc3", "svt_2301100_asc4"],
        },
    },
    {
        "entity_id": "svt_2800900",
        "name": "ファンタズムーン",
        "category": "combat_trait_switch",
        "forms": {
            "space": ["svt_2800900_asc1", "svt_2800900_asc2"],
            "santa": ["svt_2800900_asc3", "svt_2800900_asc4"],
        },
    },
    {
        "entity_id": "svt_1001600",
        "name": "ラーヴァ／ティアマト",
        "category": "combat_trait_switch",
        "forms": {
            "larva": ["svt_1001600_asc1", "svt_1001600_asc2"],
            "adult": ["svt_1001600_asc3", "svt_1001600_asc4"],
        },
    },
    {
        "entity_id": "svt_306000",
        "name": "美遊・エーデルフェルト",
        "category": "combat_trait_switch",
        "forms": {
            "asc12": ["svt_306000_asc1", "svt_306000_asc2"],
            "asc34": ["svt_306000_asc3", "svt_306000_asc4"],
        },
    },
    {
        "entity_id": "svt_2801100",
        "name": "テュフォン・エフェメロス",
        "category": "combat_trait_switch",
        "forms": {
            "ephemeros": ["svt_2801100_asc1", "svt_2801100_asc2", "svt_2801100_cos2801130"],
            "asc34": ["svt_2801100_asc3", "svt_2801100_asc4"],
        },
    },
]

_CURATED_BY_ENTITY: Dict[str, Dict[str, Any]] = {spec["entity_id"]: spec for spec in CURATED_MULTIFORM_SPECS}
_CURATED_ICON_TO_FORM: Dict[str, str] = {}
for _spec in CURATED_MULTIFORM_SPECS:
    _ent = _spec["entity_id"]
    for _fkey, _icons in _spec["forms"].items():
        for _icon_id in _icons:
            _CURATED_ICON_TO_FORM[_icon_id] = f"{_ent}__form_{_fkey}"


def _detect_auto_ascension_split(servant_record: Dict[str, Any]) -> Optional[Tuple[str, Dict[int, str]]]:
    """Detect genuine ascension-dependent gameplay switches on newly released servants.

    Checks conservative, high-precision signals in Chaldea/Atlas servant JSON:
    1. `ascensionAdd.attribute.ascension` changes attribute between Asc 1-2 (limitCount 0/1)
       and Asc 3-4 (limitCount 2/3).
    2. `skills` or `noblePhantasms` contain multiple entries sharing the same `num` with
       distinct `condLimitCount` / `priority` tied to `ascension` (as seen in Melusine/Ptolemaios/U-Olga).
    Returns `(reason, {asc_1_to_4: form_key})` if a clean split is found, else `None`.
    """
    # Signal 1: ascensionAdd.attribute switch
    asc_add = servant_record.get("ascensionAdd") or {}
    attr_add = (asc_add.get("attribute") or {}).get("ascension") or {}
    if isinstance(attr_add, dict) and attr_add:
        base_attr = str(servant_record.get("attribute") or "")
        # Atlas/Chaldea keys are "0".."3" (or "1".."4"); normalize to 1..4
        vals: Dict[int, str] = {}
        for asc in (1, 2, 3, 4):
            v = attr_add.get(str(asc - 1)) or attr_add.get(str(asc)) or base_attr
            vals[asc] = str(v)
        if len(set(vals.values())) >= 2 and vals[1] == vals[2] and vals[3] == vals[4] and vals[1] != vals[3]:
            return ("auto_attribute_switch", {1: "asc12", 2: "asc12", 3: "asc34", 4: "asc34"})

    # Signal 2: ascension-conditional alternate active skills or NPs (non-upgrade switch)
    for field in ("noblePhantasms", "skills"):
        entries = servant_record.get(field) or []
        by_num: Dict[int, List[Dict[str, Any]]] = {}
        for item in entries:
            if not isinstance(item, dict):
                continue
            num = item.get("num")
            if isinstance(num, int):
                by_num.setdefault(num, []).append(item)
        for num, group in by_num.items():
            # Look for explicit ascension-bound variants (condQuestId == 0 and differing condLimitCount or ascension tag)
            limit_variants = {
                int(it["condLimitCount"])
                for it in group
                if isinstance(it.get("condLimitCount"), int)
                and int(it["condLimitCount"]) >= 2
                and int(it.get("condQuestId") or 0) == 0
                and int(it.get("strengthStatus") or 0) == 0
            }
            if limit_variants and any(
                int(it.get("condLimitCount") or 0) < 2 and int(it.get("strengthStatus") or 0) == 0
                for it in group
            ):
                return (f"auto_{field}_switch", {1: "asc12", 2: "asc12", 3: "asc34", 4: "asc34"})

    return None


def _detect_costume_gameplay_override(
    servant_record: Dict[str, Any],
    costume_key: str,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Detect whether a costume carries hard combat-kit or attribute overrides in Chaldea data.

    Checks `ascensionAdd.{attribute, overwriteRarity, overwriteCost, overwriteClassPassive,
    overwriteAtkMax, overwriteHpMax}` keyed by either `costume_key` (e.g. '800210') or
    `profile.costume[costume_key]['id']` (e.g. '20').
    Returns `(reason, override_summary)` if hard combat overrides exist, else `None`.
    """
    asc_add = servant_record.get("ascensionAdd") or {}
    profile_costumes = (servant_record.get("profile") or {}).get("costume") or {}
    cos_meta = profile_costumes.get(costume_key) or {}
    lookup_keys = [str(costume_key)]
    cos_num = cos_meta.get("id")
    if cos_num is not None and str(cos_num) not in lookup_keys:
        lookup_keys.append(str(cos_num))

    def lookup(field: str) -> Any:
        sub = (asc_add.get(field) or {}).get("costume")
        if not isinstance(sub, dict):
            return None
        for k in lookup_keys:
            if k in sub and sub[k] is not None:
                return sub[k]
        return None

    overrides: Dict[str, Any] = {}
    base_attr = str(servant_record.get("attribute") or "")
    cos_attr = lookup("attribute")
    if cos_attr is not None and str(cos_attr) != base_attr:
        overrides["attribute"] = str(cos_attr)

    for field in ("overwriteRarity", "overwriteCost", "overwriteClassPassive", "overwriteAtkMax", "overwriteHpMax"):
        val = lookup(field)
        if val is not None:
            overrides[field] = val

    if not overrides:
        return None
    if any(k in overrides for k in ("overwriteRarity", "overwriteCost", "overwriteClassPassive", "overwriteAtkMax")):
        return ("auto_costume_kit_override", overrides)
    return ("auto_costume_attribute_override", overrides)


def resolve_gameplay_form_id(
    entity_id: str,
    icon_id: str,
    ascension: Optional[int],
    servant_record: Optional[Dict[str, Any]] = None,
    costume_key: Optional[str] = None,
) -> Tuple[str, str]:
    """Return `(gameplay_form_id, rule_source)` for a servant ascension or costume icon."""
    # 1. Exact curated match
    if icon_id in _CURATED_ICON_TO_FORM:
        return _CURATED_ICON_TO_FORM[icon_id], "curated"

    # 2. Newly added costume/ascension on a curated multi-form entity
    if entity_id in _CURATED_BY_ENTITY:
        spec = _CURATED_BY_ENTITY[entity_id]
        form_keys = list(spec["forms"].keys())
        if costume_key is not None and servant_record is not None:
            cos_ov = _detect_costume_gameplay_override(servant_record, str(costume_key))
            if cos_ov is not None:
                reason, ov_data = cos_ov
                # Mash future Paladin-tier costume auto-routes to paladin form
                if entity_id == "svt_800100" and (
                    ov_data.get("overwriteRarity") == 5
                    or ov_data.get("overwriteCost") == 16
                    or ov_data.get("attribute") == "human"
                ):
                    return "svt_800100__form_paladin", f"curated_{reason}"
                return f"{entity_id}__form_cos{costume_key}", reason
        if isinstance(ascension, int) and len(form_keys) == 2:
            fk = form_keys[0] if ascension <= 2 else form_keys[1]
            return f"{entity_id}__form_{fk}", "curated_fallback_asc"
        default_fk = spec.get("default_costume_form") or form_keys[0]
        return f"{entity_id}__form_{default_fk}", "curated_fallback_costume"

    # 3. Auto-detect future gameplay-altering costume on any servant
    if costume_key is not None and servant_record is not None:
        cos_ov = _detect_costume_gameplay_override(servant_record, str(costume_key))
        if cos_ov is not None:
            reason, _ = cos_ov
            return f"{entity_id}__form_cos{costume_key}", reason

    # 4. Auto-detect future multi-form ascensions from Chaldea master record
    if servant_record is not None:
        auto = _detect_auto_ascension_split(servant_record)
        if auto is not None:
            reason, asc_map = auto
            fk = asc_map.get(ascension, "asc12") if isinstance(ascension, int) else "asc12"
            return f"{entity_id}__form_{fk}", reason

    # 5. Default: single-form entity (cosmetic costumes map cleanly to entity_id with their own icon vector)
    return entity_id, "single_form"


def _normalize_np_card_type(raw: Any) -> Optional[str]:
    """Normalize Chaldea/Atlas NP card identifier (`1`/`2`/`3` or string) to `'arts'|'buster'|'quick'`."""
    if raw is None:
        return None
    if isinstance(raw, int):
        return {1: "arts", 2: "buster", 3: "quick"}.get(raw)
    s = str(raw).strip().lower()
    if s in ("1", "arts"):
        return "arts"
    if s in ("2", "buster"):
        return "buster"
    if s in ("3", "quick"):
        return "quick"
    return None


def resolve_np_card_type(
    servant_record: Dict[str, Any],
    tds_by_id: Dict[int, Dict[str, Any]],
    ascension: Optional[int] = None,
    costume_key: Optional[str] = None,
) -> Optional[str]:
    """Resolve the default battle-entry NP card color (`'arts' | 'buster' | 'quick'`) for a servant appearance.

    Handles ascension/costume-bound NP switches (e.g. Mélusine Asc1/2 Arts -> Asc3/Cos13 Buster,
    Ptolemaios Asc1/2 Buster -> Asc3/4 Arts) via `releaseConditions[condType=equipWithTargetCostume]`,
    while ignoring skill-switched temporary alternate NPs (`priority is None` or `num >= 90`,
    such as Emiya / Space Ishtar / BB Dubai / Mash Paladin Sword NP).
    """
    nps = servant_record.get("noblePhantasms") or []
    if not isinstance(nps, list) or not nps:
        return None

    base_nps = [
        np for np in nps
        if isinstance(np, dict) and np.get("priority") is not None and int(np.get("num") or 1) < 90
    ]
    if not base_nps:
        base_nps = [
            np for np in nps
            if isinstance(np, dict) and int(np.get("num") or np.get("npNum") or 1) < 90
        ]
    if not base_nps:
        return None

    svt_id = servant_record.get("id")
    active_cond_nums: set[int] = set()
    if costume_key is not None:
        profile_costumes = (servant_record.get("profile") or {}).get("costume") or {}
        cos_meta = profile_costumes.get(str(costume_key))
        if isinstance(cos_meta, dict) and cos_meta.get("id") is not None:
            try:
                active_cond_nums.add(int(cos_meta["id"]))
            except (TypeError, ValueError):
                pass
    elif isinstance(ascension, int):
        active_cond_nums.add(ascension)
        # In FGO, Ascension 4 uses Stage 3's battle sprite and ascension-bound kit/NP.
        if ascension == 4:
            active_cond_nums.add(3)

    matched_conditional: List[Dict[str, Any]] = []
    unconditional: List[Dict[str, Any]] = []
    for np in base_nps:
        rel_conds = np.get("releaseConditions") or []
        costume_conds = [
            c for c in rel_conds
            if isinstance(c, dict) and c.get("condType") == "equipWithTargetCostume"
        ]
        if not costume_conds:
            unconditional.append(np)
            continue
        groups: Dict[int, List[Dict[str, Any]]] = {}
        for c in costume_conds:
            groups.setdefault(int(c.get("condGroup") or 0), []).append(c)
        matched = False
        for grp in groups.values():
            if all(
                (svt_id is None or c.get("condTargetId") in (None, svt_id))
                and c.get("condNum") is not None
                and int(c["condNum"]) in active_cond_nums
                for c in grp
            ):
                matched = True
                break
        if matched:
            matched_conditional.append(np)

    candidates = matched_conditional or unconditional or base_nps
    chosen = max(candidates, key=lambda np: int(np.get("priority") or 0))
    raw_card = chosen.get("card")
    if raw_card is None and chosen.get("id") is not None:
        try:
            td = tds_by_id.get(int(chosen["id"])) or {}
            raw_card = td.get("card")
        except (TypeError, ValueError):
            raw_card = None
    return _normalize_np_card_type(raw_card)


_TD_TYPE_CHANGE_BUFF_TO_CARD: Dict[str, str] = {
    "tdtypechangearts": "arts",
    "tdtypechangebuster": "buster",
    "tdtypechangequick": "quick",
}
_FGO_TD_CHOICE_ORDER = ("quick", "arts", "buster")


def resolve_np_skill_changes(
    servant_record: Dict[str, Any],
    skills_by_id: Dict[int, Dict[str, Any]],
    funcs_by_id: Dict[int, Dict[str, Any]],
    tds_by_id: Dict[int, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Extract deterministic NP-card-color-changing skills for a servant from Chaldea master data.

    Returns a sorted list of `{"skill": 1..3, "turns": int, "choices": ["quick"|"arts"|"buster", ...]}`
    entries strictly in FGO's left-to-right choice dialog order:
      - Standard `tdTypeChange` dialog (Emiya S3, Space Ishtar S2): sorted by `["quick", "arts", "buster"]`
        matching FGO's `TdTypeChangeSelector`.
      - Explicit `script.selectTreasureDeviceInfo`: left-to-right order of `treasureDevices`, using each
        referenced TD's real card color in `baseTds.json`.
      - Explicit `script.SelectAddInfo`: left-to-right order of `btn` (`ActSelectIndex = 0..k-1`).
    Skills whose options never alter the NP card color (e.g. BB Dubai AoE/Support both Arts,
    UDK-Barghest AoE/ST both Arts, Kukulkan star choice) are excluded so callers know with certainty
    that casting them requires zero details-dialog reads.
    """
    if not skills_by_id or not funcs_by_id:
        return []

    nps = servant_record.get("noblePhantasms") or []
    all_np_cards = set()
    for np in nps:
        if not isinstance(np, dict):
            continue
        raw_c = np.get("card")
        if raw_c is None and np.get("id") is not None:
            try:
                raw_c = (tds_by_id.get(int(np["id"])) or {}).get("card")
            except (TypeError, ValueError):
                raw_c = None
        c = _normalize_np_card_type(raw_c)
        if c:
            all_np_cards.add(c)
    # If all noblePhantasms of this servant share a single card color, no skill can change NP card color.
    if len(all_np_cards) <= 1:
        return []

    base_card = resolve_np_card_type(servant_record, tds_by_id, ascension=1)

    # Group servant skill references by slot number (1..3), checking highest-priority entries first
    by_slot: Dict[int, List[Dict[str, Any]]] = {}
    for skref in servant_record.get("skills") or []:
        if not isinstance(skref, dict):
            continue
        num = skref.get("num") or skref.get("skillNum")
        if isinstance(num, int) and 1 <= num <= 3 and skref.get("id") is not None:
            by_slot.setdefault(num, []).append(skref)

    rules: List[Dict[str, Any]] = []
    for slot_num in sorted(by_slot.keys()):
        slot_refs = sorted(by_slot[slot_num], key=lambda r: int(r.get("priority") or 0), reverse=True)
        for skref in slot_refs:
            try:
                sk = skills_by_id.get(int(skref["id"]))
            except (TypeError, ValueError):
                continue
            if not isinstance(sk, dict):
                continue

            fns = sk.get("functions") or []
            has_td_choice_dialog = False
            choice_turns: Optional[int] = None
            actset_cards: Dict[int, str] = {}
            select_idx_cards: Dict[int, Tuple[str, int]] = {}
            unconditional_card: Optional[Tuple[str, int]] = None

            for fn_ref in fns:
                if not isinstance(fn_ref, dict) or fn_ref.get("funcId") is None:
                    continue
                fobj = funcs_by_id.get(int(fn_ref["funcId"]))
                if not isinstance(fobj, dict):
                    continue
                sv0 = (fn_ref.get("svals") or [{}])[0]
                turns = int(sv0.get("Turn") or 1)
                for b in fobj.get("buffs") or []:
                    bt = str(b.get("type") or "").strip().lower()
                    if bt == "tdtypechange":
                        has_td_choice_dialog = True
                        choice_turns = turns
                    elif bt in _TD_TYPE_CHANGE_BUFF_TO_CARD:
                        card = _TD_TYPE_CHANGE_BUFF_TO_CARD[bt]
                        if sv0.get("ActSet") is not None:
                            actset_cards[int(sv0["ActSet"])] = card
                            if choice_turns is None:
                                choice_turns = turns
                        elif sv0.get("ActSelectIndex") is not None:
                            select_idx_cards[int(sv0["ActSelectIndex"])] = (card, turns)
                        else:
                            unconditional_card = (card, turns)

            scr = sk.get("script") or {}
            choices: List[str] = []
            turns_out = choice_turns if choice_turns is not None else 1

            if has_td_choice_dialog:
                sel_td_info = scr.get("selectTreasureDeviceInfo")
                if isinstance(sel_td_info, list) and sel_td_info and isinstance(sel_td_info[0], dict):
                    for td_opt in sel_td_info[0].get("treasureDevices") or []:
                        c = None
                        if isinstance(td_opt, dict):
                            if td_opt.get("id") is not None:
                                td_rec = tds_by_id.get(int(td_opt["id"])) or {}
                                c = _normalize_np_card_type(td_rec.get("card"))
                            if c is None:
                                c = _normalize_np_card_type(td_opt.get("type"))
                        if c:
                            choices.append(c)
                else:
                    # Standard FGO TdTypeChangeSelector orders buttons left-to-right as Quick -> Arts -> Buster
                    avail = set(actset_cards.values())
                    choices = [c for c in _FGO_TD_CHOICE_ORDER if c in avail]
            elif select_idx_cards and isinstance(scr.get("SelectAddInfo"), list) and scr["SelectAddInfo"]:
                btns = scr["SelectAddInfo"][0].get("btn") or []
                if btns:
                    for idx in range(len(btns)):
                        if idx in select_idx_cards:
                            c, t = select_idx_cards[idx]
                            choices.append(c)
                            turns_out = t
                        elif base_card is not None:
                            choices.append(base_card)
            elif unconditional_card is not None:
                c, t = unconditional_card
                choices = [c]
                turns_out = t

            if choices and any(c != base_card for c in choices):
                rules.append({"skill": slot_num, "turns": int(turns_out), "choices": choices})
                break

    return rules
