"""Unit and offline pipeline tests for FGAA avatar-model restore & index builder tools."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "resources/avatar-model/manifest.json"
AVATAR_MODEL_DIR = ROOT / "tools/avatar-model"
if str(AVATAR_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(AVATAR_MODEL_DIR))

import build_index  # noqa: E402
import gameplay_forms  # noqa: E402


def load_restore_module():
    spec = importlib.util.spec_from_file_location("restore_avatar_model", ROOT / "tools/restore-avatar-model.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestAvatarModelTools(unittest.TestCase):
    def test_pinned_manifest_schema(self):
        m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(m["schemaVersion"], 3)
        self.assertEqual(m["minAppFormatVersion"], 3)
        self.assertEqual(m["model"]["hfRepo"], "heptagon196/fgaa-models")
        self.assertEqual(m["model"]["hfTag"], "icon-embed-v3.0.0")
        self.assertEqual(len(m["model"]["hfRevision"]), 40)
        self.assertEqual(m["model"]["bytes"], 7709457)
        self.assertEqual(len(m["model"]["sha256"]), 64)
        self.assertEqual(m["model"]["input"]["width"], 128)
        self.assertEqual(m["model"]["output"]["embeddingDim"], 128)
        self.assertEqual(m["model"]["auxOutput"]["name"], "is_support_prob")
        self.assertEqual(
            set(m["index"]["partitions"].keys()),
            {"servant_square", "ce_square", "ce_strip", "servant_status", "servant_command"},
        )
        self.assertEqual(len(m["index"]["partitions"]["servant_command"]["views"]), 5)

    def test_curated_gameplay_forms(self):
        # Mash 3 forms
        self.assertEqual(gameplay_forms.resolve_gameplay_form_id("svt_800100", "svt_800100_asc1", 1)[0], "svt_800100__form_base")
        self.assertEqual(gameplay_forms.resolve_gameplay_form_id("svt_800100", "svt_800100_cos800140", None)[0], "svt_800100__form_ortinax")
        self.assertEqual(gameplay_forms.resolve_gameplay_form_id("svt_800100", "svt_800100_cos800190", None)[0], "svt_800100__form_paladin")
        # Melusine ST vs AoE
        self.assertEqual(gameplay_forms.resolve_gameplay_form_id("svt_304800", "svt_304800_asc2", 2)[0], "svt_304800__form_st")
        self.assertEqual(gameplay_forms.resolve_gameplay_form_id("svt_304800", "svt_304800_asc3", 3)[0], "svt_304800__form_aoe")
        # U-Olga Marie
        self.assertEqual(gameplay_forms.resolve_gameplay_form_id("svt_4000100", "svt_4000100_asc1", 1)[0], "svt_4000100__form_president")
        self.assertEqual(gameplay_forms.resolve_gameplay_form_id("svt_4000100", "svt_4000100_asc3", 3)[0], "svt_4000100__form_animusphere")
        # Regular single-form servant (Artoria Caster)
        self.assertEqual(gameplay_forms.resolve_gameplay_form_id("svt_504500", "svt_504500_asc1", 1)[0], "svt_504500")
        self.assertEqual(gameplay_forms.resolve_gameplay_form_id("svt_504500", "svt_504500_asc4", 4)[0], "svt_504500")

    def test_auto_detect_future_multiform_servant(self):
        fake_servant = {
            "id": 9999900,
            "attribute": "earth",
            "ascensionAdd": {
                "attribute": {
                    "ascension": {"0": "earth", "1": "earth", "2": "star", "3": "star"}
                }
            },
        }
        f1, src1 = gameplay_forms.resolve_gameplay_form_id("svt_9999900", "svt_9999900_asc1", 1, fake_servant)
        f3, src3 = gameplay_forms.resolve_gameplay_form_id("svt_9999900", "svt_9999900_asc3", 3, fake_servant)
        self.assertEqual(f1, "svt_9999900__form_asc12")
        self.assertEqual(f3, "svt_9999900__form_asc34")
        self.assertEqual(src1, "auto_attribute_switch")
        self.assertEqual(src3, "auto_attribute_switch")

    def test_new_costume_triggers_fingerprint_and_auto_form_routing(self):
        # 1. Brand-new future Mash Paladin costume auto-routes to paladin form (not base!)
        mash_future = {
            "id": 800100,
            "attribute": "earth",
            "profile": {"costume": {"800220": {"id": 21, "shortName": "Future Paladin"}}},
            "ascensionAdd": {
                "attribute": {"costume": {"800220": "human"}},
                "overwriteRarity": {"costume": {"21": 5}},
                "overwriteCost": {"costume": {"21": 16}},
            },
        }
        form_id, src = gameplay_forms.resolve_gameplay_form_id(
            "svt_800100", "svt_800100_cos800220", None, mash_future, costume_key="800220"
        )
        self.assertEqual(form_id, "svt_800100__form_paladin")
        self.assertIn("auto_costume", src)

        # 2. Brand-new gameplay-altering costume on a regular servant auto-splits into its own form
        reg_with_kit_cos = {
            "id": 504500,
            "attribute": "star",
            "profile": {"costume": {"504590": {"id": 11, "shortName": "Alt Kit"}}},
            "ascensionAdd": {"overwriteClassPassive": {"costume": {"11": [99999]}}},
        }
        f_kit, src_kit = gameplay_forms.resolve_gameplay_form_id(
            "svt_504500", "svt_504500_cos504590", None, reg_with_kit_cos, costume_key="504590"
        )
        self.assertEqual(f_kit, "svt_504500__form_cos504590")
        self.assertEqual(src_kit, "auto_costume_kit_override")

        # 3. Brand-new cosmetic costume on existing servant keeps base entity_id AND changes gallery_fingerprint
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            svt_base = [
                {
                    "id": 100100,
                    "collectionNo": 2,
                    "name": "Artoria",
                    "rarity": 5,
                    "extraAssets": {"faces": {"ascension": {"1": "https://static.atlasacademy.io/JP/Faces/f_1001000.png"}, "costume": {}}},
                }
            ]
            svt_with_new_cos = [
                {
                    "id": 100100,
                    "collectionNo": 2,
                    "name": "Artoria",
                    "rarity": 5,
                    "extraAssets": {
                        "faces": {
                            "ascension": {"1": "https://static.atlasacademy.io/JP/Faces/f_1001000.png"},
                            "costume": {"100199": "https://static.atlasacademy.io/JP/Faces/f_1001990.png"},
                        }
                    },
                }
            ]
            p_ce = tdir / "craftEssences.1.json"
            p_ce.write_text("[]", encoding="utf-8")
            p1 = tdir / "servants.1.json"
            p1.write_text(json.dumps(svt_base), encoding="utf-8")
            _, fp1, stats1 = build_index.build_catalog_entries([p1], [p_ce])
            p1.write_text(json.dumps(svt_with_new_cos), encoding="utf-8")
            entries2, fp2, stats2 = build_index.build_catalog_entries([p1], [p_ce])
            self.assertNotEqual(fp1, fp2)
            self.assertEqual(stats1["servant_costume_candidates"], 0)
            self.assertEqual(stats2["servant_costume_candidates"], 1)
            cos_entry = [e for e in entries2 if e["source"] == "faces" and e["asset_type"] == "costume"][0]
            self.assertEqual(cos_entry["id"], "svt_100100_cos100199")
            self.assertEqual(cos_entry["gameplay_form_id"], "svt_100100")

    def test_battle_status_and_command_catalog_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            svts = [
                {
                    "id": 504500,
                    "collectionNo": 284,
                    "name": "アルトリア・キャスター",
                    "rarity": 5,
                    "extraAssets": {
                        "faces": {"ascension": {"1": "https://static.atlasacademy.io/JP/Faces/f_5045000.png"}, "costume": {}},
                        "status": {
                            "ascension": {"1": "https://static.atlasacademy.io/JP/Servants/Status/504500/status_servant_1.png"},
                            "costume": {"504530": "https://static.atlasacademy.io/JP/Servants/Status/504500/status_servant_11.png"},
                        },
                        "commands": {
                            "ascension": {"1": "https://static.atlasacademy.io/JP/Servants/Commands/504500/card_servant_1.png"},
                            "costume": {},
                        },
                    },
                }
            ]
            p_svt = tdir / "servants.1.json"
            p_ce = tdir / "craftEssences.1.json"
            p_svt.write_text(json.dumps(svts), encoding="utf-8")
            p_ce.write_text("[]", encoding="utf-8")
            entries, fp, stats = build_index.build_catalog_entries([p_svt], [p_ce])
            self.assertEqual(len(fp), 64)
            self.assertEqual(stats["servant_ascension_candidates"], 1)
            self.assertEqual(stats["servant_status_candidates"], 2)
            self.assertEqual(stats["servant_command_candidates"], 1)
            by_id = {e["id"]: e for e in entries}
            self.assertEqual(by_id["status_svt_504500_asc1"]["base_icon_id"], "svt_504500_asc1")
            self.assertEqual(by_id["status_svt_504500_cos504530"]["source"], "status")
            self.assertEqual(by_id["command_svt_504500_asc1"]["source"], "commands")

    def test_stage1_chaldea_digest_ignores_non_servant_ce_files(self):
        v1 = {
            "files": {
                "servants.1.json": {"key": "servants", "filename": "servants.1.json", "size": 100, "hash": "aaaaaa"},
                "craftEssences.1.json": {"key": "craftEssences", "filename": "craftEssences.1.json", "size": 200, "hash": "bbbbbb"},
                "events.1.json": {"key": "events", "filename": "events.1.json", "size": 500, "hash": "cccccc"},
            }
        }
        v2 = {
            "files": {
                "servants.1.json": {"key": "servants", "filename": "servants.1.json", "size": 100, "hash": "aaaaaa"},
                "craftEssences.1.json": {"key": "craftEssences", "filename": "craftEssences.1.json", "size": 200, "hash": "bbbbbb"},
                "events.1.json": {"key": "events", "filename": "events.1.json", "size": 999, "hash": "dddddd"},
            }
        }
        d1, _ = build_index.compute_chaldea_files_digest(v1)
        d2, _ = build_index.compute_chaldea_files_digest(v2)
        self.assertEqual(d1, d2)

        v3 = {
            "files": {
                "servants.1.json": {"key": "servants", "filename": "servants.1.json", "size": 101, "hash": "aaaaab"},
                "craftEssences.1.json": {"key": "craftEssences", "filename": "craftEssences.1.json", "size": 200, "hash": "bbbbbb"},
            }
        }
        d3, _ = build_index.compute_chaldea_files_digest(v3)
        self.assertNotEqual(d1, d3)

    def test_restore_model_verify_detects_tamper(self):
        restore = load_restore_module()
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            fake_bytes = b"not-a-real-onnx-payload"
            fake_manifest = {
                "model": {
                    "filename": "test.onnx",
                    "bytes": len(fake_bytes),
                    "sha256": hashlib.sha256(fake_bytes).hexdigest(),
                    "mirrors": ["https://huggingface.co"],
                    "hfRepo": "x/y",
                    "hfRevision": "0" * 40,
                    "hfPath": "test.onnx",
                }
            }
            src = tdir / "src.onnx"
            src.write_bytes(fake_bytes)
            dest = tdir / "dest"
            restore.restore_model(fake_manifest, [dest], tdir / "cache", "official", False, local_source=src)
            # Bundled default vision_config.json is synced alongside the restored model
            self.assertTrue((dest / "vision_config.json").is_file())
            cfg_json = json.loads((dest / "vision_config.json").read_text(encoding="utf-8"))
            self.assertEqual(len(cfg_json["miniFan"]["blades"]), 5)
            # Offline verify passes
            restore.restore_model(fake_manifest, [dest], tdir / "cache", "official", True)
            # 1-byte tamper fails verify
            tampered = bytearray(fake_bytes)
            tampered[0] ^= 0xFF
            (dest / "test.onnx").write_bytes(bytes(tampered))
            with self.assertRaises(SystemExit):
                restore.restore_model(fake_manifest, [dest], tdir / "cache", "official", True)

    def test_preprocess_rgba_composite_on_black(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "icon.png"
            im = Image.new("RGBA", (64, 64), (255, 0, 0, 0))  # fully transparent red -> must become solid black
            im.save(p)
            rgb = build_index.load_rgb_image(p)
            arr = np.asarray(rgb)
            self.assertEqual(int(arr.max()), 0)
            t = build_index.preprocess_rgb(rgb, 128)
            self.assertEqual(t.shape, (3, 128, 128))
            self.assertEqual(t.dtype, np.float32)

    def test_build_config_digest_triggers_config_only_update_and_distinct_version(self):
        pinned = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            cfg_v1 = tdir / "vision_config_v1.json"
            cfg_v2 = tdir / "vision_config_v2.json"
            cfg_v1.write_text(
                json.dumps({"schemaVersion": 1, "thresholds": {"servantSquare": {"minScore": 0.63, "minMargin": 0.06}}}),
                encoding="utf-8",
            )
            cfg_v2.write_text(
                json.dumps({"schemaVersion": 1, "thresholds": {"servantSquare": {"minScore": 0.58, "minMargin": 0.05}}}),
                encoding="utf-8",
            )
            d1, vsha1, _ = build_index.compute_build_config_digest(pinned, cfg_v1)
            d2, vsha2, _ = build_index.compute_build_config_digest(pinned, cfg_v2)
            self.assertNotEqual(vsha1, vsha2)
            self.assertNotEqual(d1, d2)

            prev_manifest = {
                "index": {
                    "version": "20261225.1798103275",
                    "modelSha256": pinned["model"]["sha256"],
                    "chaldeaFilesDigest": "aaa111",
                    "galleryFingerprint": "bbb222",
                    "buildConfigDigest": d1,
                    "visionConfigSha256": vsha1,
                }
            }

            # 1. Identical config + Chaldea/gallery -> no change
            changed, reason = build_index.evaluate_incremental_change(
                prev_manifest=prev_manifest,
                expected_model_sha=pinned["model"]["sha256"],
                build_config_digest=d1,
                gallery_fingerprint="bbb222",
            )
            self.assertFalse(changed)
            self.assertEqual(reason, "gallery_fingerprint_unchanged")

            # 2. Only vision_config.json changed -> MUST trigger build_config_changed + distinct version
            changed2, reason2 = build_index.evaluate_incremental_change(
                prev_manifest=prev_manifest,
                expected_model_sha=pinned["model"]["sha256"],
                build_config_digest=d2,
                chaldea_files_digest="aaa111",
            )
            self.assertTrue(changed2)
            self.assertEqual(reason2, "build_config_changed")

            next_ver = build_index.resolve_distinct_index_version(
                date_part="20261225",
                chaldea_timestamp=1798103275,
                build_config_digest=d2,
                prev_manifest=prev_manifest,
            )
            self.assertNotEqual(next_ver, "20261225.1798103275")
            self.assertEqual(next_ver, f"20261225.1798103275.cfg{d2[:8]}")

            # 3. Changing partition views or schemaVersion also changes build_config_digest
            pinned_next = json.loads(json.dumps(pinned))
            pinned_next["schemaVersion"] = int(pinned["schemaVersion"]) + 1
            d3, _, _ = build_index.compute_build_config_digest(pinned_next, cfg_v1)
            self.assertNotEqual(d1, d3)

            pinned_views = json.loads(json.dumps(pinned))
            pinned_views["index"]["partitions"]["servant_command"]["views"].append(
                {"name": "lower_mid", "box": [0.04, 0.2, 0.96, 0.96]}
            )
            d4, _, _ = build_index.compute_build_config_digest(pinned_views, cfg_v1)
            self.assertNotEqual(d1, d4)

            # 4. Changing gameplay_forms.py mapping rules also changes build_config_digest
            gf_alt = tdir / "gameplay_forms_alt.py"
            gf_alt.write_text("# modified form rules\n", encoding="utf-8")
            d5, _, _ = build_index.compute_build_config_digest(pinned, cfg_v1, gameplay_forms_path=gf_alt)
            self.assertNotEqual(d1, d5)

    def test_ce_equipface_catalog_extraction_and_manifest_config(self):
        pinned = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        ce_strip_spec = pinned["index"]["partitions"]["ce_strip"]
        self.assertEqual(ce_strip_spec["source"], "equipFace")
        self.assertEqual(ce_strip_spec["fallbackSource"], "faces")
        self.assertEqual(ce_strip_spec["views"], [{"name": "equipFace", "box": [0.0, 0.0, 1.0, 1.0]}])

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            p_svt = tdir / "servants.1.json"
            p_ce = tdir / "craftEssences.1.json"
            p_svt.write_text("[]", encoding="utf-8")
            ces = [
                {
                    "id": 9400480,
                    "collectionNo": 48,
                    "name": "黒の聖杯",
                    "rarity": 5,
                    "extraAssets": {
                        "faces": {"equip": {"9400480": "https://static.atlasacademy.io/JP/Faces/f_94004800.png"}},
                        "equipFace": {"equip": {"9400480": "https://static.atlasacademy.io/JP/EquipFaces/f_94004800.png"}},
                    },
                },
                {
                    "id": 9499990,
                    "collectionNo": 9999,
                    "name": "Future CE Without EquipFace",
                    "rarity": 5,
                    "extraAssets": {
                        "faces": {"equip": {"9499990": "https://static.atlasacademy.io/JP/Faces/f_94999900.png"}},
                    },
                },
            ]
            p_ce.write_text(json.dumps(ces), encoding="utf-8")
            entries, fp, stats = build_index.build_catalog_entries([p_svt], [p_ce])
            self.assertEqual(len(fp), 64)
            self.assertEqual(stats["ce_candidates"], 2)
            self.assertEqual(stats["ce_equipface_candidates"], 1)
            by_id = {e["id"]: e for e in entries}
            self.assertIn("ce_9400480", by_id)
            self.assertIn("equipface_ce_9400480", by_id)
            self.assertEqual(by_id["equipface_ce_9400480"]["base_icon_id"], "ce_9400480")
            self.assertEqual(by_id["equipface_ce_9400480"]["entity_id"], "ce_9400480")
            self.assertEqual(by_id["equipface_ce_9400480"]["source"], "equipFace")
            self.assertNotIn("equipface_ce_9499990", by_id)

            # Verify build_release_bundle uses official equipFace for ce_9400480 AND falls back to faces for ce_9499990
            onnx_path = ROOT / "resources/mxu/resource/model/avatar" / pinned["model"]["filename"]
            if onnx_path.is_file():
                svt_png = tdir / "svt.png"
                ce1_face = tdir / "ce_9400480.png"
                ce1_ef = tdir / "equipface_ce_9400480.png"
                ce2_face = tdir / "ce_9499990.png"
                Image.new("RGB", (128, 128), (180, 40, 40)).save(svt_png)
                Image.new("RGB", (128, 128), (40, 120, 200)).save(ce1_face)
                Image.new("RGB", (150, 68), (220, 180, 40)).save(ce1_ef)
                Image.new("RGB", (128, 128), (60, 180, 90)).save(ce2_face)
                mini_entries = [
                    {"id": "svt_1", "base_icon_id": "svt_1_asc1", "entity_id": "svt_1", "gameplay_form_id": "svt_1", "kind": "servant", "source": "faces", "asset_type": "ascension", "name": "S1", "local_path": svt_png},
                    {"id": "status_svt_1", "base_icon_id": "svt_1_asc1", "entity_id": "svt_1", "gameplay_form_id": "svt_1", "kind": "servant", "source": "status", "asset_type": "ascension", "name": "S1", "local_path": svt_png},
                    {"id": "command_svt_1", "base_icon_id": "svt_1_asc1", "entity_id": "svt_1", "gameplay_form_id": "svt_1", "kind": "servant", "source": "commands", "asset_type": "ascension", "name": "S1", "local_path": svt_png},
                    {**by_id["ce_9400480"], "local_path": ce1_face},
                    {**by_id["equipface_ce_9400480"], "local_path": ce1_ef},
                    {**by_id["ce_9499990"], "local_path": ce2_face},
                ]
                out_dir = tdir / "bundle_out"
                build_index.build_release_bundle(
                    pinned_manifest=pinned,
                    onnx_path=onnx_path,
                    entries=mini_entries,
                    chaldea_version={"timestamp": 123, "utc": "2026-12-25T00:00:00Z"},
                    chaldea_files_digest="d1",
                    gallery_fingerprint=fp,
                    out_dir=out_dir,
                    index_version="20261225.123",
                )
                idx_manifest = json.loads((out_dir / "index/index_manifest.json").read_text(encoding="utf-8"))
                ce_strip_rows = idx_manifest["partitions"]["ce_strip"]["rows"]
                # ce_9400480 -> 1 official equipFace row; ce_9499990 -> 2 fallback faces strip rows
                r_bg = [r for r in ce_strip_rows if r["entity_id"] == "ce_9400480"]
                r_fb = [r for r in ce_strip_rows if r["entity_id"] == "ce_9499990"]
                self.assertEqual([r["view"] for r in r_bg], ["equipFace"])
                self.assertEqual(r_bg[0]["base_icon_id"], "ce_9400480")
                self.assertEqual([r["view"] for r in r_fb], ["ce_strip1", "ce_strip2"])

    def test_resolve_np_card_type_handles_multiform_and_skill_switches(self):
        tds_by_id = {
            304801: {"id": 304801, "card": "1"},  # Melusine ST Arts
            304802: {"id": 304802, "card": "2"},  # Melusine AoE Buster
            205001: {"id": 205001, "card": "2"},  # Ptolemaios Young ST Buster
            205002: {"id": 205002, "card": "1"},  # Ptolemaios Elder AoE Arts
            800107: {"id": 800107, "card": "1"},  # Mash Paladin Arts
            800108: {"id": 800108, "card": "2"},  # Mash skill-only Sword Buster (num=8, priority=None)
            200102: {"id": 200102, "card": "2"},  # Emiya base Buster
            200197: {"id": 200197, "card": "1"},  # Emiya skill-switched Arts (num=97)
        }
        melusine = {
            "id": 304800,
            "name": "メリュジーヌ",
            "profile": {"costume": {"304830": {"id": 11}, "304850": {"id": 13}}},
            "noblePhantasms": [
                {"id": 304801, "priority": 101},
                {
                    "id": 304802,
                    "priority": 102,
                    "releaseConditions": [
                        {"idx": 1, "condType": "equipWithTargetCostume", "condTargetId": 304800, "condNum": 3},
                        {"idx": 2, "condType": "equipWithTargetCostume", "condTargetId": 304800, "condNum": 13, "condGroup": 1},
                    ],
                },
            ],
        }
        ptolemaios = {
            "id": 205000,
            "name": "プトレマイオス",
            "noblePhantasms": [
                {"id": 205001, "priority": 101},
                {
                    "id": 205002,
                    "priority": 102,
                    "releaseConditions": [
                        {"idx": 1, "condType": "equipWithTargetCostume", "condTargetId": 205000, "condNum": 3},
                    ],
                },
            ],
        }
        mash = {
            "id": 800100,
            "name": "マシュ",
            "profile": {"costume": {"800210": {"id": 20}}},
            "noblePhantasms": [
                {"id": 800107, "npNum": 2, "priority": 112, "releaseConditions": [{"idx": 1, "condType": "equipWithTargetCostume", "condTargetId": 800100, "condNum": 20}]},
                {"id": 800108, "num": 8},
            ],
        }
        emiya = {
            "id": 200100,
            "name": "エミヤ",
            "noblePhantasms": [
                {"id": 200102, "npNum": 2, "priority": 102},
                {"id": 200197, "num": 97},
            ],
        }
        self.assertEqual(gameplay_forms.resolve_np_card_type(melusine, tds_by_id, ascension=1), "arts")
        self.assertEqual(gameplay_forms.resolve_np_card_type(melusine, tds_by_id, ascension=2), "arts")
        self.assertEqual(gameplay_forms.resolve_np_card_type(melusine, tds_by_id, ascension=3), "buster")
        self.assertEqual(gameplay_forms.resolve_np_card_type(melusine, tds_by_id, ascension=4), "buster")
        self.assertEqual(gameplay_forms.resolve_np_card_type(melusine, tds_by_id, costume_key="304830"), "arts")
        self.assertEqual(gameplay_forms.resolve_np_card_type(melusine, tds_by_id, costume_key="304850"), "buster")
        self.assertEqual(gameplay_forms.resolve_np_card_type(ptolemaios, tds_by_id, ascension=1), "buster")
        self.assertEqual(gameplay_forms.resolve_np_card_type(ptolemaios, tds_by_id, ascension=3), "arts")
        self.assertEqual(gameplay_forms.resolve_np_card_type(ptolemaios, tds_by_id, ascension=4), "arts")
        self.assertEqual(gameplay_forms.resolve_np_card_type(mash, tds_by_id, costume_key="800210"), "arts")
        self.assertEqual(gameplay_forms.resolve_np_card_type(emiya, tds_by_id, ascension=3), "buster")

        # Verify Chaldea-derived NP skill-change extraction (left-to-right Quick->Arts->Buster order)
        skills_by_id = {
            754650: {
                "id": 754650,
                "functions": [
                    {"funcId": 5619, "svals": [{"Turn": 1}]},
                    {"funcId": 5620, "svals": [{"Turn": 1, "ActSet": 1}]},
                    {"funcId": 5621, "svals": [{"Turn": 1, "ActSet": 2}]},
                ],
            },
            687450: {
                "id": 687450,
                "functions": [
                    {"funcId": 4783, "svals": [{"Turn": 3}]},
                    {"funcId": 4784, "svals": [{"Turn": 3, "ActSet": 1}]},
                    {"funcId": 4785, "svals": [{"Turn": 3, "ActSet": 2}]},
                    {"funcId": 4786, "svals": [{"Turn": 3, "ActSet": 3}]},
                ],
            },
            2403650: {
                "id": 2403650,
                "script": {"selectTreasureDeviceInfo": [{"treasureDevices": [{"id": 2300601, "type": "1"}, {"id": 2300698, "type": "1"}]}]},
                "functions": [
                    {"funcId": 21804, "svals": [{"Turn": 3}]},
                    {"funcId": 21985, "svals": [{"Turn": 3, "ActSet": 1}]},
                    {"funcId": 21986, "svals": [{"Turn": 3, "ActSet": 2}]},
                ],
            },
        }
        funcs_by_id = {
            5619: {"funcId": 5619, "buffs": [{"type": "tdTypeChange"}]},
            5620: {"funcId": 5620, "buffs": [{"type": "tdTypeChangeArts"}]},
            5621: {"funcId": 5621, "buffs": [{"type": "tdTypeChangeBuster"}]},
            4783: {"funcId": 4783, "buffs": [{"type": "tdTypeChange"}]},
            4784: {"funcId": 4784, "buffs": [{"type": "tdTypeChangeArts"}]},
            4785: {"funcId": 4785, "buffs": [{"type": "tdTypeChangeBuster"}]},
            4786: {"funcId": 4786, "buffs": [{"type": "tdTypeChangeQuick"}]},
            21804: {"funcId": 21804, "buffs": [{"type": "tdTypeChange"}]},
            21985: {"funcId": 21985, "buffs": [{"type": "tdTypeChangeArts"}]},
            21986: {"funcId": 21986, "buffs": [{"type": "tdTypeChangeBuster"}]},
        }
        tds_by_id.update({
            1100901: {"id": 1100901, "card": "1"},
            1100997: {"id": 1100997, "card": "2"},
            1100998: {"id": 1100998, "card": "3"},
            2300601: {"id": 2300601, "card": "1"},
            2300698: {"id": 2300698, "card": "1"},
        })
        emiya_full = {**emiya, "skills": [{"id": 754650, "num": 3, "priority": 3}]}
        spishtar = {
            "id": 1100900,
            "noblePhantasms": [{"id": 1100901, "priority": 101}, {"id": 1100997, "num": 97}, {"id": 1100998, "num": 98}],
            "skills": [{"id": 687450, "num": 2, "priority": 1}],
        }
        bb_dubai = {
            "id": 2300600,
            "noblePhantasms": [{"id": 2300601, "priority": 101}, {"id": 2300698, "num": 98}],
            "skills": [{"id": 2403650, "num": 3, "priority": 1}],
        }
        self.assertEqual(
            gameplay_forms.resolve_np_skill_changes(emiya_full, skills_by_id, funcs_by_id, tds_by_id),
            [{"skill": 3, "turns": 1, "choices": ["arts", "buster"]}],
        )
        self.assertEqual(
            gameplay_forms.resolve_np_skill_changes(spishtar, skills_by_id, funcs_by_id, tds_by_id),
            [{"skill": 2, "turns": 3, "choices": ["quick", "arts", "buster"]}],
        )
        self.assertEqual(
            gameplay_forms.resolve_np_skill_changes(bb_dubai, skills_by_id, funcs_by_id, tds_by_id),
            [],
        )

    def test_release_notes_diff_lists_new_servants_costumes_and_ces_in_zh(self):
        prev_idx = {
            "index_version": "20261224.1",
            "partitions": {
                "servant_square": {
                    "rows": [
                        {"id": "svt_504500_asc1", "base_icon_id": "svt_504500_asc1", "entity_id": "svt_504500", "asset_type": "ascension", "name": "阿尔托莉雅·卡斯特"},
                    ]
                },
                "ce_square": {
                    "rows": [
                        {"id": "ce_9400010", "base_icon_id": "ce_9400010", "entity_id": "ce_9400010", "asset_type": "ce", "name": "黑之圣杯"},
                    ]
                },
            },
        }
        new_idx = {
            "index_version": "20261225.2",
            "partitions": {
                "servant_square": {
                    "rows": [
                        {"id": "svt_504500_asc1", "base_icon_id": "svt_504500_asc1", "entity_id": "svt_504500", "asset_type": "ascension", "name": "阿尔托莉雅·卡斯特"},
                        {"id": "svt_504500_cos504510", "base_icon_id": "svt_504500_cos504510", "entity_id": "svt_504500", "asset_type": "costume", "name": "阿尔托莉雅·卡斯特"},
                        {"id": "svt_704700_asc1", "base_icon_id": "svt_704700_asc1", "entity_id": "svt_704700", "asset_type": "ascension", "name": "阿尔托莉雅·卡斯特〔Berserker〕"},
                    ]
                },
                "ce_square": {
                    "rows": [
                        {"id": "ce_9400010", "base_icon_id": "ce_9400010", "entity_id": "ce_9400010", "asset_type": "ce", "name": "黑之圣杯"},
                        {"id": "ce_9403520", "base_icon_id": "ce_9403520", "entity_id": "ce_9403520", "asset_type": "ce", "name": "迦勒底午茶时光"},
                    ]
                },
            },
        }
        diff = build_index.diff_catalog_entities(prev_idx, new_idx)
        self.assertEqual(diff["servants"], [("svt_704700", "阿尔托莉雅·卡斯特〔Berserker〕")])
        self.assertEqual(diff["costumes"], [("svt_504500_cos504510", "阿尔托莉雅·卡斯特")])
        self.assertEqual(diff["ces"], [("ce_9403520", "迦勒底午茶时光")])

        pinned = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        notes = build_index.render_release_notes_zh(
            pinned_manifest=pinned,
            result={"index_version": "20261225.2", "zip_name": "test.zip", "zip_mb": 4.22, "total_vectors": 17698, "sanity": {}},
            new_index_manifest=new_idx,
            prev_manifest={"index": {"version": "20261224.1"}},
            prev_index_manifest=prev_idx,
        )
        self.assertIn("https://github.com/chaldea-center/chaldea-data", notes)
        self.assertIn("新增从者", notes)
        self.assertIn("svt_704700", notes)
        self.assertIn("新增灵衣", notes)
        self.assertIn("新增概念礼装", notes)
        self.assertIn("ce_9403520", notes)


if __name__ == "__main__":
    unittest.main()
