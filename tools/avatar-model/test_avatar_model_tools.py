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
        self.assertEqual(m["schemaVersion"], 2)
        self.assertEqual(m["model"]["hfRepo"], "heptagon196/fgaa-models")
        self.assertEqual(m["model"]["hfTag"], "icon-embed-v2.0.0")
        self.assertEqual(len(m["model"]["hfRevision"]), 40)
        self.assertEqual(m["model"]["bytes"], 6626668)
        self.assertEqual(len(m["model"]["sha256"]), 64)
        self.assertEqual(m["model"]["input"]["width"], 128)
        self.assertEqual(m["model"]["output"]["embeddingDim"], 128)
        self.assertEqual(
            set(m["index"]["partitions"].keys()),
            {"servant_square", "ce_square", "ce_strip", "servant_status", "servant_command"},
        )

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


if __name__ == "__main__":
    unittest.main()
