import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import huggingface_hub.constants as hf_constants

from app.whisper_setup import _huggingface_online_mode, install_whisper_model_with_progress


class HuggingFaceOnlineModeTests(unittest.TestCase):
    def test_online_mode_overrides_cached_offline_flag_and_restores_it(self):
        previous_constant = hf_constants.HF_HUB_OFFLINE
        with patch.dict(
            os.environ,
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_DISABLE_TELEMETRY": "0",
            },
        ):
            with _huggingface_online_mode():
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "0")
                self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")
                self.assertFalse(hf_constants.HF_HUB_OFFLINE)
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
            self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "0")
            self.assertEqual(hf_constants.HF_HUB_OFFLINE, previous_constant)

    def test_selected_model_download_uses_online_hub_even_when_app_started_offline(self):
        import huggingface_hub

        ctx = Mock()
        ctx.check.return_value = None
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)

            def fake_snapshot_download(**kwargs):
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
                self.assertFalse(hf_constants.HF_HUB_OFFLINE)
                self.assertFalse(kwargs["local_files_only"])
                Path(kwargs["local_dir"]).mkdir(parents=True, exist_ok=True)

            with patch.dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1"):
                with patch("app.whisper_setup.MODEL_ROOT", model_root), \
                     patch("app.whisper_setup.model_files_present", side_effect=[False, True]), \
                     patch("app.whisper_setup.migrate_legacy_whisper_model", return_value=False), \
                     patch.object(huggingface_hub, "snapshot_download", side_effect=fake_snapshot_download):
                    install_whisper_model_with_progress("tiny", ctx)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")


if __name__ == "__main__":
    unittest.main()
