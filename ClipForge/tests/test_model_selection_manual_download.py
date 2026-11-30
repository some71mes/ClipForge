import ast
import unittest
from pathlib import Path


class ManualModelDownloadTests(unittest.TestCase):
    def test_selecting_model_does_not_start_download(self):
        source = (Path(__file__).resolve().parents[1] / "app" / "ui" / "workspace.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        page_class = next(
            node for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "FullVideoPage"
        )
        selected_method = next(
            node for node in page_class.body
            if isinstance(node, ast.FunctionDef) and node.name == "_selected_model_changed"
        )
        calls = [
            node for node in ast.walk(selected_method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "_download_selected_model"
        ]
        self.assertEqual(calls, [], "Model selection must not trigger model download")

    def test_download_starts_from_button_click(self):
        source = (Path(__file__).resolve().parents[1] / "app" / "ui" / "workspace.py").read_text(encoding="utf-8")
        self.assertIn('self.model_retry.clicked.connect(self._download_selected_model)', source)
        self.assertIn('self.model_retry = QPushButton("Скачать")', source)

    def test_model_page_is_scrollable_and_hides_hardware_inventory(self):
        source = (Path(__file__).resolve().parents[1] / "app" / "ui" / "workspace.py").read_text(encoding="utf-8")
        self.assertIn('scroll = QScrollArea()', source)
        self.assertIn('scroll.setWidgetResizable(True)', source)
        self.assertNotIn('Категория компьютера:', source)
        self.assertNotIn('self.hardware_label', source)
        self.assertNotIn('CPU: {facts.get', source)


if __name__ == "__main__":
    unittest.main()

class VisionSelectionAutoDownloadTests(unittest.TestCase):
    def test_selecting_uninstalled_vision_model_starts_download(self):
        source = (Path(__file__).resolve().parents[1] / "app" / "ui" / "workspace.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        page_class = next(node for node in tree.body
                          if isinstance(node, ast.ClassDef) and node.name == "FullVideoPage")
        selected_method = next(node for node in page_class.body
                               if isinstance(node, ast.FunctionDef) and node.name == "_vision_selection_changed")
        calls = [node for node in ast.walk(selected_method)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                 and node.func.attr == "_download_vision_model"]
        self.assertTrue(calls, "Selecting an uninstalled Vision model must start its download")

    def test_finish_refresh_does_not_restart_failed_download(self):
        source = (Path(__file__).resolve().parents[1] / "app" / "ui" / "workspace.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        page_class = next(node for node in tree.body
                          if isinstance(node, ast.ClassDef) and node.name == "FullVideoPage")
        finish = next(node for node in page_class.body
                      if isinstance(node, ast.FunctionDef) and node.name == "_finish_vision_download")
        called = [node.func.attr for node in ast.walk(finish) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute)]
        self.assertIn("_refresh_vision_selection_status", called)
        self.assertNotIn("_vision_selection_changed", called)
