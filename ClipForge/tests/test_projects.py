"""Project storage regression tests."""
import tempfile
import unittest
from pathlib import Path

from app.projects import ProjectStore


class ProjectStoreTests(unittest.TestCase):
    def test_create_and_persist_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.mp4"
            source.write_bytes(b"source")
            store = ProjectStore(root / "projects")
            project = store.create("Демо проект", source, {"duration": 12.5, "width": 1920})
            self.assertEqual(project.name, "Демо проект")
            self.assertTrue((project.path / "project.json").is_file())
            loaded = store.load(project.id)
            self.assertEqual(loaded.source_path, source)
            self.assertEqual(loaded.source_info["duration"], 12.5)

    def test_clip_is_independent_and_duplicate_project(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "clip.mp4"; video.write_bytes(b"clip data")
            thumb = root / "thumb.jpg"; thumb.write_bytes(b"jpg")
            store = ProjectStore(root / "projects")
            project = store.create("Original")
            clip = project.add_clip("Клип", video, thumb_path=thumb, duration=4.5)
            self.assertNotEqual(project.clip_file(clip), video)
            duplicate = store.duplicate(project.id)
            self.assertNotEqual(duplicate.id, project.id)
            self.assertEqual(len(duplicate.clips), 1)
            self.assertTrue(duplicate.clip_file(duplicate.clips[0]).is_file())
            project.remove_clip(clip["id"])
            self.assertEqual(len(project.clips), 0)
            self.assertEqual(len(duplicate.clips), 1)

    def test_favorite_state_persists_across_project_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "clip.mp4"
            video.write_bytes(b"clip data")
            store = ProjectStore(root / "projects")
            project = store.create("Избранное")
            clip = project.add_clip("Важный момент", video)
            self.assertFalse(clip["favorite"])
            self.assertTrue(project.set_favorite(clip["id"], True))
            loaded = store.load(project.id)
            self.assertTrue(loaded.clips[0]["favorite"])
            self.assertFalse(loaded.set_favorite(clip["id"], False))
            reloaded = store.load(project.id)
            self.assertFalse(reloaded.clips[0]["favorite"])


if __name__ == "__main__":
    unittest.main()
