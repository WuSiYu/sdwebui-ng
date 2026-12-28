"""Unit tests for StudioQueueManager (multi-task enqueue, cancel, reconnect recovery) and Favorites toggle."""

from __future__ import annotations

from pathlib import Path
import tempfile
import threading
import time
import unittest

from PIL import Image

from sdwebui_ng.config import EngineOptions
from sdwebui_ng.engine.pipeline import GenerationResult, GenerationState, Txt2ImgParams
from sdwebui_ng.engine.queue import StudioQueueManager
from sdwebui_ng.ui.image_browser import ImageBrowserIndex


class _DummyPipeline:
    def __init__(self, delay_sec: float = 0.04) -> None:
        self.delay_sec = delay_sec
        self.state = GenerationState()
        self.calls: list[str] = []

    def txt2img(self, p: Txt2ImgParams) -> GenerationResult:
        self.state.busy = True
        self.state.job_id += 1
        self.state.sampling_steps = p.steps
        self.state.sampling_step = p.steps
        try:
            time.sleep(self.delay_sec)
            self.calls.append(p.prompt)
            im = Image.new("RGB", (64, 64), color=(120, 140, 180))
            return GenerationResult(
                images=[im],
                infotexts=[f"{p.prompt}\nSteps: {p.steps}, Seed: 42"],
                seeds=[42],
                saved_paths=[],
                elapsed_sec=self.delay_sec,
                timings_ms={"unet_ms": 12.0, "vae_and_dma_ms": 3.0},
            )
        finally:
            self.state.busy = False


class TestQueueAndFavorites(unittest.TestCase):
    def test_favorite_toggle_and_no_samefile_error_in_favorites_tab(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_root = Path(td) / "outputs"
            t2i_dir = out_root / "txt2img-images" / "2026-12-28"
            t2i_dir.mkdir(mode=0o755, parents=True)
            img_path = t2i_dir / "00001-test.png"
            Image.new("RGB", (32, 32), (10, 20, 30)).save(img_path)

            opts = EngineOptions(outputs_dir=str(out_root), legacy_outputs_dir=str(Path(td) / "none"))
            ib = ImageBrowserIndex(opts)

            self.assertFalse(ib.is_favorite(img_path))

            # 1. Favorite from txt2img path
            fav1, _msg1 = ib.toggle_favorite(str(img_path))
            self.assertTrue(fav1)
            self.assertTrue(ib.is_favorite(img_path))
            fav_copy = out_root / "favorites" / "00001-test.png"
            self.assertTrue(fav_copy.is_file())

            # "New: All" should deduplicate so 00001-test.png only appears once
            _items_all, paths_all, *_ = ib.query_page(source="New: All")
            self.assertEqual(len(paths_all), 1)

            # 2. Unfavorite by clicking directly on the path inside `outputs/favorites/` (previously threw 500 SameFileError!)
            fav2, _msg2 = ib.toggle_favorite(str(fav_copy))
            self.assertFalse(fav2)
            self.assertFalse(ib.is_favorite(img_path))
            self.assertFalse(fav_copy.exists())
            # Original image in txt2img-images must remain untouched!
            self.assertTrue(img_path.is_file())

            # 3. Re-favorite, then delete original image with default (`also_delete_favorite=False`)
            # -> original is deleted, while favorites copy MUST be preserved!
            ib.toggle_favorite(str(img_path))
            self.assertTrue(fav_copy.is_file())
            ib.delete_image(str(img_path))
            self.assertFalse(img_path.exists())
            self.assertTrue(fav_copy.is_file())

            # 4. Recreate original image, delete with `also_delete_favorite=True`
            # -> BOTH original and favorites copy must be deleted!
            Image.new("RGB", (32, 32), (10, 20, 30)).save(img_path)
            self.assertTrue(ib.is_favorite(img_path))
            ib.delete_image(str(img_path), also_delete_favorite=True)
            self.assertFalse(img_path.exists())
            self.assertFalse(fav_copy.exists())

    def test_queue_enqueue_cancel_and_reconnect_snapshot(self) -> None:
        gate = threading.Event()

        class _GatedPipeline(_DummyPipeline):
            def txt2img(self, p: Txt2ImgParams) -> GenerationResult:
                if p.prompt == "first":
                    gate.wait(timeout=2.0)
                return super().txt2img(p)

        pipe = _GatedPipeline(delay_sec=0.01)
        qm = StudioQueueManager(
            lambda: pipe,  # type: ignore[arg-type]
            lambda res, seed: [
                {
                    "url": "/fake.png",
                    "thumb_url": "/fake_t.webp",
                    "path": "",
                    "filename": "fake.png",
                    "seed": seed,
                    "infotext": res.infotexts[0],
                    "width": 64,
                    "height": 64,
                    "is_favorite": False,
                }
            ],
        )

        r1 = qm.enqueue("txt2img", Txt2ImgParams(prompt="first", steps=10), "first")
        time.sleep(0.02)  # let worker pick up task 1
        r2 = qm.enqueue("txt2img", Txt2ImgParams(prompt="second_cancel", steps=10), "second_cancel")
        r3 = qm.enqueue("txt2img", Txt2ImgParams(prompt="third_keep", steps=10), "third_keep")

        snap_mid = qm.snapshot(after_task=0)
        self.assertIsNotNone(snap_mid["active_task"])
        self.assertEqual(snap_mid["active_task"]["task_id"], r1["task_id"])
        self.assertEqual(snap_mid["queued_count"], 2)

        # Cancel task #2 while task #1 is running
        c_res = qm.cancel(task_id=r2["task_id"])
        self.assertEqual(c_res["removed"], 1)
        self.assertEqual(c_res["queue"]["queued_count"], 1)

        # Release task #1 and wait for task #3 to finish
        gate.set()
        deadline = time.time() + 2.0
        while time.time() < deadline:
            s = qm.snapshot(after_task=0, include_latest_by_mode=True)
            if s["last_finished_task_id"] == r3["task_id"] and s["active_task"] is None:
                break
            time.sleep(0.01)

        final_snap = qm.snapshot(after_task=0, include_latest_by_mode=True)
        self.assertEqual(pipe.calls, ["first", "third_keep"])
        self.assertEqual(len(final_snap["finished_tasks"]), 2)
        self.assertIn("txt2img", final_snap["latest_completed"])
        self.assertEqual(final_snap["latest_completed"]["txt2img"]["task_id"], r3["task_id"])


if __name__ == "__main__":
    unittest.main()
