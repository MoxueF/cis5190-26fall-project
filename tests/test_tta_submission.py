import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from PIL import Image

from scripts.inference_scaling.build_submission import reference_sources
from scripts.inference_scaling.submission import model, preprocess


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with patch.object(model, "SaladEncoder", torch.nn.Identity):
            self.net = model.Model(reference_count=49)

    def test_submission_configuration(self):
        self.assertEqual(model.RESOLUTIONS, (518,))
        self.assertEqual(model.PANORAMA_WEIGHT, 1.0)
        self.assertEqual(model.HEAD, "hybrid")
        self.assertEqual((model.CLUSTER_K, model.TOP_K), (20, 5))

    def test_input_order_and_single_518_pass(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ):
            root = Path(tmp)
            Image.new("RGB", (48, 32), "red").save(root / "b.png")
            Image.new("RGB", (36, 40), "blue").save(root / "a.png")
            csv = root / "metadata.csv"
            csv.write_text(
                "file_name,Latitude,Longitude\nb.png,1,2\na.png,3,4\n",
                encoding="utf-8",
            )
            images, gps = preprocess.prepare_data(csv)
        self.assertEqual(images.shape, (2, 3, 224, 224))
        self.assertEqual(images.dtype, torch.uint8)
        self.assertEqual(images[:, 0, 0, 0].tolist(), [255, 0])
        self.assertEqual(gps.tolist(), [[1, 2], [3, 4]])
        with (
            patch.object(self.net.encoder, "forward", wraps=self.net.encoder.forward) as encode,
            patch.object(self.net, "locate", return_value=gps),
        ):
            self.net.predict(list(images))
        encode.assert_called_once()
        self.assertEqual(encode.call_args.args[0].shape, (2, 3, 518, 518))

    def test_panorama_contributes_only_its_best_view(self):
        self.net.reference_source[:48] = 0
        self.net.reference_source[48] = 1
        self.net.reference_xy[:48] = 10
        self.net.reference_xy[48] = 20
        scores = torch.zeros(1, 49)
        scores[0, [0, 17, 48]] = torch.tensor([0.75, 1.0, 0.5])
        top, xy, factor = self.net._candidates(scores)
        self.assertEqual(top.tolist(), [[1.0, 0.5]])
        self.assertEqual(xy.tolist(), [[[10, 10], [20, 20]]])
        self.assertEqual(factor.tolist(), [[1, 1]])

    def test_cluster_includes_40_meters_and_excludes_distant_match(self):
        scores = torch.ones(1, 3)
        xy = torch.tensor([[[0.0, 0.0], [40.0, 0.0], [80.1, 0.0]]])
        result = self.net._cluster_vote(scores, xy, torch.ones_like(scores))
        torch.testing.assert_close(result, torch.tensor([[20.0, 0.0]]))

    def test_hybrid_averages_offsets_before_gps_conversion(self):
        net = self.net
        net.reference_features_518.zero_()
        net.reference_source.zero_()
        net.reference_xy.zero_()
        net.meters_per_degree.copy_(torch.tensor([2.0, 4.0]))
        net.origin_degrees.copy_(torch.tensor([10.0, -20.0]))
        with (
            patch.object(net, "_cluster_vote", return_value=torch.tensor([[2.0, 8.0]])),
            patch.object(net, "_top_k", return_value=torch.tensor([[6.0, 16.0]])),
        ):
            result = net.locate(torch.zeros(1, model.FEATURE_DIM))
        self.assertEqual(result.tolist(), [[12.0, -17.0]])

    def test_region_selection_precedes_coordinate_weighting(self):
        scores = torch.tensor([[1.0, 0.999]])
        xy = torch.tensor([[[0., 0.], [100., 0.]]])
        factor = torch.tensor([[1., 1.05]])
        torch.testing.assert_close(self.net._cluster_vote(scores, xy, factor), xy[:, 0])

    def test_final_pack_and_rejection_of_extra_photos(self):
        views = []
        for source in range(583):
            panorama = source < 84
            for _ in range(48 if panorama else 1):
                views.append({"source": str(source), "view": str(len(views)),
                              "image_type": "panorama" if panorama else "photo"})
        sources = reference_sources(views)
        self.assertEqual(sources.shape, (4531,))
        self.assertEqual(sources.unique().numel(), 583)
        views.append({"source": "583", "view": "4531", "image_type": "photo"})
        with self.assertRaisesRegex(ValueError, "84 panoramas"):
            reference_sources(views)
