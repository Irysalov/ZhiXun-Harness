"""检查论文网络对照实验的因果窗口和产物复现。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from simulator.c_paper_networks import (causal_windows, load_checkpoint,
                                        new_network, save_checkpoint)
from simulator.experiments import grouped_arrival_batches, load_public


class PaperNetworkTests(unittest.TestCase):
    """保证跨设备不串行、未来信息不进入窗口，且模型权重可恢复。"""

    def test_causal_windows_are_device_local(self):
        """未来行改值不影响过去，另一台发动机也不会提供历史。"""
        rows = [{"id": f"fd001_train_u001_c{cycle:03d}"} for cycle in range(1, 32)]
        rows.append({"id": "fd001_train_u002_c001"})
        values = np.arange(32, dtype=np.float32).reshape(-1, 1)
        windows, complete = causal_windows(rows, values)
        self.assertFalse(complete[28])
        self.assertTrue(complete[29])
        self.assertEqual(windows[-1, :, 0].tolist(), [31.0] * 30)
        altered = values.copy()
        altered[30] = 9999
        after, _ = causal_windows(rows, altered)
        np.testing.assert_array_equal(windows[29], after[29])

    def test_checkpoint_roundtrip(self):
        """保存和读取后两种网络的同一输入必须得到相同预测。"""
        for architecture, width in (("cnn", 14), ("blstm", 30)):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as folder:
                network = new_network(architecture)
                network.eval()
                inputs = torch.ones((2, 30, width))
                with torch.no_grad():
                    expected = network(inputs).numpy()
                checkpoint = Path(folder) / "checkpoint.npz"
                save_checkpoint(checkpoint, network,
                                {"architecture": architecture, "seed": 42})
                restored, metadata = load_checkpoint(checkpoint)
                restored.eval()
                with torch.no_grad():
                    actual = restored(inputs).numpy()
                self.assertEqual(metadata["architecture"], architecture)
                np.testing.assert_array_equal(expected, actual)

    def test_hidden_engines_never_arrive(self):
        """本地封存折的完整发动机不能出现在十轮公开下发中。"""
        _, _, available, hidden = load_public("C", 6, 20261123, "task-grouped")
        batches = grouped_arrival_batches("C", available, 20261123, 6)
        visible_ids = {row["id"] for batch in batches for row in batch}
        hidden_ids = {row["id"] for row in hidden}
        self.assertEqual(visible_ids, {row["id"] for row in available})
        self.assertFalse(visible_ids & hidden_ids)
        self.assertFalse({identity.rsplit("_c", 1)[0] for identity in visible_ids} &
                         {identity.rsplit("_c", 1)[0] for identity in hidden_ids})


if __name__ == "__main__":
    unittest.main()
