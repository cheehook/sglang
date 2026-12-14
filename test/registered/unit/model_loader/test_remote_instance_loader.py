"""Unit tests for RemoteInstanceModelLoader construction - no server, no weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    RemoteInstanceWeightLoaderBackend,
    _blocks_cover,
    _collect_weight_blocks,
    _weight_spans,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

EXTRA_CONFIG = {"enable_multithread_load": True, "num_threads": 64}

# ServerArgs forwards the backend as a plain str, so every case covers both that
# and the enum member; the loader's comparison holds only via the str mixin.
MODELEXPRESS_BACKENDS = (
    RemoteInstanceWeightLoaderBackend.MODELEXPRESS,
    "modelexpress",
)
OTHER_BACKENDS = (
    RemoteInstanceWeightLoaderBackend.NCCL,
    "nccl",
    RemoteInstanceWeightLoaderBackend.TRANSFER_ENGINE,
    "transfer_engine",
)
ALL_BACKENDS = MODELEXPRESS_BACKENDS + OTHER_BACKENDS


def _load_config(backend, extra_config=None):
    return LoadConfig(
        load_format=LoadFormat.REMOTE_INSTANCE,
        model_loader_extra_config=extra_config or {},
        remote_instance_weight_loader_backend=backend,
    )


class TestRemoteInstanceModelLoaderExtraConfig(CustomTestCase):
    def test_modelexpress_backend_accepts_extra_config(self):
        for backend in MODELEXPRESS_BACKENDS:
            with self.subTest(backend=backend):
                loader = loader_mod.RemoteInstanceModelLoader(
                    _load_config(backend, EXTRA_CONFIG)
                )
                # ModelExpress hands the extra config to the DefaultModelLoader
                # it falls back to, so it must survive construction unmodified.
                self.assertEqual(
                    loader.load_config.model_loader_extra_config, EXTRA_CONFIG
                )

    def test_modelexpress_backend_rejects_unknown_extra_config_key(self):
        for backend in MODELEXPRESS_BACKENDS:
            with self.subTest(backend=backend):
                with self.assertRaises(ValueError):
                    loader_mod.RemoteInstanceModelLoader(
                        _load_config(backend, {"num_thread": 64})
                    )

    def test_other_backends_reject_extra_config(self):
        for backend in OTHER_BACKENDS:
            with self.subTest(backend=backend):
                with self.assertRaises(ValueError):
                    loader_mod.RemoteInstanceModelLoader(
                        _load_config(backend, EXTRA_CONFIG)
                    )

    def test_all_backends_construct_without_extra_config(self):
        for backend in ALL_BACKENDS:
            with self.subTest(backend=backend):
                loader = loader_mod.RemoteInstanceModelLoader(_load_config(backend))
                self.assertFalse(loader.load_config.model_loader_extra_config)


class TestRemoteInstanceTransferEngineRole(CustomTestCase):
    def test_each_runner_loads_the_seed_weights_of_its_own_role(self):
        loader = loader_mod.RemoteInstanceModelLoader(
            LoadConfig(
                load_format=LoadFormat.REMOTE_INSTANCE,
                remote_instance_weight_loader_backend=RemoteInstanceWeightLoaderBackend.TRANSFER_ENGINE,
                remote_instance_weight_loader_transfer_engine=object(),
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                tp_rank=1,
            )
        )
        for is_draft_model, role in ((False, "target"), (True, "draft")):
            with self.subTest(role=role):
                queried = []
                with (
                    patch.object(loader_mod, "_get_quantization_config"),
                    patch.object(
                        loader_mod,
                        "_initialize_model",
                        return_value=torch.nn.Linear(1, 1),
                    ),
                    patch.object(loader_mod, "register_memory_region"),
                    patch.object(
                        loader_mod,
                        "get_remote_instance_transfer_engine_info_per_rank",
                        side_effect=lambda *args: queried.append(args),
                    ),
                ):
                    with self.assertRaises(RuntimeError):
                        loader.load_model(
                            model_config=SimpleNamespace(
                                is_draft_model=is_draft_model, dtype=torch.float32
                            ),
                            device_config=SimpleNamespace(device="cpu"),
                        )
                self.assertEqual(queried, [("http://127.0.0.1:30000", 1, role)])


def _fake_model(*, device_type, weights):
    # What _collect_weight_blocks reads from each parameter, on a device this host need not have.
    params = {
        name: SimpleNamespace(
            device=torch.device(device_type),
            data_ptr=lambda address=address: address,
            numel=lambda numel=numel: numel,
            element_size=lambda element_size=element_size: element_size,
        )
        for name, (address, numel, element_size) in weights.items()
    }
    return SimpleNamespace(
        named_parameters=lambda: iter(params.items()),
        parameters=lambda: iter(params.values()),
    )


def _allocator_snapshot(*blocks):
    return [
        {
            "blocks": [
                {"address": a, "size": s, "state": "active_allocated"}
                for a, s in blocks
            ]
        }
    ]


class TestCollectWeightBlocks(CustomTestCase):
    def test_xpu_weights_use_the_xpu_allocator_snapshot(self):
        """Weights on an Intel GPU must be found through the XPU allocator, not the CUDA one."""
        model = _fake_model(device_type="xpu", weights={"w": (0x2000, 64, 2)})
        with (
            patch.object(
                torch.xpu.memory,
                "memory_snapshot",
                return_value=_allocator_snapshot((0x2000, 512)),
            ) as xpu_snapshot,
            patch.object(torch.cuda.memory, "memory_snapshot") as cuda_snapshot,
        ):
            _, blocks = _collect_weight_blocks(model)
        xpu_snapshot.assert_called_once()
        cuda_snapshot.assert_not_called()
        self.assertEqual(blocks, [(0x2000, 512)])

    def test_cuda_weights_merge_contiguous_allocator_blocks(self):
        model = _fake_model(
            device_type="cuda", weights={"w0": (0x1000, 256, 2), "w1": (0x1200, 128, 2)}
        )
        with patch.object(
            torch.cuda.memory,
            "memory_snapshot",
            return_value=_allocator_snapshot((0x1000, 512), (0x1200, 512)),
        ):
            _, blocks = _collect_weight_blocks(model)
        self.assertEqual(blocks, [(0x1000, 1024)])

    def test_snapshot_missing_a_weight_falls_back_to_weight_spans(self):
        model = _fake_model(
            device_type="cuda", weights={"w0": (0x1000, 256, 2), "w1": (0x9000, 128, 2)}
        )
        with patch.object(
            torch.cuda.memory,
            "memory_snapshot",
            return_value=_allocator_snapshot((0x1000, 512)),
        ):
            weight_mr_dict, blocks = _collect_weight_blocks(model)
        self.assertEqual(blocks, [(0x1000, 512), (0x9000, 256)])
        self.assertTrue(_blocks_cover(blocks=blocks, weight_mr_dict=weight_mr_dict))

    def test_device_without_allocator_snapshot_registers_every_weight(self):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
        weight_mr_dict, blocks = _collect_weight_blocks(model)
        self.assertEqual(len(weight_mr_dict), 4)
        self.assertTrue(_blocks_cover(blocks=blocks, weight_mr_dict=weight_mr_dict))

    def test_weight_spans_merge_touching_and_overlapping_spans(self):
        weights = {
            "a": (1000, 10, 2),
            "b": (1020, 5, 2),
            "c": (5000, 4, 4),
            "d": (1025, 2, 2),
        }
        self.assertEqual(_weight_spans(weights), [(1000, 30), (5000, 16)])


if __name__ == "__main__":
    unittest.main()
