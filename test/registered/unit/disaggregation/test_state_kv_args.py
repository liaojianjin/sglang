import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation import utils
from sglang.srt.disaggregation.utils import setup_state_kv_args
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class FakeSWAKVPool(BaseSWAKVPool):
    def __init__(self, buf_infos):
        self.buf_infos = buf_infos

    def register_mapping(self, full_to_swa_index_mapping: torch.Tensor) -> None:
        pass

    def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor) -> torch.Tensor:
        return kv_indices

    def get_state_buf_infos(self):
        return self.buf_infos

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError()

    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        raise NotImplementedError()

    def get_kv_buffer(self, layer_id: int):
        raise NotImplementedError()

    def set_kv_buffer(self, layer, loc, cache_k, cache_v) -> None:
        raise NotImplementedError()


class FakeConcreteSWAKVPool(FakeSWAKVPool, SWAKVPool):
    def __init__(self, full_buf_infos, swa_buf_infos):
        self.full_buf_infos = full_buf_infos
        self.buf_infos = swa_buf_infos

    def get_contiguous_buf_infos(self):
        return self.full_buf_infos


class TestSetupStateKVArgs(unittest.TestCase):
    def test_draft_swa_uses_separate_state_component(self):
        kv_args = SimpleNamespace()
        target_pool = FakeSWAKVPool(([11, 12], [100, 200], [4, 4]))
        draft_pool = FakeSWAKVPool(([21], [300], [8]))

        setup_state_kv_args(kv_args, target_pool, draft_pool)

        self.assertEqual(kv_args.state_types, [StateType.SWA, StateType.DRAFT_SWA])
        self.assertEqual(kv_args.state_data_ptrs, [[11, 12], [21]])
        self.assertEqual(kv_args.state_data_lens, [[100, 200], [300]])
        self.assertEqual(kv_args.state_item_lens, [[4, 4], [8]])

    def test_mla_target_draft_swa_splits_full_and_swa_components(self):
        kv_args = SimpleNamespace()
        target_pool = FakeSWAKVPool(([11], [100], [4]))
        draft_pool = FakeConcreteSWAKVPool(
            ([21, 22], [200, 200], [8, 8]),
            ([31, 32], [300, 300], [16, 16]),
        )

        with patch.object(utils, "is_mla_backend", return_value=True):
            setup_state_kv_args(kv_args, target_pool, draft_pool)

        self.assertEqual(
            kv_args.state_types,
            [StateType.SWA, StateType.DRAFT_FULL, StateType.DRAFT_SWA],
        )
        self.assertEqual(kv_args.state_data_ptrs, [[11], [21, 22], [31, 32]])


if __name__ == "__main__":
    unittest.main()
