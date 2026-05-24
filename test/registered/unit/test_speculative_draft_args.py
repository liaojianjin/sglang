import unittest

from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.draft_utils import make_draft_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase


register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSpeculativeDraftArgs(CustomTestCase):
    def test_draft_kv_cache_dtype_override_does_not_mutate_target_args(self):
        server_args = ServerArgs(
            model_path="target",
            page_size=256,
            kv_cache_dtype="fp8_e4m3",
            speculative_algorithm="EAGLE3",
            speculative_draft_model_path="draft",
            speculative_draft_attention_backend="fa4",
            speculative_draft_kv_cache_dtype="bfloat16",
        )

        draft_args = make_draft_server_args(server_args)

        self.assertIsNot(draft_args, server_args)
        self.assertEqual(server_args.kv_cache_dtype, "fp8_e4m3")
        self.assertEqual(draft_args.kv_cache_dtype, "bfloat16")
        self.assertEqual(server_args.page_size, 256)
        self.assertEqual(draft_args.page_size, 256)
        self.assertEqual(draft_args.speculative_draft_attention_backend, "fa4")

    def test_missing_draft_kv_cache_dtype_keeps_target_dtype(self):
        server_args = ServerArgs(
            model_path="target",
            kv_cache_dtype="fp8_e4m3",
            speculative_algorithm="EAGLE",
            speculative_draft_model_path="draft",
        )

        draft_args = make_draft_server_args(server_args)

        self.assertEqual(draft_args.kv_cache_dtype, "fp8_e4m3")

    def test_explicit_draft_page_size_override_does_not_mutate_target_args(self):
        server_args = ServerArgs(
            model_path="target",
            page_size=256,
            speculative_algorithm="EAGLE",
            speculative_draft_model_path="draft",
            speculative_draft_page_size=64,
        )

        draft_args = make_draft_server_args(server_args)

        self.assertEqual(server_args.page_size, 256)
        self.assertEqual(draft_args.page_size, 64)

    def test_draft_page_size_must_divide_target_page_size(self):
        server_args = ServerArgs(
            model_path="target",
            page_size=256,
            speculative_algorithm="EAGLE",
            speculative_draft_model_path="draft",
            speculative_draft_page_size=96,
        )

        with self.assertRaisesRegex(ValueError, "must divide the target page_size"):
            make_draft_server_args(server_args)


if __name__ == "__main__":
    unittest.main()
