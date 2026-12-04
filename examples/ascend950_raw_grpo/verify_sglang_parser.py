"""CPU regression for the prepared recipe. Run with its installed provider, or pass
--provider-package /path/to/python/sglang to exercise a cached provider's real CLI.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
BUCKETS = [1, 2, 4, 8, 16, 32, 64, 128, 256]


class LegacyServerArgs:
    # v0.5.13 add_cli_args declarations (long spelling first, implicit dest).
    @staticmethod
    def add_cli_args(parser):
        parser.add_argument("--data-parallel-size", "--dp-size", type=int, default=1)
        parser.add_argument("--pipeline-parallel-size", "--pp-size", type=int, default=1)
        parser.add_argument("--expert-parallel-size", "--ep-size", "--ep", type=int, default=1)
        parser.add_argument("--enable-dp-attention", action="store_true")


class TestParser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "runtime/slime"))
        from slime.backends.sglang_utils import arguments, sglang_engine

        cls.arguments = arguments
        cls.engine = sglang_engine
        print("Parser:", arguments.__file__, "\nProvider:", sys.modules[arguments.ServerArgs.__module__].__file__,
              flush=True)

    def parse(self, argv, gpus=1):
        with patch.object(sys, "argv", ["train.py", *argv]):
            args = self.arguments.sglang_parse_args()
        args.rollout_num_gpus_per_engine = gpus
        args.rollout_external = False
        self.arguments.validate_args(args)
        return args

    def test_aliases_and_validation(self):
        arguments = self.arguments
        for provider in (arguments.ServerArgs, LegacyServerArgs):
            with self.subTest(provider=provider), patch.object(arguments, "ServerArgs", provider):
                for dp, pp, ep in (("dp-size", "pp-size", "ep-size"),
                                   ("data-parallel-size", "pipeline-parallel-size", "expert-parallel-size")):
                    argv = ["--rollout-num-gpus-per-engine", "8", f"--sglang-{dp}", "2",
                            "--sglang-enable-dp-attention", f"--sglang-{pp}", "4", f"--sglang-{ep}", "3"]
                    args = self.parse(argv, 8)
                    self.assertEqual((args.sglang_dp_size, args.sglang_pp_size, args.sglang_ep_size,
                                      args.sglang_tp_size, args.sglang_tensor_parallel_size), (2, 4, 3, 2, 2))
                with self.assertRaises(AssertionError):
                    self.parse(["--sglang-dp-size", "2"])
                with self.assertRaisesRegex(AssertionError, "divisible"):
                    self.parse(["--sglang-pp-size", "3"], 8)
                args = self.parse(["--rollout-num-gpus-per-engine", "8", "--sglang-pp-size", "4",
                                   "--sglang-pipeline-parallel-size", "2"], 8)
                self.assertEqual((args.sglang_tensor_parallel_size, args.sglang_tp_size), (4, 4))

    def test_customer_launcher_to_server(self):
        engine = self.engine
        with patch.dict(os.environ, SLIME_ASCEND_950="1", ASCEND_RT_VISIBLE_DEVICES="0"):
            for arm in ("continuous", "resume"):
                with self.subTest(arm=arm):
                    argv = shlex.split(subprocess.check_output(["bash", "run.sh", arm, "--print"],
                                                              cwd=ROOT, text=True))
                    self.assertEqual(argv[0], "runtime/slime/train.py")
                    extra = argparse.ArgumentParser(add_help=False)
                    for key in ("rollout-num-gpus-per-engine", "num-gpus-per-node", "seed"):
                        extra.add_argument("--" + key, type=int, required=True)
                    for key in ("colocate", "offload-rollout", "offload-train", "fp16", "use-rollout-routing-replay"):
                        extra.add_argument("--" + key, action="store_true")
                    extra.add_argument("--hf-checkpoint", required=True)
                    opts, _ = extra.parse_known_args(argv[1:])
                    self.assertTrue(opts.offload_train and opts.offload_rollout)
                    args = self.parse(argv[1:], opts.rollout_num_gpus_per_engine)
                    vars(args).update(vars(opts))
                    kwargs, _ = engine._compute_server_args(args, 0, "127.0.0.1:29500", 29501,
                                                          "127.0.0.1", 30000, base_gpu_id=0)
                    self.assertEqual([kwargs[k] for k in ("dp_size", "pp_size", "ep_size", "tp_size")], [1]*4)
                    for key, value in dict(cuda_graph_bs_decode=BUCKETS, device="npu", attention_backend="ascend",
                                           sampling_backend="pytorch", mem_fraction_static=0.7,
                                           enable_memory_saver=True).items():
                        self.assertEqual(kwargs[key], value, key)
                    actor = types.SimpleNamespace(server_host="127.0.0.1", server_port=30000,
                                                  node_rank=0, worker_type="regular", router_ip=None)
                    with patch.object(engine, "launch_server_process") as launch:
                        engine.SGLangEngine._init_normal(actor, kwargs)
                        launch.assert_called_once()
                        config = launch.call_args.args[0]
                        self.assertIsInstance(config, self.arguments.ServerArgs)
                        self.assertEqual(config.cuda_graph_bs_decode, BUCKETS)
                        for change in ({"cuda_graph_bs_decode": BUCKETS[:-1]}, {"enable_memory_saver": False},
                                       {"cuda_graph_backend_decode": "disabled"}):
                            with self.assertRaisesRegex(ValueError, "workload"):
                                engine.SGLangEngine._init_normal(actor, kwargs | change)
                        launch.assert_called_once()


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--provider-package", type=Path)
    opts = options.parse_args()
    if opts.provider_package:
        # Bypass unrelated model-library startup and unused router transport in
        # an offline CPU interpreter. The full provider registration and Struct
        # constructor are imported from this checkout, with no field stubs.
        package = types.ModuleType("sglang")
        package.__path__ = [str(opts.provider_package.resolve(strict=True))]
        sys.modules["sglang"] = package
        sys.modules["sglang_router"] = types.ModuleType("sglang_router")
    unittest.main(argv=[sys.argv[0]], verbosity=2)
