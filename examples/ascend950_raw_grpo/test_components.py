"""CPU tests of the assembled source, using synthetic operands and recording actors."""
import ast
import importlib.util
import logging
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "runtime/slime"
sys.path.insert(0, str(SRC))


def source_function(path, name, namespace):
    node = next(n for n in ast.parse((SRC / path).read_text()).body if getattr(n, 'name', '') == name)
    exec(compile(ast.Module([node], []), str(path), 'exec'), namespace)
    return namespace[name]


def test_loop(arm):
    events = []
    class Recorder:
        def __getattr__(self, name):
            def record(*a, **kw):
                events.append((name,*a))
            record.remote = record
            return record
    actors = Recorder()
    start = 0 if arm == 'continuous' else 10
    args = NS(offload_rollout=True, offload_train=True, check_weight_update_equal=False, num_rollout=20,
              eval_interval=20, skip_eval_before_train=False, start_rollout_id=start, use_critic=False,
              save_interval=10, rollout_global_dataset=True)
    noop = lambda *a, **kw: None
    train = source_function('train.py', 'train', dict(
        ray=NS(get=lambda x:x), configure_logger=noop, create_placement_groups=lambda a:{'rollout':1},
        create_rollout_manager=lambda *a:(actors,None), init_tracking=noop, update_tracking_open_metrics=noop,
        create_training_models=lambda *a:(actors,None), finish_tracking=noop,
        should_run_periodic_action=source_function('slime/utils/misc.py','should_run_periodic_action',{})))
    train(args)
    for name, expected in [('async_train',list(range(start,20))),('eval',[0,19] if start==0 else [19]),
                           ('save_model',[9,19] if start==0 else [19])]:
        assert [e[1] for e in events if e[0]==name] == expected
    calls = [e[0] for e in events]
    assert calls.count('offload') == 20-start
    assert calls.count('onload_kv') == calls.count('update_weights') == 21-start
    argv = shlex.split(subprocess.check_output(['bash', 'run.sh', arm, '--print'],cwd=ROOT,text=True))
    assert argv[0] == 'runtime/slime/train.py'
    for opt, expected in {'--num-rollout':'20','--global-batch-size':'32','--rollout-batch-size':'8',
                          '--n-samples-per-prompt':'4','--sglang-device':'npu'}.items():
        assert argv[argv.index(opt)+1] == expected
    offset=argv.index('--sglang-cuda-graph-bs-decode')+1
    assert list(map(int,argv[offset:offset+9]))==[1,2,4,8,16,32,64,128,256]
    assert ('--ckpt-step' in argv) == (start==10)
    print(f'{arm} original driver schedule and launcher passed')


def test_device():
    from slime.ray.accelerator import actor_resources, ascend_local_id
    with patch.dict(os.environ, SLIME_ASCEND_950="1", ASCEND_RT_VISIBLE_DEVICES="5"):
        assert actor_resources(0.4)=={'num_gpus':0,'resources':{'NPU':0.4}}
        assert ascend_local_id(5)==ascend_local_id(0)==0
        try:
            ascend_local_id(3)
        except ValueError:
            pass
        else:
            raise AssertionError('accepted unassigned id')
    with patch.dict(os.environ, SLIME_ASCEND_950="0"):
        assert actor_resources(0.2)=={'num_gpus':0.2}
    print('Ray resource fractions and device-id mapping passed')


def test_policy():
    import torch
    from slime.utils.ppo_utils import compute_policy_loss
    import math
    ratios = [0.6,1.,1.5]*2
    kl = torch.tensor([-math.log(x) for x in ratios], dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([1.]*3+[-1.]*3, dtype=torch.float64)
    loss, frac = compute_policy_loss(kl,adv,0.2,0.28)
    loss.sum().backward()
    torch.testing.assert_close(loss,kl.new_tensor([-.6,-1.,-1.28,.8,1.,1.5]))
    torch.testing.assert_close(kl.grad,kl.new_tensor([.6,1.,0.,0.,-1.,-1.5]))
    assert frac.tolist()==[0,0,1,1,0,0]
    print('original CPU policy loss, clip indicator and six autograd adjoints passed')


def test_cursor():
    from slime.rollout.data_source import RolloutDataSource
    from slime.utils.types import Sample
    from slime.utils.data import Dataset
    with tempfile.TemporaryDirectory() as d:
        args=NS(save=d,load=d,rollout_shuffle=True,rollout_global_dataset=True,n_samples_per_prompt=4,
                prompt_data=None)
        def make_source():
            s=RolloutDataSource(args)
            dataset=Dataset.__new__(Dataset)
            dataset.seed=42
            dataset.epoch_id=None
            dataset.origin_samples=[Sample(prompt=str(i),label=str(i)) for i in range(200)]
            dataset.samples=dataset.origin_samples
            dataset.shuffle(0)
            s.dataset=dataset
            return s
        source=make_source()
        for _ in range(10):
            source.get_samples(8)
        source.save(9)
        fresh=make_source()
        fresh.load(9)
        for i in range(10,20):
            a=source.get_samples(8)
            b=fresh.get_samples(8)
            rows=lambda groups:[(s.index,s.group_index,s.prompt,s.label) for g in groups for s in g]
            assert rows(a)==rows(b) and [s.index for g in b for s in g]==list(range(i*32,(i+1)*32))
    print('original shuffled data source save9 and next 320 synthetic response identities passed')


if __name__ == '__main__':
    test_loop('continuous')
    test_loop('resume')
    test_device()
    test_policy()
    test_cursor()
    from slime.rollout.rm_hub.math_utils import grade_answer_verl
    assert grade_answer_verl(r"Therefore \boxed{42}.", "42")
    assert not grade_answer_verl(r"Therefore \boxed{41}.", "42")
    from slime.utils.processing_utils import load_processor
    with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, SLIME_ASCEND_950="1"):
        (Path(d)/'config.json').write_text('{"architectures":["Qwen2ForCausalLM"],"model_type":"qwen2"}')
        assert load_processor(d) is None
    print('original math reward positive/negative and text-only loader passed')
