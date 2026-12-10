"""Exercise the original sampler and adapter reload on the recovered vLLM environment."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
import vllm
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    project = Path(os.environ['BRICKICL_PROJECT'])
    base_path = project / 'models/Qwen3-0.6B'
    model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16)
    train_lora = get_peft_model(model, LoraConfig(r=32, lora_alpha=32, lora_dropout=0.,
                               task_type='CAUSAL_LM', target_modules=['q_proj', 'k_proj', 'v_proj',
                               'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
    smoke = project / 'runs/restored_grpo_v21/runtime_smoke'
    smoke.mkdir(parents=True, exist_ok=True)
    train_lora.save_pretrained(smoke)
    del train_lora, model

    spec = importlib.util.spec_from_file_location('grpo_v21', project/'RL/step9_grpo/grpo.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tok = AutoTokenizer.from_pretrained(base_path)
    sampler = module.Sampler(SimpleNamespace(start=base_path, seed=0, lora_r=32, gpu_mem=.3,
                                             max_model_len=8192, extra_parts=4), tok)
    sampler.set_adapter(smoke, 1)
    prompts = [{'k': 1, 'prompt_ids': tok.encode('a', add_special_tokens=False)}]
    result = sampler.sample(prompts, 2, 0)
    assert len(result) == 1 and len(result[0]) == 2 and all(s[2] for s in result[0])
    assert vllm.__version__ == '0.8.5.post1' and transformers.__version__ == '4.51.3'
    proof = {'vllm': vllm.__version__, 'torch': torch.__version__, 'transformers': transformers.__version__,
             'sampler_and_adapter_reload': 'passed', 'samples': 2}
    marker = project / '.env/vllm/VLLM_VERIFIED.json'
    pending = marker.with_suffix('.tmp')
    pending.write_text(json.dumps(proof, indent=2) + '\n')
    pending.replace(marker)
    print(json.dumps(proof), flush=True)


if __name__ == '__main__':
    main()
