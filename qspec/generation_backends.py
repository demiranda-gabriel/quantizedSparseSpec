"""A1 model runners, imported only after data preparation and resume checks."""

import time

from qspec.generation import Generated


class HFBackend:
    def __init__(self, model_path, base_path, tokenizer, args, context):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("HF generation needs the assigned GPU; use --dry-run on login")
        # Dense reconstructed weights use the original architecture, without
        # accidentally re-enabling compressed-tensors hooks from export metadata.
        config = AutoConfig.from_pretrained(base_path, local_files_only=True)
        if context > config.max_position_embeddings:
            raise ValueError("Prompt plus output cap exceeds the model's configured context")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, config=config, local_files_only=True, torch_dtype=torch.bfloat16,
            device_map={"": args.device}, attn_implementation="sdpa",
        ).eval()
        self.args = args
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = {eos} if isinstance(eos, int) else set(eos or [tokenizer.eos_token_id])
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = min(self.eos_ids)

    def generate(self, prompt_ids, seed):
        import torch
        from transformers import set_seed
        set_seed(seed)
        inputs = torch.tensor([prompt_ids], dtype=torch.long, device=self.model.device)
        mask = torch.ones_like(inputs)
        cuda = self.model.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            output = self.model.generate(
                input_ids=inputs, attention_mask=mask, max_new_tokens=self.args.max_new_tokens,
                do_sample=True, temperature=self.args.temperature, top_p=self.args.top_p,
                top_k=self.args.top_k, repetition_penalty=1.0, use_cache=True,
                pad_token_id=self.pad_id, eos_token_id=sorted(self.eos_ids),
            )
        if cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        ids = output[0, len(prompt_ids):].tolist()
        reason = "stop" if ids and ids[-1] in self.eos_ids else "length"
        if reason == "length" and len(ids) != self.args.max_new_tokens:
            raise RuntimeError("HF generation stopped before EOS or the requested token cap")
        return Generated(ids, reason, elapsed)


class VLLMBackend:
    def __init__(self, model_path, base_path, tokenizer, args, context):
        import torch
        from vllm import LLM
        if not torch.cuda.is_available():
            raise RuntimeError("vLLM generation needs the assigned GPU; use --dry-run on login")
        self.llm = LLM(
            model=str(model_path), tokenizer=str(base_path), dtype="bfloat16",
            max_model_len=context, gpu_memory_utilization=args.gpu_memory_utilization,
            seed=args.seed, trust_remote_code=False, max_num_seqs=args.batch_size,
        )
        self.args = args

    def generate(self, prompt_ids, seed):
        return self.generate_batch([prompt_ids], [seed])[0]

    def generate_batch(self, prompt_ids_batch, seeds):
        import torch
        from vllm import SamplingParams
        if not prompt_ids_batch or len(prompt_ids_batch) != len(seeds):
            raise ValueError("Batch prompts and seeds must have the same positive length")
        sampling = [SamplingParams(
            n=1, temperature=self.args.temperature, top_p=self.args.top_p,
            top_k=self.args.top_k, repetition_penalty=1.0, max_tokens=self.args.max_new_tokens,
            seed=seed, skip_special_tokens=False,
        ) for seed in seeds]
        torch.cuda.synchronize()
        started = time.perf_counter()
        requests = self.llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids_batch], sampling, use_tqdm=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if len(requests) != len(prompt_ids_batch) or any(not r.finished or len(r.outputs) != 1 for r in requests):
            raise RuntimeError("Expected one completed single-sample output per vLLM request")
        # Amortized service time sums back to the chunk's actual elapsed time.
        # This is a throughput accounting quantity, not per-request latency.
        return [Generated(list(r.outputs[0].token_ids), r.outputs[0].finish_reason,
                          elapsed / len(requests)) for r in requests]
