"""TP1, single resident streaming session with native Dory last-loop KV."""
import asyncio
from collections import Counter
from pathlib import Path
from time import perf_counter

DEPTHS = (1, 2, 4)
NATIVE_VOCAB = 131072
DIGITS = (1049, 1050, 1052)
CONTROL = {r: NATIVE_VOCAB + i for i, r in enumerate(DEPTHS)}
EOS = (2, 11)
CLOSE = 13


def tokenizer(path):
    from transformers import PreTrainedTokenizerFast
    path = Path(path)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(path / "tokenizer.json"),
                                 chat_template=(path / "chat_template.jinja").read_text())
    if len(tok) != NATIVE_VOCAB or tok.add_special_tokens(
            {"additional_special_tokens": [f"<r{r}>" for r in DEPTHS]}) != 3:
        raise ValueError("Unexpected Dory checkpoint vocabulary")
    for r, digit in zip(DEPTHS, DIGITS, strict=True):
        assert tok.encode(str(r), add_special_tokens=False) == [digit]
        assert tok.encode(f"<r{r}>", add_special_tokens=False) == [CONTROL[r]]
    assert tok.encode("</think>", add_special_tokens=False) == [CLOSE]
    return tok


class Worker:
    def turn_install(self):
        model = self.get_model()
        self.turn_body = body = model.backbone
        cfg = body.config
        recurrent = body.layers[cfg.n_input_layers:cfg.n_input_layers + cfg.n_recurrent_layers]
        copies = [len(layer.mixer.attn) for layer in recurrent if layer.is_attention]
        if cfg.recurrent_kv_cache_mode != "last_loop" or set(copies) != {1}:
            raise ValueError("Turn switching requires one physical KV cache per attention layer")
        self.turn_visits = Counter()
        self.turn_positions = []

        def record(_module, args, kwargs):
            positions = args[0]
            if kwargs["loop_idx"] == 0:
                self.turn_positions.append((int(positions[0]), int(positions[-1]), positions.numel()))
            self.turn_visits[kwargs["loop_idx"]] += 1

        recurrent[0].register_forward_pre_hook(record, with_kwargs=True)
        return dict(cache_copies=copies, recurrent_layers=len(recurrent))

    def turn_select(self, depth):
        if depth not in DEPTHS:
            raise ValueError(depth)
        self.turn_body.num_loops = depth
        self.turn_visits.clear()
        self.turn_positions.clear()

    def turn_read(self):
        return dict(visits=dict(self.turn_visits), positions=list(self.turn_positions))


def verify_chunk(depth, first_position, prompt_count, sampled_count, proof):
    """Every token runs once at the selected depth and keeps the same absolute KV address."""
    cursor = first_position
    positions = proof["positions"]
    visits = {int(k): v for k, v in proof["visits"].items()}
    if visits != dict.fromkeys(range(depth), len(positions)) or not positions:
        raise RuntimeError(f"Unexpected actual recurrent passes: {proof}")
    for start, finish, n in positions:
        if start != cursor or finish != start + n - 1:
            raise RuntimeError(f"Streaming session replay or discontinuity at {cursor}: {proof}")
        cursor += n
    if cursor != first_position + prompt_count + sampled_count - 1:
        raise RuntimeError(f"Inconsistent resident KV length: {cursor}, {proof}")
    return cursor


class Session:
    def __init__(self, backend, uid):
        self.backend = backend
        self.uid = uid
        self.queue = asyncio.Queue()
        self.stream = None
        self.position = 0
        self.proof = []

    async def inputs(self):
        while (chunk := await self.queue.get()) is not None:
            yield chunk

    async def chunk(self, ids, depth, maximum, seed, offset, *, allowed=None, stops=()):
        if self.position + len(ids) + maximum > 32768:
            raise ValueError("Dory streaming episode exceeds the verified 32K context")
        from vllm import SamplingParams
        from vllm.engine.protocol import StreamingInput
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(max_tokens=maximum, seed=seed, temperature=1., top_p=1.,
                                detokenize=False, ignore_eos=True, stop_token_ids=list(stops),
                                allowed_token_ids=allowed, output_kind=RequestOutputKind.DELTA,
                                extra_args=dict(pair_seed=seed, pair_offset=offset))
        # V1 extends the first request prompt list as new input arrives.
        input_snapshot = tuple(ids)
        engine_input_ids = list(input_snapshot)
        rpc_start = perf_counter()
        await self.backend.engine.collective_rpc("turn_select", args=(depth,))
        rpc_s = perf_counter() - rpc_start
        start = perf_counter()
        self.queue.put_nowait(StreamingInput({"prompt_token_ids": engine_input_ids}, params))
        if self.stream is None:
            self.stream = self.backend.engine.generate(self.inputs(), params, self.uid)
        tokens = []
        async for response in self.stream:
            output, = response.outputs
            tokens.extend(output.token_ids)
            if output.finish_reason is not None:
                break
        else:
            raise RuntimeError("A streaming segment did not return its terminal output")
        elapsed = perf_counter() - start
        proof, = await self.backend.engine.collective_rpc("turn_read")
        self.position = verify_chunk(depth, self.position, len(input_snapshot), len(tokens), proof)
        self.proof.append(dict(depth=depth, input_ids=input_snapshot, input_tokens=len(input_snapshot),
                               output_ids=tokens, elapsed_s=elapsed,
                               rpc_s=rpc_s, seed=seed, offset=offset, stop=output.stop_reason,
                               finish=output.finish_reason, physical=proof))
        return tokens, output.finish_reason

    async def close(self):
        if self.stream is not None:
            self.queue.put_nowait(None)
            async for _ in self.stream:
                pass

    async def turn(self, prefix, depth, seed, cap, *, fixed=False):
        """Oracle-forced markers for E0, or restricted policy sampling when depth is None."""
        opening = self.backend.encode("<think>\n")
        if fixed:
            prefix = prefix + opening
            offset = 0
        else:
            allowed = [CONTROL[depth]] if depth is not None else list(CONTROL.values())
            action, _ = await self.chunk(prefix, 1, 1, seed, 0, allowed=allowed)
            chosen, = action
            depth, = [r for r, token in CONTROL.items() if token == chosen]
            prefix = action + opening
            offset = 1
        if cap:
            sampled, finish = await self.chunk(prefix, depth, cap, seed, offset, stops=(*EOS, CLOSE))
            if finish == "stop" and sampled[-1] in EOS:
                return sampled[:-1], [], sampled[-1], "eos_before_close"
            natural = finish == "stop" and sampled[-1] == CLOSE
            thought = sampled[:-1] if natural else sampled
            prefix = [CLOSE] if natural else [sampled[-1], CLOSE]
        else:
            thought = []
            prefix = prefix + [CLOSE]
        answer, finish = await self.chunk(prefix, depth, 1024, seed, offset+len(thought)+1, stops=EOS)
        return thought, answer[:-1] if finish == "stop" else answer, answer[-1], finish


def register():
    from vllm import ModelRegistry
    ModelRegistry.register_model("DoryTurnForCausalLM", "experiments.phase3.dory_model:DoryTurnForCausalLM")


class Backend:
    def __init__(self, path):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        self.tok = tokenizer(path)
        architecture = "DoryTurnForCausalLM"
        register()
        args = AsyncEngineArgs(model=str(path), skip_tokenizer_init=True, dtype="bfloat16",
                              tensor_parallel_size=1, enforce_eager=True, async_scheduling=False,
                              enable_prefix_caching=False, max_model_len=32768, max_num_seqs=1,
                              max_num_batched_tokens=2048, generation_config="vllm",
                              hf_overrides=dict(architectures=[architecture], vocab_size=len(self.tok),
                                                n_recurrent_loops=1, recurrent_kv_cache_mode="last_loop"),
                              worker_extension_cls="experiments.phase3.dory_turn.Worker",
                              logits_processors=["experiments.phase3.dory_sampler:PairedDepth"])
        self.engine = AsyncLLM.from_engine_args(args)

    async def install(self):
        proof, = await self.engine.collective_rpc("turn_install")
        return proof

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)
