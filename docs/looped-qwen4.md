# Looped Qwen4-Exp (Qwen3.8-Flash-Next) — out-of-tree patch program

Working fork: `stelmakhdigital/1Cat-vLLM` (fork of `1CatAI/1CatRT`), branch `looped-qwen4`.
Local tree: `~/LLM/inference/1CatRT` (remotes: `fork` = push, `upstream` = fetch).
Goal: run `T=2` recurrent-depth adapters (alesha-v3 format) on top of the NVFP4 checkpoint,
without ever modifying/merging weights into it.

## Maintenance workflow

```bash
cd ~/LLM/inference/1CatRT
git fetch upstream --tags
git rebase upstream/main          # weekly; on release day: git rebase v2.2.0
git push -f fork looped-qwen4
```

Weekly CI on the fork (`upstream-drift.yml`) dry-runs the rebase and fails loudly on drift.

Build the patched engine through the mainline Makefile (no stack changes needed):

```bash
cd ~/LLM/inference/vllm-1cat
make build V=v2.1.0-looped SOURCE=looped-qwen4 \
     ONECAT_REPO=https://github.com/stelmakhdigital/1Cat-vLLM.git
```

## Patch surface discipline

Keep edits to upstream files under ~200 lines total; new code lives in new files:

- `crates/onecat-models/src/qwen4_moe/loop.rs` — visit schedule `[(layer, pass)]`:
  prelude `0..core_start(16)`, core `core_start..core_end(32)` × T, coda `32..48`.
  Blueprint: `crates/onecat-models/src/inkling2/loop_ctrl.rs` (same pattern, proven on sm70).
- `crates/onecat-models/src/qwen4_moe/loop_weights.rs` — adapter load (raw safetensors sidecar,
  modeled on `dflash2_weights.rs`): `workspace_entry.*` (4-stream HC, entry_rank 128),
  16 × `cross_pass_mixer.*` (rank 128), pass-conditioned LoRA rank 16, coda LoRA (8 layers),
  `dflash_bridges.*`, stop-guard.

Touch points (small):

| File | Edit |
|---|---|
| `onecat-cli` serve args + `preflight.rs` | `--loop-dir <path to ckpt_final.safetensors>` |
| `onecat-plan` (`model_config.rs` already parses `loop_config`) | qwen4 branch: pass through + state-slot ×T for core KV/GDN/QSA |
| `onecat-models/qwen4_moe/runner.rs` (`ModelRunner` impl) | dispatch to loop forward when `loop_config` present |
| `onecat-models/qwen4_moe/kv_budget.rs` | core-layer budget ×T |
| CUDA graphs | fixed `T` per graph set (inkling precedent: static loop packs) |

Never: fold LoRA/adapter into NVFP4 weights (re-quantization), commit weights/adapters to git.

## Reference implementations (semantics to port)

- `jasontitus/loopedqwen-next` — `src/looped_qwen_next/loop_math.py` (gated workspace,
  cross-pass mixers, per-pass conditioning, stop-guard), `alesha-v3` tensor names.
- `SvlceStrata/Strata` — `plugins/vllm_looped_qwen38` (VLLM_LOOPED_* env semantics,
  per-pass KV handling, DFlash2 tap mapping to visit indices).
- `alesha-pro/Looped-Qwen3.8-Flash-Next` — raw `eval_flash_full/*_T1.jsonl` / `*_T2.jsonl`
  = ready parity fixtures.

## Acceptance gates (stop on any failure)

1. `T=1`, adapter loaded, schedule == stock layer order; greedy IDs bit-identical to stock.
2. `T=2` parity vs `*_T2.jsonl` fixtures on greedy; KL(T2_nvfp4 || T2_bf16ref) within noise.
3. Quality A/B on real agent tasks (pi harness) before enabling anywhere permanent.
4. Perf: measure decode tok/s; looped T=2 costs ~2× core FLOPs — decide spec-decode policy
   (MTP off initially; `dflash_bridges` + visit-index taps later).

## Status

- [x] 0.1 fork/branch `looped-qwen4` @ `52387981` (upstream/main)
- [x] 0.2 `ONECAT_REPO` knob in mainline Makefile
- [x] 0.4 weekly drift-check CI, Actions enabled, fork default branch = `looped-qwen4`
- [x] 0.3 verification build `1cat-onecat:v2.1.0-looped` — pipeline from fork works (hygiene + PTX audit passed; pass `REFRESH=$(date +%s)` when the branch moved)
- [x] bonus: found and fixed an upstream main compile break (E0063 `immediate_tokens`, since #2248) — PR https://github.com/1CatAI/1CatRT/pull/2379
- [ ] 1.1 `--loop-dir` + adapter loader
- [ ] 1.2 `loop.rs` visit schedule + T=1 passthrough
- [ ] 1.3/1.4 identity gates + unit test
