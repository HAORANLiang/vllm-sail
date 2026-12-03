# vLLM SAIL <TAG>

<!--
Template Rules:
- Keep L0 facts strictly synchronized with release-manifest.json and repo diffs.
- Use consistent terminology: vLLM SAIL, SAIL SDK, Zhenwu 810E, and Zhenwu M890.
- Keep every unverified L2 item marked with `[NEED SIGN-OFF: @owner - ...]`
  until confirmed, and remove/downgrade unconfirmed items before publishing.
- Remove this HTML comment block before final publication.
-->

## Overview & Should You Upgrade?

vLLM SAIL `<TAG>` brings [upstream vLLM `<UPSTREAM_RELEASE>`](https://github.com/vllm-project/vllm/releases/tag/<UPSTREAM_RELEASE>) (pinned commit `<UPSTREAM_SHA_SHORT>`) to T-Head **Zhenwu 810E** (`PPU-ZW810E`) and **Zhenwu M890** (`ZW-M890P`) AI accelerators as an out-of-tree hardware plugin.

**Upgrade recommended if you need:**
- **<Theme 1>:** <1-sentence user-facing value> ([#NNN](https://github.com/vllm-project/vllm-sail/pull/NNN)).
- **<Theme 2>:** <1-sentence user-facing value> ([#NNN](https://github.com/vllm-project/vllm-sail/pull/NNN)).
- **<Theme 3>:** <1-sentence user-facing value> ([#NNN](https://github.com/vllm-project/vllm-sail/pull/NNN)).

**Plan your upgrade carefully if you:**
- <Key dependency, build, or default-behavior change users should check before upgrading>.

---

## Breaking Changes & Upgrade Actions

| Area | Change (`<PREV_TAG>` → `<TAG>`) | Required Action / Rollback | Source |
| :--- | :--- | :--- | :--- |
| **Upstream vLLM pin** | Supported range `<PREV_RANGE>` → `<NEW_RANGE>` (exact commit `<UPSTREAM_SHA>`). | Upgrade paired `vllm` and `vllm-sail` wheels together; keep `VLLM_VERSION` and `VLLM_VERSION_OVERRIDE` unset. Review upstream [vLLM `<UPSTREAM_RELEASE>` release notes](https://github.com/vllm-project/vllm/releases/tag/<UPSTREAM_RELEASE>). | [#NNN](https://github.com/vllm-project/vllm-sail/pull/NNN) |
| **Runtime dependencies** | <Added/updated requirements in `requirements/ppu.txt`>. | <Exact upgrade step>. | [#NNN](https://github.com/vllm-project/vllm-sail/pull/NNN) |
| **`<ENV_VAR_OR_FLAG>`** | <Old default/behavior> → <New default/behavior>. | <Upgrade action or exact rollback flag/env var>. | [#NNN](https://github.com/vllm-project/vllm-sail/pull/NNN) |

> [!TIP]
> All `VLLM_SAIL_*` runtime variables also accept corresponding `VLLM_PPU_*` aliases, with `VLLM_SAIL_*` taking precedence. See [Runtime Configuration](https://github.com/vllm-project/vllm-sail/blob/<TAG>/docs/user_guide/configuration.md).

---

## Installation & Compatibility Matrix

### Verified Build & Artifact Matrix

<!-- Populate L0 fields directly from release-manifest.json -->

| Component | Exact Value |
| :--- | :--- |
| **vLLM SAIL tag / commit** | `<TAG>` (`<SAIL_SHA>`) |
| **Pinned upstream vLLM commit** | `<UPSTREAM_SHA>` (`<UPSTREAM_RELEASE>`, declared `<DECLARED_RANGE>`) |
| **Target OS / Python / Runtime** | `<OS_VERSION>` · Python `<PYTHON_VERSION>` (`linux_x86_64`) · Runtime `<RUNTIME_VERSION>` |
| **SAIL PyTorch** | `<TORCH_VERSION>` (do **not** install upstream CUDA PyTorch or PyPI `vllm` wheels) |
| **SAIL SDK** | Built with `<SDK_VERSION>` (`[NEED SIGN-OFF: @Release/Infra - confirm runtime SDK version]`) |
| **Transformers** | `<TRANSFORMERS_RANGE>` |
| **Paired Wheels** | `<VLLM_WHEEL_FILE>` (`sha256:<VLLM_WHEEL_SHA256_PREFIX>...`)<br>`<SAIL_WHEEL_FILE>` (`sha256:<SAIL_WHEEL_SHA256_PREFIX>...`) |

### Install Prebuilt Paired Wheels

```bash
# Run inside a prepared SAIL SDK + SAIL PyTorch <TORCH_VERSION> container.
# Leave VLLM_VERSION and VLLM_VERSION_OVERRIDE unset so runtime SHA verification works.
pip install --no-deps \
  "https://github.com/vllm-project/vllm-sail/releases/download/<TAG>/<VLLM_WHEEL_URL_ENCODED>" \
  "https://github.com/vllm-project/vllm-sail/releases/download/<TAG>/<SAIL_WHEEL_URL_ENCODED>"

# Verify plugin registration and native extensions:
python -c "from vllm_sail import collect_env; collect_env()"
```

### SAIL Dependency Library Versions

| Library | Version | Source / Notes |
| :--- | :--- | :--- |
| `sailify` | `[NEED SIGN-OFF: @Release/Infra]` | [t-head/sailify](https://github.com/t-head/sailify) |
| `deep_gemm` | `<VERSION>` | [t-head/DeepGEMM-for-sail](https://github.com/t-head/DeepGEMM-for-sail) |
| `deep_select` | `<VERSION>` | Required on Zhenwu M890 sparse indexer paths |
| `flash_attn` / `flash_attn_3` | `[NEED SIGN-OFF: @Release/Infra]` | [t-head/flash-attention-for-sail](https://github.com/t-head/flash-attention-for-sail) |
| `flash_mla` | `[NEED SIGN-OFF: @Release/Infra]` | [t-head/FlashMLA-for-sail](https://github.com/t-head/FlashMLA-for-sail) |
| `msa_for_sail` | `[NEED SIGN-OFF: @Release/Infra]` | [t-head/MSA-for-sail](https://github.com/t-head/MSA-for-sail) |
| `pla` | `[NEED SIGN-OFF: @Release/Infra]` | [t-head/pla](https://github.com/t-head/pla) |

See the [Installation Guide](https://github.com/vllm-project/vllm-sail/blob/<TAG>/docs/getting_started/installation.md) for source-build instructions.

---

## Model & Hardware Support

> [!IMPORTANT]
> Per the [Verification Guide](https://github.com/vllm-project/vllm-sail/blob/<TAG>/docs/user_guide/verification_guide.md), code integration, unit tests, static recipe catalog entries, and dummy-weight smoke tests do not establish full-model qualification.
> - **Verified:** Real-weight end-to-end serving (and accuracy where noted) verified on the listed accelerator with `<TAG>` wheels.
> - **Experimental / Code Integrated:** PPU integration merged in `<TAG>`; full real-weight qualification on the target accelerator is pending or workload-specific.

### Zhenwu M890 (`ZW-M890P`)

| Model Family | Precision & Parallelism | Key Capabilities | Verification Status |
| :--- | :--- | :--- | :--- |
| **<Model>** | `<Quant / TP / DP+EP>` | `<Spec decoding, attention/MoE backend, parsers>` | `Verified` / `Experimental` (`[NEED SIGN-OFF: @Owner]`) |

### Zhenwu 810E (`PPU-ZW810E`)

| Model Family | Precision & Parallelism | Key Capabilities / 810E Notes | Verification Status |
| :--- | :--- | :--- | :--- |
| **<Model>** | `<Quant / TP / DP+EP>` | `<810E-specific constraints or backend notes>` | `[NEED SIGN-OFF: @810E Owner]` |

---

## Highlights & New Features

### <Area 1: e.g., Model Integrations>
- **<Topic>:** <Concise summary combining related PRs, with usage flags and constraints> ([#NNN](https://github.com/vllm-project/vllm-sail/pull/NNN)).

### <Area 2: e.g., Quantization / MoE / Attention>
- **<Topic>:** <Concise summary combining related PRs, clearly distinguishing default-ON vs. opt-in switches> ([#NNN](https://github.com/vllm-project/vllm-sail/pull/NNN)).

---

## Performance Improvements (`<TAG>` vs. `<PREV_TAG>`)

<!--
Include quantitative tables ONLY after the Performance Owner signs off on the
complete test conditions below. Otherwise remove this section or replace with a
brief qualitative summary of kernel/backend optimizations.
-->

### Test Conditions
- **Software stack:** `vllm-sail <TAG>` (`SAIL SDK <X>`, `SAIL PyTorch <Y>`) vs. `vllm-sail <PREV_TAG>` (`SAIL SDK <X'>`, `SAIL PyTorch <Y'>`)
- **Workload & concurrency:** `<Input/Output lengths, concurrency/batch size, dataset/synthetic, warmup>`
- **Metric:** `<Metric definition and formula, e.g. aggregate tokens/s/card>`

| Workload | Model | Hardware | Precision & Parallelism | Key Flags (Spec / MoE / Prefix Cache) | Improvement (%) |
| :--- | :--- | :--- | :--- | :--- | ---: |
| Decode (`4K / 1.5K`) | `<Model>` | `Zhenwu M890` | `<Config>` | `<Flags>` | `[NEED SIGN-OFF: @Perf Owner]` |
| Prefill (`64K / 1`) | `<Model>` | `Zhenwu M890` | `<Config>` | `<Flags>` | `[NEED SIGN-OFF: @Perf Owner]` |

---

## Key Bug Fixes

- **<Component / Model Family>:** <User-visible failure fixed and scope> ([#NNN](https://github.com/vllm-project/vllm-sail/pull/NNN)).

---

## Known Issues & Limitations

- **<Component>:** <Exact scope, condition, and workaround>.

---

## Documentation & Resources

- [Installation Guide](https://github.com/vllm-project/vllm-sail/blob/<TAG>/docs/getting_started/installation.md)
- [Supported Features](https://github.com/vllm-project/vllm-sail/blob/<TAG>/docs/user_guide/supported_features.md)
- [Runtime Configuration](https://github.com/vllm-project/vllm-sail/blob/<TAG>/docs/user_guide/configuration.md)
- [Verification Guide](https://github.com/vllm-project/vllm-sail/blob/<TAG>/docs/user_guide/verification_guide.md)
- [Upstream vLLM `<UPSTREAM_RELEASE>` Release Notes](https://github.com/vllm-project/vllm/releases/tag/<UPSTREAM_RELEASE>)

---

## Full Changelog & Contributors

<details>
<summary>View all <PR_COUNT> pull requests (<PREV_TAG>...<TAG>)</summary>

<!-- Paste GitHub generate-notes PR list here -->

</details>

### New Contributors
<!-- Paste GitHub generate-notes New Contributors list here -->

**Full Changelog:** https://github.com/vllm-project/vllm-sail/compare/<PREV_TAG>...<TAG>
