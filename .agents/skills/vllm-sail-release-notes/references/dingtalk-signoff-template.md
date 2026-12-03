# vLLM SAIL <TAG> Release Sign-off Checklist (DingTalk Collaboration Template)

> **How to use:** Copy this checklist into the release DingTalk doc and `@mention` the corresponding owners in the release group so each owner checks only their assigned items.
> **Cut-off and trimming policy (default 24 hours):**
> - Unsigned **Verified model claims** -> automatically downgrade to `Experimental / Code Integrated` or remove.
> - **Performance numbers** missing test conditions or owner sign-off -> remove from the final release notes (keep at most a qualitative summary).
> - **Conflicting limitations or version claims** -> resolve with the owner's confirmed statement and update repository docs if needed.

---

## 1. Release & Build Infrastructure (`@Release/Infra Owner`)

- [ ] **Build matrix & SAIL SDK alignment:** Verify `release-manifest.json` (OS, Python, SAIL PyTorch, and build SDK version) matches the recommended runtime SAIL SDK version in the draft; if build SDK and recommended runtime SDK differ, confirm the exact wording.
- [ ] **Dependency library versions:** Confirm exact versions and repository links for `sailify`, `deep_gemm`, `deep_select`, `flash_attn` / `flash_attn_3`, `flash_mla`, `msa_for_sail`, and `pla`.
- [ ] **Install commands:** Verify the paired-wheel `pip install --no-deps` commands (and PTG index instructions, if applicable) work cleanly in a standard SAIL container.
- [ ] **External sanitization check:** Confirm no internal hostnames, private filesystem paths, private IP addresses, or unreleased internal model codenames remain in the draft.

## 2. Zhenwu M890 Model Support (`@M890 CI / Model Owner`)

- [ ] **Nightly-covered models:** Confirm real-weight Nightly accuracy (`model_sanity` / GSM8K) results on the `<TAG>` commit and list the models/topologies/precisions approved as **Verified**.
- [ ] **New or updated models:** Classify each newly added or modified model as either **Verified** or **Experimental / Code Integrated** (do not promote models covered only by dummy-weight `fast_sanity` or static recipe catalog entries to **Verified**).

## 3. Zhenwu 810E Model Support (`@810E Verification Owner`)

> *Zhenwu 810E has no automated GitHub CI runner; all 810E verification entries must be supplied and signed off from internal testing on `<TAG>` wheels.*

- [ ] **Confirm `<TAG>` Zhenwu 810E verified matrix** (fill the table below or attach a `ppu_sanity.py` summary):

| Model | Precision / Quantization | Cards & Parallelism | Key Features (MTP / DSpark / Prefix Cache) | Checks Passed (Serve / Gen / Accuracy) | Status (`Verified` / `Experimental`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `<Example>` | `W8A8 INT8` | `TP8` | `DSpark 7, Rust frontend` | `Serve + Gen + GSM8K` | `Verified` |

## 4. Performance Numbers & Test Conditions (`@Perf Owner`)

- [ ] **Confirm whether quantitative benchmarks are included:** If included, sign off on all required conditions below (missing any condition downgrades the section to qualitative notes):
  1. **Software stack baseline:** Exact SAIL SDK, SAIL PyTorch, and key operator library versions for both `<TAG>` and `<PREV_TAG>` (explicitly note if SDK version changed between runs).
  2. **Workload parameters:** Input/output lengths, concurrency or batch size, dataset or synthetic workload, and warmup settings.
  3. **Per-model flags:** Whether MTP, DSpark, MegaMoE, prefix caching, or non-default environment variables were enabled.
  4. **Hardware & topology:** Exact accelerator (`Zhenwu M890` or `Zhenwu 810E`), total card count, and TP/DP/EP/CP/PP topology.

### Minimal Manual Input Format for 810E & Performance Results (Optional, for `--manual-inputs`)

If internal test results are prepared before drafting, save them in a minimal Markdown file and pass `--manual-inputs <file>` to `collect_release_context.py`:

```markdown
## 810E Verified Models (<TAG>)
- DeepSeek-V4.1-Flash | W8A8 INT8 + MXFP8 Engram | 8x Zhenwu 810E (TP8) | DSpark 7, 512K | Sanity + GSM8K passed
- GLM-5.3-Flash | W4A8 MoE / W8A8 Dense | 8x Zhenwu 810E (TP8) | kpool paged INT8 | Sanity passed

## Performance (<TAG> vs <PREV_TAG>)
- Stack: vLLM SAIL <TAG> (SAIL SDK X, SAIL PyTorch Y) vs <PREV_TAG> (SAIL SDK X', SAIL PyTorch Y')
- Decode (4K/1.5K, concurrency=C, prefix_cache=off):
  - Model | Zhenwu M890 | MXFP4/FP8, DP16/EP16 | MegaMoE + DSpark 7 | +XX.X%
- Prefill (64K/1, concurrency=C, prefix_cache=off):
  - Model | Zhenwu M890 | MXFP4/FP8, TP8/CP8 | default | +XX.X%
```

## 5. Configuration Changes, Conflicts & Known Issues (`@Feature Owner`)

- [ ] **Automatically detected conflicts:** `<List conflicts flagged from the evidence bundle, e.g., doc vs. late backport or manifest vs. runtime SDK version>`
- [ ] **Breaking & default behavior changes:** Confirm old -> new behavior, upgrade actions, and rollback flags/env vars in the *Breaking Changes & Upgrade Actions* table.
- [ ] **Known issues:** Confirm high-impact limitations are accurate and resolved limitations from previous releases have been removed.
