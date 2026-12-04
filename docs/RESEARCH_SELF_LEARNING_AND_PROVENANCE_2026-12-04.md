# Self-learning research and model provenance — 4 December 2026

This is a dated research addendum, not an instruction to change the active Strata instance. No GPU, inference, training, engine update or third-party framework install was performed.

The existing `SELF_LEARNING.md` playbook/probation/evidence design remains the practical starting point. Recent primary sources suggest small experiments: [REM](https://arxiv.org/abs/2610.27377) motivates selective evidence expansion and eviction; [PAST-Bench](https://arxiv.org/abs/2608.04003) motivates explicit tests of stale-memory replacement across fresh sessions; [VibeMemBench](https://arxiv.org/abs/2609.23570) shows why useful historical evidence does not guarantee a successful retrieval system. All local benefits remain unmeasured. The detailed research report separates preprints, workshop acceptance, official blog claims and local evidence.

A narrow 4 December correction pass on `11_RESEARCH_AGENTIC_SELF_LEARNING.md` addresses four overclaims: [RISE](https://arxiv.org/abs/2407.18219) includes fine-tuning; the [GVU](https://arxiv.org/abs/2512.02731) preprint does not prove the local loop optimal; tests are fallible oracles; no universal three-iteration optimum is established. The remainder of that historical survey was not re-audited; other existing research documents were not changed in this pass.

Local GGUF metadata identifies ISTA DASLab Qwen3.8-Flash-Next GSQ-RCO mixed-precision quantization, totaling approximately 83.6 GB for the two main shards. The `Qwen_Abliterated_IQ3S` folder name does not establish an ablation lineage. Header/size/public download-origin metadata match the published family; whole-file identity, current exact process binding and undocumented runtime transforms were not verified. No tensor payloads or whole large-file hashes were read.

QLoRA requires a supported training checkpoint, architecture, quantization path and adapter targets; an IQ3_S serving artifact does not reconstruct original weights. [Strata's proposed LoRA support](https://github.com/Niko1221/Strata/pull/3267) remained an open PR on 4 December 2026 and covers specific projections, so arbitrary adapter support must not be assumed. Use verified data and isolated qualification before any future weight-training or deployment plan.

Full evidence and recommendations are stored at:

`C:\Users\jerem\Desktop\Custom Radar Curriculum\93_Progress\OVERNIGHT_2026-12-03\jcoder_audit\research`

- `RECENT_SELF_LEARNING_RESEARCH_2026-12-04.md`: primary research, existing-doc comparison and staged evaluation protocol.
- `MODEL_PROVENANCE_AND_QLORA_2026-12-04.md`: known/inferred/unknown provenance and realistic training/export limits.
- `SKILLS_AND_PLUGINS_RANKING_2026-12-04.md`: ranked task fit, overlap, setup and context estimates.
- `RESEARCH_DOWNLOAD_MANIFEST_2026-12-04.json`: six public primary PDFs, versions, URLs, SHA-256 and access/license notes.
- `AUDIT_DECISIONS_2026-12-04.json`: machine-readable evidence status and priorities.

No model-capacity, quantization or ablation diagnosis should be asserted without controlled comparisons. No local self-improvement claim should be made without paired memory-off baselines, protected task-family holdouts, trustworthy independent oracles and cost/regression measurements.
