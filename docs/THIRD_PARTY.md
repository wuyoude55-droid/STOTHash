# External components

The MIT license covers the STOTHash release code. Third-party code, datasets and
model snapshots remain subject to their own terms and are obtained separately.

| Component | Official source |
| --- | --- |
| Chronos-2 | https://github.com/amazon-science/chronos-forecasting |
| Sundial | https://huggingface.co/thuml/sundial-base-128m |
| Moirai / Uni2TS | https://github.com/SalesforceAIResearch/uni2ts |
| TimesFM | https://github.com/google-research/timesfm |
| CoRA | https://github.com/decisionintelligence/CoRA |
| AdaPTS | https://github.com/abenechehab/AdaPTS |
| Toto 2.0 | https://github.com/DataDog/toto |
| TiRex-2 | https://github.com/NX-AI/tirex-2 |

No third-party pretrained weights or model snapshot source files are bundled.
Moirai-1.0-R-small's model card specifies CC BY-NC 4.0; the release's MIT license
does not replace those terms. Check current model cards and dataset licenses
before redistribution or other uses. Sundial loading uses `trust_remote_code`;
review and pin the downloaded snapshot when recording a reproducible run.
