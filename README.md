# Cache-Prior against quantization: code and results

The code and the result files behind
[MoE offloading: favoring cached Q4 experts beats Q2 at equal RAM and I/O](https://chiumiento.com/moe-offloading-cache-prior/).

When the experts of a mixture-of-experts model do not fit in memory, the same memory can hold more experts
quantized to 2 bits, or fewer at 4 bits with the router biased toward the ones in memory (Cache-Prior). The
two are compared at equal memory and equal bytes read per token, as KL divergence from the full-precision
model, on six models.

| Folder | Content |
|---|---|
| `llama.cpp/` | The changes to llama.cpp that the runs were made with, as one patch |
| `scripts/` | The scripts that ran the tests and evaluated them |
| `results/` | The evaluation of each test: the ten files the page's numbers come from |

## The instrument

`llama.cpp/cache-prior-study.patch` applies to llama.cpp at commit `d38bea342` (2026-11-05):

```
git checkout d38bea34227bbf9069d62fdc239c98ab6e05435a
git apply cache-prior-study.patch
```

The expert selection with its simulated cache and the bias is in `src/llama-cps.cpp` and
`src/llama-cps-select.h`. No storage is read in these runs: a miss is counted, and the bytes it would read are
added up.

## Scripts

`scripts/cps.py` is the driver the other scripts use to call the patched llama.cpp. They expect llama.cpp at
`~/gitrepos/llama.cpp`, and the models, the texts and the reference logits under `work/`; none of these is in
this repository. A test writes one folder per run under `results/<test>/runs/`, and its evaluation next to it.

## Results

| File | Test | Written by |
|---|---|---|
| `results/qwen38-wiki64-iq2s/summary.json` | Qwen3.8 on WikiText, every run of the three arms | `analyze.py` |
| `results/qwen38-wiki64-iq2s/fairer-2bit.json` | 4 bits with the bias against 2 bits quantized the same way | `qwen38_evaluate_2bit.py` |
| `results/qwen38-wiki64/amendment1.json` | 4 bits with the bias against the released 2-bit file | `qwen38_evaluate.py` |
| `results/qwen38-wiki64-persistent/summary.json` | The rerun with one cache kept across windows | `analyze.py` |
| `results/qwen38-stress/amendment2.json` | Other text, short prompts, a kept cache | `stress_analyze.py` |
| `results/qwen38-onpolicy-confirm/amendment4.json` | Generated answers | `onpolicy_confirm.py` |
| `results/granite-additive/additive.json` | The bias in its published form, on Granite | `additive_evaluate.py` |
| `results/qwen38-h5/h5.json` | A second engine on the same weights | `h5_compare.py` |
| `results/derived/ladder-data.json` | The five smaller models | `ladder_appendix.py` |
| `results/derived/appendix-data.json` | Eviction policies and cache turnover | `appendix_figures.py` |

The files of the single runs (settings, log, counters and KLD of each) are not here.

## License

MIT, see `LICENSE`. llama.cpp, which the patch applies to, is under the MIT license of the ggml authors.
