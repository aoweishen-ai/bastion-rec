# Results reported in the paper

Every number on this page is copied from the paper (Shen and Liu, *Computers* 15(11):807,
2026). None of them was produced by this repository. Re-runs with this code will be listed in
[reproducibility.md](reproducibility.md). The README figure is drawn from Table 9 below by
[`assets/make_paper_figure.py`](assets/make_paper_figure.py).

## Accuracy (Tables 6–7)

NDCG@10, full-catalogue ranking, mean of five seeds. Group B systems share one tokenizer,
backbone size and training schedule.

| System | Amazon-Beauty | Amazon-Games | MovieLens-1M | MovieLens-25M | MicroLens-100K |
|---|---|---|---|---|---|
| SASRec | 0.0302 | 0.0285 | 0.0901 | 0.0615 | 0.0345 |
| HSTU | 0.0375 | 0.0351 | 0.1009 | 0.0707 | 0.0418 |
| LETTER-TIGER | 0.0396 | 0.0371 | 0.1038 | 0.0730 | 0.0440 |
| TIGER | 0.0369 | 0.0345 | 0.0986 | 0.0687 | 0.0409 |
| TIGER-TV | 0.0397 | 0.0373 | 0.1043 | 0.0733 | 0.0443 |
| LatentR3 | 0.0406 | 0.0379 | 0.1056 | 0.0745 | 0.0450 |
| BASTION-R | 0.0407 | 0.0381 | 0.1062 | 0.0751 | 0.0455 |
| BASTION-U-iso | 0.0418 | 0.0391 | 0.1078 | 0.0760 | 0.0461 |
| BASTION | **0.0441** | **0.0412** | **0.1116** | **0.0791** | **0.0486** |

## Cost on Amazon-Beauty (Table 8)

One A100, batch size 1, CUDA graphs.

| System | Tokens | GFLOPs | Mean ms | P50 ms | P99 ms | NDCG@10 |
|---|---|---|---|---|---|---|
| TIGER (B = 20) | 80.0 | 2.7 | 14.6 | 14.2 | 21.6 | 0.0369 |
| TIGER-BS50 | 200.0 | 6.1 | 30.4 | 29.8 | 46.1 | 0.0383 |
| TIGER-SC (S = 8) | 320.0 | 9.5 | 42.3 | 41.5 | 63.7 | 0.0392 |
| TIGER-TV (B = 15) | 60.0 | 2.4 | 14.5 | 14.1 | 21.3 | 0.0388 |
| LatentR3 | 84.0 | 4.3 | 23.2 | 22.7 | 34.9 | 0.0406 |
| BASTION-U-iso | 53.4 | 2.1 | 14.4 | 13.6 | 21.0 | 0.0418 |
| BASTION | 54.7 | 2.1 | 14.5 | 15.1 | 28.6 | 0.0441 |

## Accuracy-versus-latency operating points on Amazon-Beauty (Table 9)

Data behind the README figure. Latency in milliseconds.

| System | Knob | Mean | P50 | P99 | NDCG@10 |
|---|---|---|---|---|---|
| BASTION | C̄ = 8 | 8.27 | 8.1 | 15.2 | 0.0389 |
| BASTION | C̄ = 10 | 10.18 | 10.7 | 19.6 | 0.0412 |
| BASTION | C̄ = 12 | 12.09 | 12.8 | 23.4 | 0.0427 |
| BASTION | C̄ = 14.5 | 14.50 | 15.1 | 28.6 | 0.0441 |
| BASTION | C̄ = 18 | 18.11 | 18.9 | 33.8 | 0.0450 |
| TIGER | B = 5 | 7.9 | 7.7 | 11.8 | 0.0318 |
| TIGER | B = 10 | 10.5 | 10.2 | 15.7 | 0.0347 |
| TIGER | B = 20 | 14.6 | 14.2 | 21.6 | 0.0369 |
| TIGER | B = 50 | 30.4 | 29.8 | 46.1 | 0.0383 |
| TIGER | B = 100 | 57.2 | 56.1 | 86.4 | 0.0388 |
| TIGER | B = 200 | 111.5 | 109.6 | 168.9 | 0.0389 |
| TIGER-SC | S = 2 | 11.6 | 11.3 | 17.4 | 0.0356 |
| TIGER-SC | S = 4 | 21.6 | 21.2 | 32.5 | 0.0374 |
| TIGER-SC | S = 8 | 42.3 | 41.5 | 63.7 | 0.0392 |
| TIGER-SC | S = 16 | 83.4 | 81.9 | 125.7 | 0.0397 |
| TIGER-TV | B = 10 | 11.7 | 11.4 | 17.5 | 0.0371 |
| TIGER-TV | B = 15 | 14.5 | 14.1 | 21.3 | 0.0388 |
| TIGER-TV | B = 20 | 16.2 | 15.8 | 23.6 | 0.0397 |
| TIGER-TV | B = 50 | 32.1 | 31.4 | 48.6 | 0.0409 |
| LatentR3 | r = 1 | 18.1 | 17.7 | 27.2 | 0.0388 |
| LatentR3 | r = 2 | 23.2 | 22.7 | 34.9 | 0.0406 |
| LatentR3 | r = 3 | 28.3 | 27.7 | 42.5 | 0.0412 |
| LatentR3 | r = 4 | 33.4 | 32.7 | 50.2 | 0.0413 |
