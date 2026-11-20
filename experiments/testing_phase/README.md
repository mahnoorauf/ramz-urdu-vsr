# Ramz demo experiments: architectures A, B, C

Files
- ramz_common.py     fold handling, results/summary (pooled, per-fold, per-speaker, speaker-bootstrap CI), sequence trainer
- arch_c.py          C: lip-landmark features -> SVM (--model svm) or small TCN (--model tcn)
- extract_features.py  A/B stage 1: frozen pretrained encoder -> cached per-frame features. build_encoder() is a TODO.
- arch_ab.py         A (pooling + SVM) and B (BiGRU head) on the cached features

Order of work
1. python arch_c.py --root DATA --out runs/C --model svm            (needs no pretrained model)
2. python arch_c.py --root DATA --out runs/C --model tcn --seeds 0 1 2
3. fill in build_encoder() in extract_features.py, then run it once
4. python arch_ab.py --arch A ... ; python arch_ab.py --arch B ...

Tested only on SYNTHETIC data with the export's schema (plumbing check). Not tested on the real files,
on a GPU, or with a real encoder.
