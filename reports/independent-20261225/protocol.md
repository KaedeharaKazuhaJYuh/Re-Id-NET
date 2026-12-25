Frozen before validation outcomes. PRCC rgb/val only, excluding exact payload
matches with rgb/train and rgb/test, restricting galleries and queries to the
intersection of A,B,C identities. Frozen Market-only models. PRCC train shares
identities with val and is not an independent replicate. No official test claim.
One query per identity per source camera by fixed SHA256 order, all eligible
target images. Same source query for AB and AC. Primary AB and BA averaged
equally across all 12 Texture conditions, 2 seeds and 5 steps. AC and CA secondary.
Primary contrast combined minus Stable Rank-1. Only change Stable where Rescue
would switch and >=6/8 local cells favour the local winner AND top ten remaining
global neighbours have nonnegative mean relative embedding support. Shared soft
tail. Other methods, mAP and subgroups descriptive. Exact random expected value
at same number accepted per job, direction and phase. Report paired identity
bootstrap (10000 draws, fixed gallery, repeated conditions and models averaged
within identity) and net wins. Require positive lower 95% endpoint vs Stable
and positive point difference vs random for primary support. No refitting.
No query labels, camera, dataset ID or visibility flags in decision features.
