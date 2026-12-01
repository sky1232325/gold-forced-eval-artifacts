# Weight provenance (content-addressed)

All checkpoints were obtained from ModelScope mirrors (HF upstream was unreachable or slow on the
experiment host). ModelScope snapshots did not embed a revision tag, so we pin each checkpoint by the
SHA-256 of its weight and configuration files (content-addressed, stronger than a mutable revision tag).
Download window: 2026-11-28 to 2026-11-30. To reproduce, fetch the listed source repo and verify the
hashes below; any byte-identical copy is equivalent regardless of mirror or revision label.

Verify with: sha256sum -c <file> or Get-FileHash -Algorithm SHA256.

## Qwen2.5-1.5B-Instruct
- Source repo: Qwen/Qwen2.5-1.5B-Instruct
- Role: generative classifier (weak baseline)
- Files:

| file | bytes | sha256 |
|---|---|---|
| config.json | 660 | 98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670 |
| generation_config.json | 242 | e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6 |
| model.safetensors | 3087467144 | dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee |

## Qwen2.5-3B-Instruct
- Source repo: Qwen/Qwen2.5-3B-Instruct
- Role: generative classifier (mid-capability)
- Files:

| file | bytes | sha256 |
|---|---|---|
| config.json | 661 | eed00b17e22553979d090fa492e587e92885e328914c8e0b0b78f0a0d3576b3b |
| generation_config.json | 242 | ea35dfb6fc5051b01114f9b995820d55dab01ed33ee490f6378b442af82c09f9 |
| model-00001-of-00002.safetensors | 3968658944 | 67347b23fb4165b652eb6611f5e1f2a06dfcddba8e909df1b2b0b1857bee06c2 |
| model-00002-of-00002.safetensors | 2203268048 | a40d941d0e7e0b966ad8b62bb6d6b7c88cce1299197b599d9d0a4ce59aabfc1d |
| model.safetensors.index.json | 35581 | bc8aaa0c87d4335177e01c765f1de0db81661c67c1a72fbfb0d521b09f5ddc56 |

## flan-t5-base
- Source repo: google/flan-t5-base (AI-ModelScope mirror)
- Role: WiTQA reader (base)
- Files:

| file | bytes | sha256 |
|---|---|---|
| config.json | 1404 | 7c1853dbfa0e4aac093eb109a358b6ab25fe86b7c15185a91322f0ed26f0f940 |
| generation_config.json | 147 | f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a |
| model.safetensors | 990345061 | 1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8 |

## flan-t5-small
- Source repo: google/flan-t5-small (AI-ModelScope mirror)
- Role: WiTQA reader (small)
- Files:

| file | bytes | sha256 |
|---|---|---|
| config.json | 1401 | 439aa0fecf5a5546a1def68b1fc45e538e2c94528ce805378daf091e2bf6e4de |
| generation_config.json | 147 | f5a1c7e2be8092018d8835128987edf0111637dd98e90599cc80310fef75d95a |
| model.safetensors | 307867048 | 495fa51e204676f1a857a9fc13c4c89f3f5ba9f480b898cebca02add25e6d749 |

## bge-base-en-v1.5
- Source repo: BAAI/bge-base-en-v1.5
- Role: retriever G1 (English mono)
- Files:

| file | bytes | sha256 |
|---|---|---|

## e5-base-v2
- Source repo: intfloat/e5-base-v2
- Role: retriever G1 (English mono)
- Files:

| file | bytes | sha256 |
|---|---|---|

## multilingual-e5-base
- Source repo: intfloat/multilingual-e5-base
- Role: retriever G3 (multilingual)
- Files:

| file | bytes | sha256 |
|---|---|---|

## bge-m3
- Source repo: BAAI/bge-m3
- Role: retriever G3 (multilingual)
- Files:

| file | bytes | sha256 |
|---|---|---|

## xlm-roberta-base
- Source repo: AI-ModelScope/xlm-roberta-base
- Role: discriminative classifier encoder
- Files:

| file | bytes | sha256 |
|---|---|---|

## bert-base-multilingual-cased
- Source repo: AI-ModelScope/bert-base-multilingual-cased
- Role: discriminative classifier encoder (mBERT)
- Files:

| file | bytes | sha256 |
|---|---|---|

## LaBSE
- Source repo: sentence-transformers/LaBSE
- Role: M6 external reference encoder
- Files:

| file | bytes | sha256 |
|---|---|---|
