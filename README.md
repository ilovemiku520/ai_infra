# LLM inference infrastructure

How much KV cache do four proof attempts need if they start from the same
2,056-token prompt? Replay the example below to compare two allocation
policies, then change the branching pattern or block size.

The [bilingual reading index](01/00%20-%20%E8%AE%BA%E6%96%87%E7%B4%A2%E5%BC%95.md)
links all 16 papers and technical reports, with the original sources alongside
their translations. The replay follows the parallel sampling example in
[PagedAttention, Figure 8](https://arxiv.org/pdf/2309.06180#page=7).

## Run the experiment

Use Python 3.10 or newer. The replay runs on the CPU with the standard library.

```sh
python kv_replay.py examples/proof_search.jsonl
```

| Tokens per block | Private peak | Shared peak | Peak reduction | Block copies | Bytes copied |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1,082 MiB | 334 MiB | 69.1% | 1 | 1 MiB |
| 16 | 1,086 MiB | 338 MiB | 68.9% | 4 | 8 MiB |
| 32 | 1,092 MiB | 344 MiB | 68.5% | 4 | 16 MiB |

The [synthetic trace](examples/proof_search.jsonl) branches into four attempts,
prunes two and splits the induction attempt again. With 16-token blocks, the
first 2,048 tokens fill 128 blocks. The remaining eight tokens occupy half
a block. As the four attempts diverge, three writers copy that last block
and the fourth owns it outright. The later split adds one more copy.
With eight-token blocks the initial prompt ends on a boundary, avoiding all
three initial copies.

Both policies allocate whole blocks on demand and release them on completion.
The private baseline duplicates the entire prefix at each fork. The shared
policy references existing blocks and copies a partially filled block only
when a writer still shares it. The table compares each policy's maximum
live allocation across the trace. Those maxima can occur at different events.
Copied bytes count cumulative full-block copies, separately from peak residency.

## Replay another workload

Write one JSON object per line. IDs identify active sequences and can be
reused after completion. Only an explicit fork shares a prefix.

```jsonl
{"op":"start","id":"a","tokens":6}
{"op":"fork","id":"b","parent":"a"}
{"op":"append","id":"a","tokens":1}
{"op":"append","id":"b","tokens":3}
{"op":"finish","id":"a"}
{"op":"finish","id":"b"}
```

`start` creates a prompt, `fork` inherits all the parent's current tokens,
`append` adds new tokens, and `finish` releases the sequence. Token counts
are positive integers. Traces can stop mid-run. The `Live` column counts
sequences remaining at the end.

```sh
python kv_replay.py examples/proof_search.jsonl --block-size 4 16 64 --bytes-per-token 65536 --json
python -m unittest -v
```

For equal key and value dimensions, use
`2 × layers × KV heads × head dimension × bytes per element`. The default
is `2 × 32 × 8 × 128 × 2 = 131072` bytes per token across all layers.
Use the KV head count even when multiple query heads share a KV head.

These results model KV tensor storage. A GPU memory budget also needs room
for weights, workspaces, metadata and allocator overhead. The replay omits
eviction, sharding and kernel timing, so the table alone cannot predict
throughput or latency.
