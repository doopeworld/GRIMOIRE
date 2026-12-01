# Inkling 2 Mini: several users in one two-card verify pass (plan, 2026-12-01)

## Where it stands

| two Arc Pro B70, Inkling-2-Mini-Uncensored, 256-token chat answers (`tools/bench/decode1201/conc.py`) | 1 user | 4 users | 8 users |
|---|---:|---:|---:|
| default: one two-card engine, one request at a time (server lock) | 201-205 | 164 | 163 |
| `INK_REPLICA=1`: one single-card engine a card (main dfecacc) | 140-144 | 227-229 | 228-237 |
| batched verify (this plan), estimate, not measured | ~200 | ~520 | ~770 |

Batching only the expert GEMMs across users does not pay: if each user's glue, drafter and dense passes still run
separately, two users take ~40 ms a step for ~11 tokens -- about replica mode.  Every kernel of a verify step has to
take the rows of every user at once.

## The single-sequence state today (what becomes per user)

- position: `pos_` (host), `pos_d_` (device, read as `*posd` by ~30 kernels: row m is at `*posd + m`)
- caches: `S_[v.cache_slot]` (per visit: K/V cache, `cap`), the short-conv rings (`slotptr_` -> `SlotPtrs::ring[4]`,
  3 rows each), `vbuf_` (verify rows' conv inputs, read back by `commit_verify(p, a)`)
- DFlash2 drafter: the context rings (`f2_` layer `kc` / `vc`), `draft_block(t, p)` (8 rows), `f2_commit` / `draft_commit`
- M <= 8 assumptions: `b70::fp8_smallm_ok` (M <= 8), split verify attention (RB = 8 rows), `InkResidV` /
  `InkMlpConvV` (verify rows <= 8), `topk_rows` (n <= 8), `experts_small` (M * top_k <= 128), mixes / gates / norms
- two cards: segment graphs recorded per M with host values baked in (`run_seg`, `seg_[M]`); 96 exchanges a step

## Steps

1. **Sequence slots.** `SeqState` = position, caches, rings, verify buffer, drafter rings; the engine keeps N of them
   and works on the active one (a pointer swap, no copies).  Memory plan: N users x their context must fit next to
   the weights (two B70s, bf16 KV: 262K total -> 4 x 64K or 8 x 32K; or grow each user's cache in pages).
   Check: one user, answers byte-identical to today.
2. **Interleaved serving.** The server loop steps every live request in turn (one engine, no extra speed): first
   tokens no longer wait for whole earlier answers.  Check: N parallel requests answer exactly what they answer alone.
3. **Per-row metadata on the device.** Each verify row carries (user, position, row within its user's block); every
   `*posd + m` site, the conv windows, the KV writes / attention ranges, the rel-bias table and the commit read it.
   Graphs keyed by the total rows R (metadata in device buffers, not baked).
4. **Kernels past 8 rows.** INT8 small-M GEMV with 16..64 rows (weights read once), attention / conv / mixes / norms
   over R rows, experts over R rows (the expert tables already group rows by expert).
5. **Batched drafter.** 8 rows per user in one drafter pass, each user's context ring.
6. **Two cards.** R-row exchanges (bytes grow with R: on the Tower's Gen4 x4 link the exchange cost grows).
7. Release: measure 1 / 2 / 4 / 8 users vs serial and replica; answers checked per user against single-user runs.

## Design decisions (12-01)

- **Graphs bake host values**, so a verify kernel cannot be pointed at another user by the host: every per-user
  value is read on the device.  Static: `seqtab_` = device table `SeqSlot[kMaxSeq][cache slots]` (each user's K/V
  cache, int8 scales, conv rings), built once after `alloc_context`.  Per step: `blk_` = device ints, `[0]` = block
  count, then 4 ints a block `{user, first row, rows, first position}` (a block = one user's verify rows, <= 8,
  consecutive positions), `[64 + r]` = block of row r.  Written by a `memcpy` before `run_seg` (in-order queue).
- **Kernels keep their single-user inner logic on one block**: `InkPost` (one row a work-group: row -> block -> user,
  position, row-in-block for the conv lags), the split attention (a thread = one 8-row block of one user: offset the
  row surfaces by the block's first row, that user's caches, its own partials region), its merge, `InkResidV` /
  `InkMlpConvV` (a work-item per (channel, block) walks the block's rows), `commit_verify` (per block: that user's
  rings, its accepted count).  Launch grids sized for the step's row count (the graph key); unused blocks exit.
- **Single user = one block `{0, 0, M, pos}`**: byte-identical answers to today is the first checkpoint.
- Prompts stay one user at a time on the host's `S_` (the active user's slots; not graph-captured).
- `vbuf_` rows: stride `kMaxRows` (was 8), indexed by the global row.

## Progress

- 12-01 step 1a (48d0138): verify kernels read the user tables; one user byte-identical (golden + long prompts).
- 12-01 step 1b (24e18f2): `add_users` / `use_user` / `commit_user` / `mtp_step_multi`, test mode `umulti`.  One B70,
  2 users, <= 4 rows each: 128 / 128 tokens identical alone and together; 96.4 -> 122.3 tok/s in all.

## Next: past 8 verify rows (the 8-row limits on the verify path)

- INT8 GEMV for 9..64 rows in one weight pass (`fp8_smallm_impl` with RBN row blocks templated, doubleGRF library):
  the three projection segments, o_proj, the unembed (vocabulary half); per row the same sums.  bf16 too (gate
  low rows, router).
- Experts (`experts_small`, kernel <= 8 rows an expert, g_info 128 pairs): the grouping splits an expert with more
  than 8 rows into 8-row entries (same weights re-read for those only); g_info layout for 512 pairs.
- Head: `logitsR_` / `amxm_*` / `final_tokens` (v[8]) for 64 rows; gate blend kernels (M 2..8) and the gate jobs
  kernel (RBN 1) for more rows; `vcatf`-free mixes (mix_small per (job,row) work-group: any M) are fine.
- Relax the per-user kernels' `M <= 8` to `M <= kMaxRows` (InkPost verify, attention split `att_split && M <= 8`,
  InkResidV / InkMlpConvV, fold_add_), `set_blocks` / `mtp_step_multi` 8-row cap, two-card segments `M > 8`.
