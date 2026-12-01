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
