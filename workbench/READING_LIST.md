# Reading list — papers cited by the literature maps but not in the bank

**Status: not acquired, not catalogued. To be worked through when there is time.**

The three literature maps in this folder (`pruning_theory_literature_map.md`,
`semantic_partitioning_literature_map.md`, `theory_for_invariant_kept_sets.md`) were written
from **abstracts and targeted searches**, not from the bank. They say so themselves — *"Almost
none of the papers was read in full"*, with per-claim markers (`[full]`, `[abs]`, `[rec]`,
`[inf]`). Acquisition happened afterwards, and only partly:

| Map | arXiv ids cited | already in bank | missing |
|---|---|---|---|
| Theory for invariant kept sets | 30 | 21 (70%) | 9 |
| Pruning theory | 123 | 27 (22%) | 96 |
| Semantic partitioning | 54 | 17 (31%) | 37 |

**141 distinct arXiv ids** below, plus roughly 60 non-arXiv citations in the maps (DOIs,
NeurIPS/JMLR/ACL proceedings) that are not listed here and would need resolving by hand.

Every identifier was verified by the map that cites it, so these can go straight into
`search_queue.json` without re-checking. Year range is 2007–2026, so most should fetch from
arXiv; expect 10–20% paywalled or not-found needing a manual PDF in `tmp/`.

## How to use this

Do **not** queue all 141 at once unless you intend to catalogue them promptly — 141
uncatalogued PDFs sitting in `tmp/` is exactly the accumulation the workspace rules warn
about, and `acquire.py --clean` would wipe them. Queue one map's batch, catalogue it, then
move on.

Suggested order:

1. **Theory for invariant kept sets (9)** — trivial, and completes a set already 70% present.
   Its in-bank portion has been written up as
   `topics/causality/invariance_and_distribution_generalization.md`; these 9 would extend it.
2. **Semantic partitioning (37)** — highest value per paper. 34 of 35 core papers are absent,
   and the map claims an *unexplored* combination across five literatures, which cannot be
   checked against anything until they are in.
3. **Pruning theory (96)** — largest. Four distinct strands (OBS lineage, submodularity,
   singular learning / sloppiness, DRO), so split into strand-sized batches of ~25 rather than
   one run. Note that **27 pruning papers are already in the bank and uncovered by any
   topic** — writing that topic first would make the gaps obvious and is cheaper than
   acquiring.

Each paper still needs the full cataloguing treatment: verify the PDF's first page, read
enough to ground the equations, write a math-forward summary, choose tags and verified
`related_ids`. Roughly 15 papers per working session is realistic, so 141 is several sessions.
Summaries written faster than that stop being trustworthy, which is worse than not having them.

## The identifiers

### From `Pruning theory literature map.md` — 96 papers

```
0903.3002
0904.3523
1008.4220
1009.2139
1010.1449
1102.3975
1111.6453
1205.1240
1207.1404
1208.6338
1303.6738
1311.4728
1405.5524
1407.6328
1409.7938
1412.1193
1501.07668
1503.05671
1506.02557
1602.01407
1605.08705
1608.00060
1610.03425
1701.05369
1703.02723
1705.01166
1705.07565
1705.08665
1706.01350
1709.10029
1711.06565
1712.01312
1801.07413
1802.05296
1802.08760
1803.03635
1803.06959
1804.05862
1805.11251
1806.01316
1808.08558
1810.08591
1810.08750
1812.11118
1901.02569
1901.08244
1905.05934
1905.12213
1908.00653
1909.11274
1910.05992
1911.05248
2002.11328
2003.01794
2003.02139
2003.03033
2004.06152
2004.14340
2008.08400
2010.03058
2010.11560
2010.13160
2011.03321
2012.08749
2102.00554
2102.07804
2103.03014
2103.06002
2104.07084
2106.14806
2110.11395
2110.14163
2112.04807
2204.12939
2205.13574
2206.08684
2210.13738
2301.03962
2301.12900
2302.04089
2305.01604
2305.10491
2308.06767
2308.12108
2311.00636
2401.02938
2402.17902
2403.07094
2406.07831
2411.17796
2412.18110
2501.18581
2505.08915
2507.12988
2510.12077
2602.05243
```

### From `Semantic partitioning literature map.md` — 37 papers

```
0711.0189
1211.0053
1310.4377
1506.02004
1804.01778
1904.02142
1906.10225
1909.00164
2005.01791
2010.03146
2103.15949
2105.10386
2105.14078
2202.11539
2205.07237
2205.07839
2205.08221
2206.07023
2302.13080
2303.01179
2304.01083
2305.01939
2306.00645
2309.04919
2310.13506
2312.17349
2401.16318
2402.02631
2402.09963
2403.09714
2405.10852
2410.02558
2502.13870
2505.17495
2506.02701
2510.19410
2608.03015
```

### From `Theory for invariant kept sets.md` — 8 papers

```
0805.3066
1706.08058
1707.06422
1812.08233
2002.08948
2005.00178
2007.01627
2309.10083
```
