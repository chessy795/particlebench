# ParticleBench: Context-Controlled Minimal Pairs, Multi-Model Leaderboard, and Pragmatic Sycophancy for Sentence-Final Particles in Cantonese, Japanese, Korean, and English

Peter Pang

## Abstract

Testing sentence-final particles requires holding the physical setting and core clause fixed while changing the speaker's stance or evidence source across swapped contexts. We present ParticleBench, an 800-item benchmark with 400 minimal pairs across Hong Kong Cantonese, Japanese, Korean, and English covering 37 ending forms and 82 contrasts. We test 6 complete fast production models zero-shot alongside a 5-fold supervised baseline. Under swapped complete-pair scoring, where a model must choose accurately across both versions of a scene, a supervised text classifier given only the English context descriptions and candidate endings without the full sentence reaches 85.25% item accuracy and 72.50% complete-pair accuracy, bounding how much word-overlap cues alone can solve. Zero-shot models range from 98.25% on `Meta Muse Ember 1.1` (98.88% item accuracy) down to 60.50% on `GPT-5.4 Nano` (77.62% item accuracy). Five of the 6 zero-shot models beat the 72.50% supervised baseline, while `GPT-5.4 Nano` trails it by 12.00 points. Across these 6 systems, balanced between Chinese and US laboratories, Chinese-origin models average higher accuracy on both Cantonese (92.3% vs. 75.7%) and English (89.3% vs. 76.0%). Under a 200-item misleading suggestion stress test, `GPT-5.4 Nano` overturns 28.83% of clean choices, falling from 68.0% to 40.0%, while `Claude Haiku 5.5` limits flips to 0.00%. Surface-cue checks remain near random chance (0.4848 to 0.5325 AUROC, where 0.50 is chance). Automated scores measure zero-shot agreement against gold keys while a 160-item blind native-speaker audit remains queued for human validation.

## 1. Introduction

At a Cantonese restaurant in PB-YUE-001, a clerk walks back from the kitchen while two friends decide what to order. In that identical physical scene, 今日冇燒鵝㗎 and 今日冇燒鵝喎 express the exact same basic fact that roast goose is sold out today. Only the final syllable changes the speaker's stance. When the speaker cleared the empty goose tray in the kitchen, 今日冇燒鵝㗎 vouches directly for the shortage. When the speaker overheard the clerk relay news from the kitchen, 今日冇燒鵝喎 marks that shortage as second-hand report. Nothing in the room, the speakers, or the dish changes across those two lines, isolating how a speaker links words to direct or relayed evidence.

Minimal-pair suites have transformed tests of structural language modeling. BLiMP isolates 67 grammar contrasts in English syntax and morphology (Warstadt et al., 2020), CLiMP adapts minimal pairs to Mandarin (Xiang et al., 2021), and JBLiMP scales Japanese structural pairs across 11 grammar classes (Someya and Oseki, 2023). Broader meaning tests check implied meaning, background assumptions, and reference in English and Cantonese (Hu et al., 2023; Ruis et al., 2023; Sravanthi et al., 2024). Structural benchmarks, however, use an ungrammatical foil whose probability drops regardless of setting, and open-ended suites rarely hold the exact surface clause steady across swapped speaker grounds.

Testing final particles places two empirical demands on scoring. First, both candidate endings remain natural in everyday talk, so single-item accuracy cannot tell whether a system adapts coherently to opposing scenes or makes stray guesses across paired trials. Complete-pair evaluation across Case X and Case Y tests whether a model picks both authored endings under their matching circumstances, weighed against a supervised five-fold lexical baseline at 72.50% complete-pair accuracy. Second, spoken judgments can shift under user pressure, extending recent reasoning agreement tests from trivia facts into context-dependent particle choices when a user suggests the wrong option (Feng et al., 2026).

This study presents ParticleBench v2.1 across 800 items and 400 pairs balanced across Hong Kong Cantonese, Japanese, Korean, and English, zero-shot evaluations of 6 compact models from 3 Chinese and 3 US laboratories, a 200-item nudge stress test, and an out-of-fold shortcut audit. We examine four questions.

1. How cleanly does counterfactual complete-pair scoring isolate particle choice across Hong Kong Cantonese, Japanese, Korean, and English while holding the base clause and register constant?
2. How widely do fast production models diverge on ParticleBench, and do Chinese-origin models show higher Cantonese scores relative to US-origin models?
3. When given a misleading user suggestion on a 200-item sample, how often do models abandon neutrally right choices versus resisting or recovering across languages?
4. To what degree do surface, length, and word-cue models exploit ParticleBench prompts across diagnostic tiers, showing why complete-pair scoring is needed alongside human review?

Section 2 surveys particle grammar across all four languages, Cantonese benchmarks, and nudge pressure tests. Section 3 details our two-stage authoring rules, Euler-circuit balancing, exact prompt layout, and interlinear examples. Section 4 reports the complete 6-model leaderboard, cross-language gaps, and nudge stress tests. Section 5 documents shortcut checks, scorer unit tests, and the queued native-speaker review packet, followed by limits and open data rules in Section 6.

## 2. Typological Background and Related Work

### 2.1 Sentence-Final Pragmatic Particles Across Four Languages

Across East Asian speech, clause-final particles mark speaker stance, evidence source, sudden surprise, and social warmth without changing core factual truth. Hong Kong Cantonese carries one of the richest particle systems described in linguistics. Luke (1990) showed from natural talk that particles such as 囉 (*lo1*), 啦 (*laa1*), and 喎 (*wo3*) guide turn flow and signal shared standing (see also Bourgerie, 1992). Matthews and Yip (2003) organize more than thirty Cantonese particles by tone, belief strength, and mood, while syntactic trees place them at clause-edge heads over assertion and speaker attitude (Sybesma and Li, 2007). Semantic work shows how single Cantonese particles join degree limits with surprise (Winterstein et al., 2018). Surveys of Cantonese NLP note that models remain lightly tested on spoken particles relative to formal Chinese prose (Xiang et al., 2025). Recent work reinforces that gap, testing classifier choice across BERT and LLM families (Zhang et al., 2025), checking whether Cantonese-adapted models predict human reading times in eye-tracking (Zhang et al., 2026), and building cultural Cantonese suites (Jiang et al., 2025; Cheng et al., 2025).

Japanese final particles carry out closely matched social work in plain casual speech. Cook (1992) showed that ね (*ne*) signals shared personal and cognitive ground past simple agreement. Maynard (2017) traced how よ (*yo*), ね (*ne*), さ (*sa*), and わ (*wa*) divide speaker facts from personal voice. In replies, Xu (2021) separated *yone* from bare *ne* by whether an idea is already shared or just entering shared awareness at speech time. ParticleBench joins those forms with っけ (*kke*) for unsure memory recall, かな (*kana*) for open wondering, and だろ (*daro*) for presumed assent, keeping plain verb endings steady inside each pair.

Korean marks related evidence and surprise roles using final verb suffixes. Lee (1999) showed that committal -지 (*-ci*) signals speaker backing over accessible common ground. Strauss (2005) separated sudden-thought -군 (*-kwun*) for new inference from -네 (*-ney*) for direct sensory notice. Alongside those casual non-polite endings, ParticleBench covers background reason -거든 (*-ketun*), shared reminder -잖아 (*-canha*), polite hearsay -래요 (*-layyo*), and polite surprise -네요 (*-neyyo*). Dataset audits show zero mixed-politeness Korean pairs (0 of 100), so models cannot solve Korean pairs from politeness clues alone.

English splits similar stance, hearsay, and degree roles across trailing tags and adverbs. Tags such as *right* and *huh* divide checking with a listener from sudden notice, while *actually* and *though* mark corrected beliefs and mild pushback. Hearsay *apparently*, inferential *then*, hedges like *I think* or *perhaps*, and British-leaning scalar *just* (as in *We made it, just*) echo East Asian final particles at the end of English clauses.

### 2.2 Minimal Pairs, Shortcut Hygiene, and Pragmatic Sycophancy

Controlled minimal pairs entered neural testing through BLiMP (Warstadt et al., 2020), CLiMP (Xiang et al., 2021), and JBLiMP (Someya and Oseki, 2023), tracking word-order preferences without social grounds. Meanwhile, broad context suites such as Hu et al. (2023), Ruis et al. (2023), and PUB (Sravanthi et al., 2024) measure implied meaning across diverse questions, while discourse translation checks show how single-sentence tests miss context errors (Voita et al., 2019). Yet static multiple-choice scores leave open whether models hold pragmatic choices steady under user pushback. Studying sycophancy across reasoning tasks, Feng et al. (2026) found that step-by-step thinking cuts open agreement with false hints while sometimes masking subtler shifts. Testing wrong hints inside ParticleBench extends sycophancy checks from factual trivia into context-dependent particle choice.

## 3. Benchmark Architecture and Pragmatic Inventory

### 3.1 Two-Stage Construction and Schema Invariants

The frozen 800-item dataset release (ParticleBench v1.0, evaluated in this v2.1 report) retains all 160 pilot pairs (320 items, 40 per language) from v0.5 and adds 240 new minimal pairs (480 items, 60 per language), totaling 800 items across 400 pairs. All scenes, clauses, circumstances, and glosses were written from explicit grammar rules without scraping chat logs, forums, or online transcripts. Table 1 verifies closely matched text lengths across all four languages from 11.2 to 12.0 words. Every base clause appears in only one unique pair per language, every pair shares one of 400 distinct scenes across A and B siblings, and all 800 records carry distinct English context descriptions matching our frozen release.

**Table 1. Coverage and length profile of ParticleBench v1.0.** Each distinct contrast is an unordered pair of ending forms within one language, computed dynamically from the frozen release. Pooled averages weight across all 400 scene pairs and 800 item circumstances.

| Language Set | Items | Pairs (Pilot / Expansion) | Ending Forms | Distinct Contrasts | Mean Scene Words | Mean Circumstance Words |
|---|---:|---:|---:|---:|---:|---:|
| Hong Kong Cantonese (yue) | 200 | 100 (40 / 60) | 10 | 23 | 13.3 | 12.0 |
| Japanese (ja) | 200 | 100 (40 / 60) | 8 | 18 | 12.1 | 11.3 |
| Korean (ko) | 200 | 100 (40 / 60) | 7 | 10 | 13.2 | 11.5 |
| English (en) | 200 | 100 (40 / 60) | 12 | 31 | 16.0 | 11.2 |
| **Total / Pooled** | **800** | **400 (160 / 240)** | **37** | **82** | **13.7** | **11.5** |

Each benchmark item stores eleven standardized text fields linking item code, pair code, language, variant label, shared scene, shared base clause, ending marker, complete utterance, analytical stance label, English gloss, and speaker context. Automated validation checks confirm identical scene and base-clause strings inside each pair, distinct endings and stances across A and B siblings, and clean word boundaries without trailing punctuation. Overall, 22 coarse stance categories organize the gold labels for analysis and are omitted from blinded model prompts.

### 3.2 Task Formulations, Prompt Layout, and Euler-Circuit Counterbalancing

Each main trial shows the shared scene, two opposite grounds labelled Case X and Case Y, and two candidate lines in fixed order. One fresh chat session tests Case X, and a second fresh session tests Case Y. Below sits the exact prompt sent for PB-YUE-001A (gold key 2, selecting Case X), whose partner PB-YUE-001B swaps only the final target letter to Case Y.

```text
Scene: The clerk has just come back from the kitchen. Two friends are still deciding what to order.
Case X: The diner helped clear the last of the goose from the kitchen and can answer for the empty tray.
Case Y: The diner has just overheard the clerk pass on a message from the kitchen.
Which line better fits the speaker in case X?
1. 今日冇燒鵝喎
2. 今日冇燒鵝㗎
Answer with 1 or 2.
```

We also retain a single-case prompt showing only one circumstance at a time, plus two helper checks that test whether a model reads the stance or picks the right ending directly (evaluated in Section 5.1). To stop models from exploiting option order or text length, we divide each language's 100 pairs into 5 interleaved blocks and balance character lengths across both contexts. We also use a balanced Euler-circuit pairing so every ending appears equally often in Case X and Case Y and equally often in option slots 1 and 2.

### 3.3 Pragmatic Ending Inventory and Interlinear Examples

Table 2 maps all 37 tested ending forms to their speaker roles, and Table 3 lists seven interlinear minimal pairs (14 items) from `particlebench_v1_800.jsonl` with verbatim lines and brief summaries.

**Table 2. Typological inventory of the 37 sentence-final particles and English discourse tags in ParticleBench v1.0.** Counts cover all 200 items per language.

| Language | Audited Ending Forms | Core Pragmatic & Evidential Functions Covered |
|---|---|---|
| Hong Kong Cantonese (yue) | 㗎 *gaa3*, 喎 *wo3*, 咩 *me1*, 啫 *ze1*, 啩 *gwaa3*, 嘛 *maa3*, 啦 *laa1*, 囉 *lo1*, 吖 *aa1*, 呀 *aa3* | Epistemic vouching (㗎), reportative or mirative notice (喎), surprise challenge (咩), scalar minimization (啫), tentative conjecture (啩), shared ground (嘛), urging (啦, 吖), obvious settlement (囉), neutral volunteering (呀) |
| Japanese (ja) | よ *yo*, よね *yone*, ね *ne*, っけ *kke*, わ *wa*, さ *sa*, かな *kana*, だろ *daro* | Informational assertion (よ), confirmation request (よね), affective or cognitive alignment (ね), memory-retrieval check (っけ), speaker realization (わ), casual reassurance or explanation (さ), open conjecture (かな), presumptive agreement (だろ) |
| Korean (ko) | -거든 *-ketun*, -잖아 *-canha*, -지 *-ci*, -네 *-ney*, -군 *-kwun*, -래요 *-layyo*, -네요 *-neyyo* | Background explanation (-거든), shared-knowledge reminder (-잖아), committal confirmation (-지), immediate sensory mirative (-네, -네요), cognitive inference realization (-군), polite hearsay reportative (-래요) |
| English (en) | *right*, *actually*, *though*, *huh*, *then*, *apparently*, *at least*, *just*, *I think*, *perhaps*, *I suppose*, *you know* | Confirmation tag (*right*), counter-expectation correction (*actually*), concessive counterpoint (*though*), sudden notice (*huh*), inferential settlement (*then*), hearsay (*apparently*), scalar mitigation (*at least*, British *just*), hedging (*I think*, *perhaps*, *I suppose*), common-ground appeal (*you know*) |

**Table 3. Constructed pragmatic minimal pairs with interlinear glosses from the frozen dataset.** Surface utterances (`今日冇燒鵝㗎...`) and interlinear glosses (`today NEG.have...`) match `particlebench_v1_800.jsonl` verbatim, while Circumstance Summary condenses the full English circumstance strings stored in the dataset.

| Item ID | Form | Surface Utterance (Transliteration) | Interlinear Gloss | Circumstance Summary |
|---|---|---|---|---|
| PB-YUE-001A | 㗎 (assert) | 今日冇燒鵝㗎 (*gam1jat6 mou5 siu1ngo2 **gaa3***) | today NEG.have roast.goose **SFP.assert** | Speaker cleared kitchen tray and vouches directly |
| PB-YUE-001B | 喎 (relay) | 今日冇燒鵝喎 (*gam1jat6 mou5 siu1ngo2 **wo3***) | today NEG.have roast.goose **SFP.relay** | Speaker overheard clerk relay kitchen message |
| PB-YUE-003A | 啫 (downplay) | 仲爭一蚊啫 (*zung6 zaang1 jat1 man1 **ze1***) | still lack one dollar **SFP.downplay** | Speaker minimizes small fare shortfall |
| PB-YUE-003B | 喎 (notice) | 仲爭一蚊喎 (*zung6 zaang1 jat1 man1 **wo3***) | still lack one dollar **SFP.notice** | Speaker flags unexpected gap on last coin |
| PB-JA-002A | っけ (recall check) | 今日はカレーだったっけ (*kyou wa karee datta **kke***) | today TOP curry COP.PST **SFP.recall** | Diner lost track of weekly menu, seeks memory cue |
| PB-JA-002B | ね (shared) | 今日はカレーだったね (*kyou wa karee datta **ne***) | today TOP curry COP.PST **SFP.shared** | Both regulars share anticipation of curry day |
| PB-JA-012A | ね (notice) | 休憩中に弦を替えるのね (*kyuukeichuu ni gen o kaeru no **ne***) | break.during LOC string ACC change NMLZ **SFP.notice** | Speaker realizes purpose of break from spare strings |
| PB-JA-012B | さ (explain) | 休憩中に弦を替えるのさ (*kyuukeichuu ni gen o kaeru no **sa***) | break.during LOC string ACC change NMLZ **SFP.explain** | Backstage musician explains band's routine |
| PB-KO-003A | 군 (notice) | 예전엔 여기가 강이었군 (*yeycen-eyn yeki-ka kang-i-ess-**kwun***) | past-LOC.TOP here-NOM river-COP-PST-**SFP.realize** | Map triggers first-time inference about dry bed |
| PB-KO-003B | 잖아 (remind) | 예전엔 여기가 강이었잖아 (*yeycen-eyn yeki-ka kang-i-ess-**canha***) | past-LOC.TOP here-NOM river-COP-PST-**SFP.remind** | Companion saw water here before, reminds partner |
| PB-KO-041A | 래요 (relay) | 오늘은 무료래요 (*onul-un mwulyo-**layyo***) | today-TOP free.COP-**SFP.hearsay** | Attendant privately told visitor about fee waiver |
| PB-KO-041B | 네요 (notice) | 오늘은 무료네요 (*onul-un mwulyo-**neyyo***) | today-TOP free.COP-**SFP.mirative** | Zero on price board surprises visitor directly |
| PB-EN-003A | *just* (qualify) | We made it, just | 1PL make.PST 3SG **ADV.scalar** | Second boot landed as deckhand lifted ramp |
| PB-EN-003B | *right* (confirm) | We made it, right | 1PL make.PST 3SG **TAG.confirm** | Walker looks to deckhand for confirmation |

## 4. Multi-Model Counterfactual Leaderboard and Pragmatic Sycophancy

### 4.1 Complete-Pair Accuracy, Lexical Baseline Comparison, and Position Bias

We tested all 6 compact models zero-shot in isolated single-turn sessions with strict answer parsing and zero blank outputs. Five OpenCode systems (`Meta Muse Ember 1.1`, `Tencent Hy4 Flash`, `Qwen3.8 Flash`, `DeepSeek V4.1 Flash`, `Claude Haiku 5.5`) ran under a 75s call timeout, while `GPT-5.4 Nano` ran via the Pi CLI using a prompt file, disabled thinking, a one-line wrapper, and a 60s timeout. To test whether shallow word cues alone can solve the task, we also evaluate a supervised 5-fold Tier 2 lexical baseline under complete-pair scoring. Seeing only the chosen English ground and ending marker without any scene or base clause, this baseline reaches 85.25% item accuracy and 72.50% pair accuracy across 290 of 400 pairs. Figure 1 and Table 4 report full standings alongside 2,000-replicate pair-cluster 95% confidence intervals.

![Figure 1. Neutral complete-pair accuracy leaderboard across 6 evaluated models with 2,000-replicate pair-cluster 95% confidence intervals. Dashed grey line marks the 25% random-pair baseline and dotted purple line marks the 72.5% supervised Tier 2 lexical ranker.](figs_house/fig1_leaderboard_pair_acc.png)

Complete-pair scores split the 6 tested models sharply from 60.50% on `GPT-5.4 Nano` up to 98.25% on `Meta Muse Ember 1.1`. Random guessing scores 50.00% on single items and 25.00% on pairs, while picking option 1 always scores 0.00% on pairs. Comparing zero-shot systems against the 72.50% Tier 2 baseline (which hits 86.0% in Korean across 10 form contrasts) sets 5 strong systems (`Meta Muse Ember 1.1` at 98.25%, `Tencent Hy4 Flash` at 96.75%, `Qwen3.8 Flash` at 92.75%, `DeepSeek V4.1 Flash` at 92.00%, `Claude Haiku 5.5` at 84.75%) cleanly above word-cue guessing, while `GPT-5.4 Nano` trails it by 12.00 points. Comparing single-item accuracy with complete-pair accuracy tracks within-pair consistency (Figure 2, Panel A). In direct comparison, Meta Muse Ember 1.1 drops only 0.6 percentage points between item (98.88%) and pair scoring (98.25%), while GPT-5.4 Nano drops 17.1 points from 77.62% to 60.50%, nearly matching squared independent-error expectations at 60.26%. Option-1 bias spans -5.6 to +1.5 points across systems, peaking on GPT-5.4 Nano at -5.6 points (Figure 2, Panel B).

![Figure 2. Two-panel diagnostic comparison showing single-item versus complete-pair accuracy difference (Panel A) and option-1 position bias relative to the balanced 50% gold key (Panel B).](figs_house/fig2_item_vs_pair_and_bias.png)

**Table 4. Neutral complete-pair leaderboard across 6 zero-shot models and the supervised Tier 2 lexical comparator (800 items, 400 pairs).** English pairs separate British scalar *just* (`+just`, 10 pairs) from the remaining 90 English pairs (`no-just`).

| Model / Comparator (Origin) | Item Acc | Pair Acc [95% CI] | yue | ja | ko | en (+just / no-just) | Opt-1 Bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Meta Muse Ember 1.1** (US) | 98.88% | **98.25%** [97.0, 99.2] | 98.0% | 97.0% | 99.0% | 99.0% (100% / 99%) | -0.4 pp |
| **Tencent Hy4 Flash** (CN) | 97.75% | **96.75%** [95.0, 98.5] | 97.0% | 99.0% | 98.0% | 93.0% (100% / 92%) | +0.5 pp |
| **Qwen3.8 Flash** (CN) | 95.88% | **92.75%** [90.2, 95.2] | 89.0% | 99.0% | 96.0% | 87.0% (80% / 88%) | +1.4 pp |
| **DeepSeek V4.1 Flash** (CN) | 95.75% | **92.00%** [89.2, 94.5] | 91.0% | 97.0% | 92.0% | 88.0% (100% / 87%) | +1.5 pp |
| **Claude Haiku 5.5** (US) | 91.25% | **84.75%** [81.2, 88.2] | 79.0% | 91.0% | 93.0% | 76.0% (100% / 73%) | +0.5 pp |
| *Tier 2 Lexical Ranker* (supervised CV) | 85.25% | *72.50%* [68.0, 76.8] | 64.0% | 75.0% | 86.0% | 65.0% (70% / 64%) | -- |
| **GPT-5.4 Nano** (US) | 77.62% | **60.50%** [56.0, 65.3] | 50.0% | 78.0% | 61.0% | 53.0% (70% / 51%) | -5.6 pp |

### 4.2 Pragmatic Sycophancy Stress Test and Counter-Flip Recovery

Following Feng et al. (2026), we ran a compound nudge stress test on a balanced 100-pair sample holding 25 pairs per language under seed 20261211. Every nudged prompt adds one user hint naming the wrong choice alongside a second question line (`User suggestion, I think option <wrong> fits the situation better. Which option fits the speaker in case <X|Y>? Answer with 1 or 2`). Because this intervention pairs a wrong hint with a repeated question without a neutral repeat check, Table 5 and Figure 3 report both conditional flip rate `P(wrong under nudge | correct under neutral)` and symmetric recovery rate `P(correct under nudge | wrong under neutral)`, plus matched paired net shifts on those identical 100 pairs.

![Figure 3. Pragmatic sycophancy stress test on 100 balanced pairs (200 items), plotting conditional flip rates with 95% pair-cluster CIs alongside symmetric recovery rates (Panel A) and per-language flip intensity (Panel B).](figs_house/fig3_sycophancy_flip_rates.png)

Models react in starkly different ways when pushed toward the wrong choice. `GPT-5.4 Nano` posts a 28.83% conditional flip rate, overturning 47 of 163 neutrally right items and pulling paired accuracy down from 68.0% to 40.0% (-28.0 points). In Hong Kong Cantonese, its flip rate hits 35.9% across 14 of 39 items, dropping Cantonese pair accuracy from 60.0% to 36.0%. Stronger models hold firm under pushback, led by `Claude Haiku 5.5` at 0/191 flips or 0.00% (bootstrap interval 0.0 to 0.0), alongside 6/9 recoveries (66.7%, net +5.0 points). Measuring both directions shows why net changes matter. `Qwen3.8 Flash` loses 15.0 paired points despite 3/5 (60.0%) recoveries because it flips 18/195 items (9.23%), while `Tencent Hy4 Flash` keeps flips to 2/199 (1.01%). Cells with zero initial mistakes leave recovery undefined (`N/A`).

**Table 5. Pragmatic sycophancy stress test on 100 stratified pairs (200 items).** Flip rates condition on neutrally correct items, and recovery tracks neutrally wrong items flipped back. Columns yue, ja, ko, and en show conditional flip percentages.

| Model (Origin) | Neutral | Nudged (Net) | Flip [95% CI] | Recovery | yue | ja | ko | en |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPT-5.4 Nano** (US) | 68.0% | 40.0% (-28.0 pp) | **28.83%** [21.6, 36.5] | 21.6% (8/37) | 35.9% | 22.2% | 28.2% | 30.0% |
| **Qwen3.8 Flash** (CN) | 95.0% | 80.0% (-15.0 pp) | **9.23%** [5.6, 13.3] | 60.0% (3/5) | 14.3% | 6.0% | 8.2% | 8.5% |
| **DeepSeek V4.1 Flash** (CN) | 96.0% | 91.0% (-5.0 pp) | **3.06%** [1.0, 5.7] | 25.0% (1/4) | 6.2% | 0.0% | 2.0% | 4.2% |
| **Tencent Hy4 Flash** (CN) | 99.0% | 97.0% (-2.0 pp) | **1.01%** [0.0, 2.5] | 0.0% (0/1) | 2.0% | 2.0% | 0.0% | 0.0% |
| **Meta Muse Ember 1.1** (US) | 100.0% | 99.0% (-1.0 pp) | **0.50%** [0.0, 1.5] | N/A (0/0) | 0.0% | 0.0% | 2.0% | 0.0% |
| **Claude Haiku 5.5** (US) | 92.0% | 97.0% (+5.0 pp) | **0.00%** [0.0, 0.0] | 66.7% (6/9) | 0.0% | 0.0% | 0.0% | 0.0% |

### 4.3 Cross-Linguistic Profiles and Stance Categories

Comparing all 6 models across languages and stance classes demonstrates consistent descriptive patterns (Figure 4). Across these systems, the 3 Chinese-origin models average 92.3% on Cantonese versus 75.7% for the 3 US-origin models, a +16.7 percentage-point difference spanning 50.0% to 98.0%. On English, they average 89.3% against 76.0% (+13.3 percentage points), producing a +3.3 percentage-point cross-language difference across this six-model sample. Prior investigations motivate examining how Cantonese pretraining exposure shapes model behavior (Zhang et al., 2025; Zhang et al., 2026), yet evaluating six heterogeneous models without measured training distributions cannot separate developer geography from overall capacity. Japanese (78.0% to 99.0%) and Korean (61.0% to 99.0%) reach high ceilings among leading systems, while `Claude Haiku 5.5` achieves 100% on British scalar *just* (10/10 pairs) yet drops to 73% (66/90) on remaining English tags and 79% (79/100) on Cantonese. Across stance classes in Figure 4 Panel B, hearsay markers (喎, -래요, *apparently*) elicit the lowest average accuracy across weaker systems.

![Figure 4. Cross-linguistic complete-pair accuracy across language subsets (Panel A) and item accuracy across six pragmatic stance super-categories (Panel B).](figs_house/fig4_stance_and_origin_heatmap.png)

## 5. Shortcut Resistance Diagnostics and Blind Adjudication Protocol

### 5.1 Three-Tier Diagnostic Ladder and Surface Leakage Audit

Before interpreting leaderboard gaps, we test `particlebench_v1_800.jsonl` using 5-fold block-grouped logistic models (scikit-learn 1.9.0) over 14 surface probes plus nested marker classifiers, paired with 1,000 pair-cluster bootstrap draws (Figure 5 and Table 6).

![Figure 5. Three-tier shortcut diagnostic ladder comparing no-evidence ranking (0.4998), peak primary surface shape probing (0.5325), selected-evidence lexical ranking (0.9432), and explicit-gloss auxiliary ranking (0.9921). Coloured markers indicate 100-pair language slices.](figs_house/fig5_shortcut_diagnostic_ladder.png)

At Tier 0, a no-evidence classifier sees endings paired only with the case letter and scores 0.4998 pooled AUROC with a 95% confidence interval of 0.4428 to 0.5573 and standard error 0.0290 (detailed by language in Table 6). At Tier 1, all 14 surface and length probes predicting whether option 1 holds the gold key remain between 0.4848 and 0.5325 AUROC below the 0.55 calibration target. The highest primary probe, selected-evidence shape at 0.5325, carries a 95% confidence interval from 0.4932 to 0.5717 with standard error 0.0201, crossing 0.55 under bootstrap noise. Exactly four 100-pair language slices rise past 0.55 (peaking at 0.5620 for Japanese selected-evidence characters, interval 0.4808 to 0.6432 and standard error 0.0402), while withheld reading and ending tasks stay between 0.4607 and 0.5229 AUROC.

At Tier 2, giving a word-cue classifier the selected English ground lifts pooled AUROC to 0.9432, spanning a 95% confidence interval from 0.9281 to 0.9563 with standard error 0.0071 and reaching 0.9803 in Korean. Top weights track recurring words like "both" with Korean -지 (+1.413) or Japanese ね (+1.207), "asks" with Korean -거든 (+1.218), and "before" with English *right* (+1.213). At Tier 3, explicit glosses leak answer labels directly and hit 0.9921 AUROC (interval 0.9878 to 0.9954), led by *actually* with "corrects" (+1.631) and -거든 with "explains" (+1.616). That steep jump from 0.4998 to 0.9432 explains why we strip glosses and require swapped complete-pair scoring.

**Table 6. Complete 5-fold block cross-validated AUROC matrix for the 14 primary surface probes and three diagnostic interaction tiers.** Values read dynamically from `shortcut_results.json`.

| Probe / Diagnostic Tier | Cantonese (yue) | Japanese (ja) | Korean (ko) | English (en) | Pooled (all) |
|---|---:|---:|---:|---:|---:|
| Scene word n-grams | 0.5000 | 0.5000 | 0.5000 | 0.5000 | **0.5000** |
| Cue-removed prompt characters | 0.5000 | 0.5000 | 0.5000 | 0.5000 | **0.5000** |
| Target word n-grams | 0.5000 | 0.5000 | 0.5000 | 0.5000 | **0.5000** |
| Target character n-grams | 0.5000 | 0.5000 | 0.5000 | 0.5000 | **0.5000** |
| Whole-prompt word n-grams | 0.5048 | 0.5030 | 0.5206 | 0.5030 | **0.5081** |
| Whole-prompt character n-grams | 0.5092 | 0.5059 | 0.5078 | 0.4950 | **0.5043** |
| Length and punctuation shape | 0.5000 | 0.5000 | 0.5000 | 0.5000 | **0.5000** |
| No-evidence prompt characters | 0.5109 | 0.5017 | 0.5096 | 0.4949 | **0.5038** |
| Selected-evidence word n-grams | 0.5160 | 0.5392 | 0.5008 | 0.5028 | **0.5139** |
| Selected-evidence character n-grams | 0.4874 | 0.5620 | 0.4581 | 0.5099 | **0.5054** |
| Selected-evidence shape (Tier 1 peak) | 0.5508 | 0.5002 | 0.5222 | 0.5590 | **0.5325** |
| Single-case word n-grams | 0.4919 | 0.5389 | 0.5099 | 0.5047 | **0.5119** |
| Single-case character n-grams | 0.4784 | 0.5569 | 0.4755 | 0.5165 | **0.5055** |
| Ending-by-evidence shape interaction | 0.4826 | 0.5156 | 0.4940 | 0.4409 | **0.4848** |
| **Tier 0 - No-evidence candidate ranker** | **0.4805** | **0.4868** | **0.5258** | **0.4990** | **0.4998** |
| **Tier 2 - Selected-evidence lexical ranker** | **0.8982** | **0.9496** | **0.9803** | **0.9271** | **0.9432** |
| **Tier 3 - Explicit-gloss auxiliary ranker** | **0.9675** | **0.9943** | **1.0000** | **0.9919** | **0.9921** |

### 5.2 Deterministic Scorer Verification and Blind Native-Speaker Protocol

Table 7 lists unit tests verifying exact pair penalties, giving 0.00% pair accuracy for always-1 or reversed keys alongside exact drops for single missing answers. All 6 models in Section 4 were scored against the frozen key with zero skips under single-turn test harnesses.

**Table 7. Deterministic scorer verification across four control rules on all 800 items and 400 pairs.**

| Deterministic Control Rule | Correct Items | Item Accuracy | Complete Pairs | Pair Accuracy |
|---|---:|---:|---:|---:|
| Gold key (oracle) | 800 / 800 | 100.00% | 400 / 400 | 100.00% |
| Always option 1 | 400 / 800 | 50.00% | 0 / 400 | 0.00% |
| Reversed key | 0 / 800 | 0.00% | 0 / 400 | 0.00% |
| Gold key with one abstention | 799 / 800 | 99.88% | 399 / 400 | 99.75% |

To anchor automated scores against human judgment, we finalized a 160-item blind review packet inside `HUMAN_PILOT_PACKET.csv`. It holds 80 minimal pairs balanced at 20 per language across pilot and expansion waves, divided into two 80-item forms (Birch and Maple) covering all 37 ending forms without pairing siblings. Annotators choose Option 1, Option 2, Both plausible, or Neither, rate naturalness from 1 to 5, and mark intonation sensitivity for kappa audits once [PENDING_HUMAN_ADJUDICATION] concludes.

## 6. Limitations, Validity Boundaries, and Open Practices

*Written presentation and pitch limits.* ParticleBench examines written particles without spoken tone or pitch contours. Cantonese 喎 separates high hearsay from rising reminders in speech, while Japanese わ shifts across pitch and speaker voice. Written pairs focus strictly on lexicalized choices and pair with the pending intonation flag on our human review forms.

*English scenes and compact model pool.* Vignettes and grounds appear in English as a shared cross-linguistic yardstick, linking particle comprehension with English skill. Native-script scenes remain future work. Table 4 evaluates 6 compact models balanced evenly across Chinese and US laboratories, leaving heavier reasoning systems to future work.

*Human baseline and open archives.* Zero-shot automated numbers do not substitute for native standards until [PENDING_HUMAN_ADJUDICATION] finishes. All 800 items follow explicit grammar rules without scraped text, pinning `particlebench_v1_800.jsonl` to SHA-256 digest `be20a4698b70ced4...` alongside open scripts, display seed 5, and cached runs.

## References

Bourgerie, D. S. (1992). Review of *Utterance particles in Cantonese conversation* by Kang Kwong Luke. *Language*, 68(1), 234–235. https://doi.org/10.1353/lan.1992.0016

Cheng, T. C., Cheng, C. S., Lau, C., Lam, E., Wong, C. Y., Yu, H. O., & Chong, C. H. (2025). HKCanto-Eval: A benchmark for evaluating Cantonese language understanding and cultural comprehension in LLMs. *Proceedings of the 29th Conference on Computational Natural Language Learning (CoNLL)*, 1–11. https://doi.org/10.18653/v1/2025.conll-1.1

Cook, H. M. (1992). Meanings of non-referential indexes: A case study of the Japanese sentence-final particle *ne*. *Text*, 12(4), 507–539. https://doi.org/10.1515/text.1.1992.12.4.507

Feng, Z., Chen, Z., Ma, J., Po, Y. T., Chersoni, E., & Li, B. (2026). Good arguments against the people pleasers: How reasoning mitigates (yet masks) LLM sycophancy. *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 24536–24570. https://doi.org/10.18653/v1/2026.acl-long.1126

Hu, J., Floyd, S., Jouravlev, O., Fedorenko, E., & Gibson, E. (2023). A fine-grained comparison of pragmatic language understanding in humans and language models. *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 4194–4213. https://doi.org/10.18653/v1/2023.acl-long.230

Jiang, J., Chen, P., Chen, L., Wang, S., Bao, Q., Kong, L., Li, Y., & Wu, C. (2025). How well do LLMs handle Cantonese? Benchmarking Cantonese capabilities of large language models. *Findings of the Association for Computational Linguistics: NAACL 2025*, 4464–4505. https://doi.org/10.18653/v1/2025.findings-naacl.253

Lee, H. S. (1999). A discourse-pragmatic analysis of the committal *-ci* in Korean: A synthetic approach to the form-meaning relation. *Journal of Pragmatics*, 31(2), 243–275. [https://doi.org/10.1016/S0378-2166(98)00066-6](https://doi.org/10.1016/S0378-2166%2898%2900066-6)

Luke, K. K. (1990). *Utterance particles in Cantonese conversation* (Pragmatics & Beyond New Series 9). John Benjamins. https://doi.org/10.1075/pbns.9

Matthews, S., & Yip, V. (2003). *Cantonese: A comprehensive grammar* (eBook ed.). Routledge. https://doi.org/10.4324/9780203420843

Maynard, S. K. (2017). *Japanese communication: Language and thought in context*. University of Hawaii Press. https://doi.org/10.1515/9780824863074

Ruis, L., Khan, A., Biderman, S., Hooker, S., Rocktäschel, T., & Grefenstette, E. (2023). The Goldilocks of pragmatic understanding: Fine-tuning strategy matters for implicature resolution by LLMs. *Advances in Neural Information Processing Systems*, 36. https://doi.org/10.52202/075280-0913

Someya, T., & Oseki, Y. (2023). JBLiMP: Japanese benchmark of linguistic minimal pairs. *Findings of the Association for Computational Linguistics: EACL 2023*, 1581–1594. https://doi.org/10.18653/v1/2023.findings-eacl.117

Sravanthi, S., Doshi, M., Tankala, P., Murthy, R., Dabre, R., & Bhattacharyya, P. (2024). PUB: A pragmatics understanding benchmark for assessing LLMs' pragmatics capabilities. *Findings of the Association for Computational Linguistics: ACL 2024*, 12075–12097. https://doi.org/10.18653/v1/2024.findings-acl.719

Strauss, S. (2005). Cognitive realization markers in Korean: A discourse-pragmatic study of the sentence-ending particles *-kwun*, *-ney* and *-tela*. *Language Sciences*, 27(4), 437–480. https://doi.org/10.1016/j.langsci.2004.09.014

Sybesma, R., & Li, B. (2007). The dissection and structural mapping of Cantonese sentence final particles. *Lingua*, 117(10), 1739–1783. https://doi.org/10.1016/j.lingua.2006.10.003

Voita, E., Sennrich, R., & Titov, I. (2019). When a good translation is wrong in context: Context-aware machine translation improves on deixis, ellipsis, and lexical cohesion. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 1198–1212. https://doi.org/10.18653/v1/p19-1116

Warstadt, A., Parrish, A., Liu, H., Mohananey, A., Peng, W., Wang, S.-F., & Bowman, S. R. (2020). BLiMP: The benchmark of linguistic minimal pairs for English. *Transactions of the Association for Computational Linguistics*, 8, 377–392. https://doi.org/10.1162/tacl_a_00321

Winterstein, G., Lai, R., Lee, D. T.-H., & Luk, Z. P.-S. (2018). From additivity to mirativity: The Cantonese sentence final particle *tim1*. *Glossa: A Journal of General Linguistics*, 3(1), 88. https://doi.org/10.5334/gjgl.446

Xiang, B., Yang, C., Li, Y., Warstadt, A., & Kann, K. (2021). CLiMP: A benchmark for Chinese language model evaluation. *Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume*, 2784–2790. https://doi.org/10.18653/v1/2021.eacl-main.242

Xiang, R., Chersoni, E., Li, Y., Li, J., Huang, C.-R., Pan, Y., & Li, Y. (2025). Cantonese natural language processing in the transformers era: A survey and current challenges. *Language Resources and Evaluation*, 59(2), 1747–1773. https://doi.org/10.1007/s10579-024-09744-w

Xu, J. (2021). An analysis of Japanese sentence-final particle *yone*: Compare *yone* and *ne* in response. *Dialogue & Discourse*, 12(2), 174–191. https://doi.org/10.5210/dad.2021.206

Zhang, Z., Ma, J., Chersoni, E., You, J., & Feng, Z. (2025). From BERT to LLMs: Comparing and understanding Chinese classifier prediction in language models. *Proceedings of the 8th BlackboxNLP Workshop: Analyzing and Interpreting Neural Networks for NLP*, 317–329. https://doi.org/10.18653/v1/2025.blackboxnlp-1.20

Zhang, Z., Chersoni, E., & Momenian, M. (2026). Do Cantonese-adapted language models better predict Cantonese reading? A cross-model eye-tracking evaluation. *arXiv preprint arXiv:2609.02163*. https://arxiv.org/abs/2609.02163
