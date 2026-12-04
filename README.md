# DeFi Fraud Detection with Differential Privacy

**MSc dissertation · University of Warwick · 2026**

[![tests](https://github.com/itsashutoshpsingh/defi-fraud-detection-differential-privacy/actions/workflows/ci.yml/badge.svg)](https://github.com/itsashutoshpsingh/defi-fraud-detection-differential-privacy/actions/workflows/ci.yml)

**Across 1,296 configurations on public Ethereum and Bitcoin fraud data, the setting that decides whether a differentially private detector works depends on the mechanism: the private gradient booster beat the private random forest in 94.8% of 540 matched cells, and at ε 10 it lost 1.6% to 24.5% of non-private performance where the forest lost 62.0% to 91.5%.**

**Live page:** https://itsashutoshpsingh.github.io/portfolio/live/defi-fraud-detection-differential-privacy/

**New in December 2026:** one arm [re-run from scratch](#re-run-december-2026) with new code on the original data (16 of 17 checks agree), a [lab](#try-it-in-the-browser) that trains both private learners in the browser on 9,841 real Ethereum accounts, and [eight papers](#new-research-since-submission) from 2025 and 2026 read against the findings.

![The in-browser lab: a private booster trained at ε 1 on the real accounts, with its precision-recall curve against the same model without privacy](media/lab.png)

## How it works

![Method flow: four datasets, leakage control, random and temporal splits, the 1,296-run grid, lift, and the privacy audit](media/flow.svg)

## Screenshots

<p><img src="media/desktop.png" alt="Desktop view: the opening finding and headline numbers" width="70%"> <img src="media/phone.png" alt="Phone view of the opening" width="24%"></p>

![The re-run section: dissertation values against the December 2026 re-run](media/rerun.png)

This repository presents my MSc dissertation *Fraud Detection in Decentralised Finance: Privacy-Aware Analytics and Security Measures* (Ashutosh Pal Singh, University of Warwick, 2026). It holds:

- `docs/index.html`: a single static page, read like a paper: the three research questions and their answers, the finding, the problem, an animated method diagram, a trade-off explorer and nine results charts, the LINDDUN threat model, what it means for a compliance team, limits, corrections to the written report, a sourced 2026 update and how to cite. Light and dark themes. No libraries, no CDNs.
- `data/results.json`: every table the page draws from, transcribed from the report.
- `results/summary.json`: headline and metrics, generated from the data.
- `repro/`: the December 2026 re-run of the Farrugia arm: data fetch with hash check, both private learners, the 216-run grid, the audit and the membership check (Python). See [`repro/README.md`](repro/README.md).
- `results/rerun/`: its outputs: every run in `grid.csv`, the tests and comparisons in `summary.json`, and what screening dropped in `preparation.json`.
- `docs/lab/`: the in-browser lab: both learners in plain JavaScript (`lab-core.mjs`), run in a Web Worker, on the prepared and binned Farrugia data (`farrugia.json`).
- `tests/`: checks that the grid adds up to 1,296, that values sit in range, that every figure-read value agrees with Table 11 and Section 5.2, and that the summary and page match the data, that the re-run has the same 216 configurations on the same dataset, and that the lab reproduces the re-run's shape.
- `media/`: the walkthrough animation, the method diagram (`flow.svg`) and screenshots.

Lift below is PR-AUC divided by the fraud rate, so 1 is chance and anything at or below 1.30 means nothing was learned.

| Dataset arm | Chance PR-AUC | Booster, natural | Booster, parity | Forest, natural | Forest, parity |
|---|---|---|---|---|---|
| bccc_random | 0.08615 | 11.41 | 11.32 | 4.32 | 4.34 |
| bccc_temporal | 0.27227 | 1.82 | 1.65 | 1.34 | 1.27 |
| farrugia_random | 0.22350 | 4.14 | 4.02 | 1.17 | 1.96 |
| elliptic_random | 0.09735 | 8.31 | 7.77 | 1.00 | 5.65 |
| elliptic_temporal | 0.06292 | 10.51 | 10.42 | 1.00 | 4.42 |
| elliptic2_random | 0.02329 | 1.11 | 1.08 | 1.00 | 1.08 |

*Lift at ε 10 (report Table 11).*

## The question

A crypto firm in the EU must detect market abuse under MiCA Article 92, minimise personal data under the GDPR, and be able to justify each suspicious transaction and order report under Commission Delegated Regulation (EU) 2025/885. Differential privacy gives one dial for the privacy side, the budget ε. No published study had measured what that dial costs on on-chain fraud data.

Research questions:

1. **RQ1.** Under what conditions is differentially private fraud detection viable on public on-chain transaction data, and how do detection performance, the privacy budget and the minority-class share interact?
2. **RQ2.** How far do common evaluation designs overstate detection performance, measured as the gap between a stratified random split and a temporally ordered split on the same data, features and model?
3. **RQ3.** How can five fraud types (rug pulls, flash-loan exploits, wash trading, bot attacks and MEV, suspicious wallets) be mapped to the detection duties of MiCA and Delegated Regulation 2025/885 and to the privacy limits of the GDPR and EDPB Guidelines 02/2025, as a control set that can be evaluated?

## Method

- **Data.** Four public datasets over two chains and three labelling regimes, as six arms:
  - BCCC-DeFiFraudTrans-2025: 1,026,867 Ethereum transactions, 88,793 fraud (8.647%), from 9,374 wallets, 2017 to 2024, labels from Etherscan tags. Random and temporal arms.
  - Farrugia accounts: 9,841 Ethereum accounts, 2,179 illicit (22.142%), labels from Etherscamdb and Etherscan's phishing list.
  - Elliptic: 46,564 labelled Bitcoin transactions, 4,545 illicit (9.761%), labelled by analysts. Random and temporal arms.
  - Elliptic2: Bitcoin subgraphs with ten structural features, 2.329% illicit.
- **Mechanisms.** A differentially private random forest (Fletcher and Islam, via diffprivlib), which picks split points at random and spends budget only on leaf labels, and a differentially private gradient booster after Grislain and Gonzalvez, reimplemented in NumPy, which picks splits from the data and spends budget on structure.
- **Grid.** Five budgets (ε 0.5, 1, 3, 5, 10) × six training balances (natural, 50%, 20%, 10%, 5%, 2%) × three seeds, for both mechanisms, plus a non-private boosted-tree and random-forest control at every balance: 216 configurations per arm, 1,296 in total. Balance is changed only by dropping rows, never by synthesising them, and the test set always stays at the natural rate.
- **Leakage control.** A column called `flag` correlated with the label at 1.0000: it was the label shipped as a feature. Every column is screened by two signatures (constant within class but different across classes; |r| ≥ 0.98 with the label), row-index columns are dropped, imputation uses the training partition only, and 26 heavy-tailed columns are compressed by signed log1p.
- **Split construction.** Block order on the primary dataset mixes time with a sampling artefact (59.01% fraud in one block decile), and no temporal cut gives comparable base rates: at a 70% cut the test set has 27.227% fraud against 0.684% in training. So a stratified random split is the primary arm and the temporal split is reported beside it.
- **Assurance.** A one-run privacy audit (Steinke, Nasr and Jagielski, 2023); membership inference with a signed per-class advantage and a blind baseline; and explanation stability as top-15 feature overlap, by split frequency and by permutation importance.

The report names the resulting decision procedure PENGUIN: screen the data, calibrate the class balance, *then* set the budget, and report four assurance measures together.

## Key results

1. **The binding parameter belongs to the mechanism.** For the forest, class balance outweighs the budget on every arm (variance ratios 20.6:1 to 3,644,225.8:1), and the budget fails Kruskal-Wallis significance on five of six arms. For the booster the budget is significant on all six arms (ε² 0.32 to 0.86) and balance on only two.
2. **Greedy beats random splitting.** The booster scores higher in 94.8% of 540 matched cells, median lift advantage 2.99 (bootstrap 95% CI 2.72 to 4.06, Wilcoxon p = 2.9 × 10⁻⁸⁴). At ε 10 and the natural rate the advantage is 2.6× to 10.5×.
3. **Privacy cost differs tenfold.** At ε 10 the booster loses 1.6% of non-private performance on bccc_random; the forest loses 62.8%. On the Elliptic arms the forest sits at exactly chance (lift 1.00) at the natural rate and recovers to 5.65 and 4.42 only at parity.
4. **Split design moves results more than any model choice.** Same booster: lift 11.41 on the random split, 1.82 on the temporal split.
5. **Reasons do not survive privatisation.** The forest's feature ranking has rank correlation −0.119 to 0.054 with the non-private model. The booster keeps more: 2.00 to 9.33 of its top 15 features against a chance overlap of 1.36 to 5.92 (Table 15), with rank correlations of 0.439 and 0.572 where reported.
6. **The audit is weak, and says so.** No private model audits above ε 0.014, but the unprotected forest audits at only 0.244, so the attack is weak rather than the models proven safe.
7. **Membership audits fail under temporal splits.** A blind model separates train from test at 0.9459 and 0.9983 without seeing the detector, so any advantage there measures the calendar, not memorisation.
8. **A non-result.** Every Elliptic2 configuration sits between lift 1.00 and 1.13, controls included: ten structural features are not enough.

## LINDDUN controls

| Control | Threat | Residual risk |
|---|---|---|
| C1 Exclude identifiers, hashes and addresses; record each exclusion | T1 Linking, T2 Identifying | Low |
| C2 Screen for label proxies by two independent signatures | T2 Identifying | Low |
| C3 Train under differential privacy and record the budget | T5 Data disclosure | Medium |
| C4 Declare per-feature bounds in advance | T5 Data disclosure | **High** (not implemented) |
| C5 Membership audit with per-class signed advantage | T4 Detecting | Low (invalid under temporal splits) |
| C6 Rebalance by discarding majority rows, never by synthesis | T5 Data disclosure | Low |
| C7 Record that explanations are not stable under privacy | T7 Non-compliance | Medium |
| C8 Choose the operating point by cost ratio | T7 Non-compliance | Medium |
| C9 Record that erasure is impossible at source | T3 Non-repudiation | **High** (not solvable in the pipeline) |
| C10 Publish a processing notice | T6 Unawareness | **High** (not implemented) |

The answer to RQ3 is "partly": detection and privacy can be met together, but justification cannot on this evidence, which is the new threat T7.

## Re-run, December 2026

The Farrugia arm was rebuilt end to end with new code written from the method chapter (`repro/`), on the original authors' file fetched at a pinned commit and checked by SHA-256. All 216 configurations, the audit, the membership check and the explanation overlap were run.

| Check (Farrugia arm) | Dissertation | Re-run |
|---|---|---|
| Booster lift, ε 10, natural / parity | 4.14 / 4.02 | 4.15 / 3.94 |
| Forest lift, ε 10, natural / parity | 1.17 / 1.96 | 1.36 (seeds 1.00 to 1.60) / 1.83 |
| Privacy cost at ε 10, booster natural / parity | 6.9% / 9.4% | 6.7% / 11.0% |
| Privacy cost at ε 10, forest natural / parity | 73.6% / 55.7% | 69.6% / 59.1% |
| Budget significant: booster / forest | yes (ε² 0.86) / no (p 0.759) | yes (ε² 0.55) / no (p 0.978) |
| Balance significant: forest / booster | yes / no (p 0.274) | yes / **yes (p 6.5 × 10⁻⁵)** |
| Booster wins matched cells | 94.8% of 540 (all arms) | 97.8% of 90 (this arm) |
| Top-15 overlap, booster (split / permutation), chance | 9.00 / 9.33, 5.92 | 8.67 / 9.67, 5.92 |
| Highest audited ε, private; non-private forest | 0.014; 0.244 (pooled) | 0.000; 0.224 |
| Blind baseline; non-private forest advantage fraud / legit | 0.5195; 0.134 / 0.106 | 0.4999; 0.142 / 0.098 |

16 of 17 checks agree (the page lists all 17 and the rule for each). The one that differs is booster balance. Farrugia is 22.1% fraud, so the 20, 10, 5 and 2% balances need fraud rows dropped. The dissertation's Figure 8 reads identical lifts at those four balances and the natural rate for both learners, which is what an unchanged training set would give; the re-run drops the rows and the booster falls to lift 2.86 at 2%.

The re-run also found that the source file's `Index` column correlates with the label at −0.316 (all legitimate accounts come first, each block numbered from 1), that 25 legitimate addresses appear twice, and that seven ERC-20 columns are empty for every account. The same 38 features survive screening, which is why the chance overlap matches exactly.

## Try it in the browser

The live page's lab trains the private booster or the private forest on the real accounts in a Web Worker, in well under a second: pick ε from 0.1 to 20, a training balance and a seed, and it reports lift, the cost against the same learner without privacy, a precision-recall curve and how many of the 15 most-used features survive. Two further views show the exponential mechanism's choice at the root split as ε changes, and a 24-model sweep against the Python re-run. Features are binned into 32 levels, so lifts differ from the Python re-run by a few hundredths.

## New research since submission

Eight papers read against the findings, each linked on the page: one-run audit limits and improvements (Keinan, Shenfeld and Ligett; Xiang et al.; Agrawal et al.), Ethereum phishing evaluation pitfalls (Alghuried and Mohaisen, NDSS 2026) and random-split-only reporting (Tran et al.), the temporal drop on Elliptic (Khaleghpour and McKinney: ROC-AUC 0.977 on validation, 0.853 on the later test period), temporal graph detection (PhishEye, CCS 2026), and the cost of DP-SGD in federated payment fraud (Roth et al.: F1 0.920 without privacy, 0.879 at ε 10).

## Limits

- **Only one arm is re-run.** The results section is transcribed from the dissertation's tables and text. The Farrugia arm is re-run with new code (above); the other five arms are not: BCCC-DeFiFraudTrans-2025, Elliptic and Elliptic2 were not fetched for this re-run.
- Lift at ε 1, 3 and 5, and at the 2, 5, 10 and 20 per cent balances, appears in the report only as plots (Figures 7 and 8). Those values are read from the figure images and labelled as such; see *Values read from figures* below.
- Labels on the primary dataset are Etherscan tags, a proxy for fraud rather than fraud itself.
- The booster is a reimplementation; feature bounds were derived from training data, which spends budget the reported ε does not count.
- The threat model covers one pipeline and was assessed by its author.

## Values read from figures

Figures 7 and 8 plot lift at every budget (natural balance) and every balance (ε 10); the report tabulates only ε 10 at natural and parity. To show the full curves, each marker centre was located by colour in the 2,047-pixel-wide figure image and converted to lift against the panel's tick marks. Precision is one pixel, which in lift units is:

| Arm | Figure 7 (budget) | Figure 8 (balance) |
|---|---|---|
| bccc_random | ±0.027 | ±0.027 |
| bccc_temporal | ±0.003 | ±0.005 |
| farrugia_random | ±0.009 | ±0.009 |
| elliptic_random | ±0.020 | ±0.023 |
| elliptic_temporal | ±0.026 | ±0.029 |
| elliptic2_random | ±0.001 | ±0.001 |

Every ε 10 point read from the figures, natural and parity, agrees with Table 11 within one pixel, and the read change from ε 0.5 to 10 agrees with the changes stated in Section 5.2 within two. The tests check both. The values are in `data/results.json` under `figure_reads`.

## Corrections to the written report

Checking every table against the text turned up places where the two disagree. The page and the data follow the tables. The main ones:

- The abstract gives the balance-to-budget variance ratio as 31:1 to 1,219:1 on every arm; Table 12 gives 20.6:1 to 3,644,225.8:1 for the forest and 0.1:1 to 0.5:1 for the booster.
- The abstract's "lift of up to 9.81" and "17 of 30 combinations" appear in no results table.
- The temporal arm is described as a 90% cut in a restricted range, but its chance level (0.27227) matches the 70% full-range cut.
- Retained feature counts are given as 139 and 137, with 32, 33 or 34 columns excluded.
- The forest's explanation overlap is said to be at or below chance on every arm; Table 15 puts it above chance on four of five arms by split frequency.

The full list of twelve is on the page and in `data/results.json` under `inconsistencies`.

## 2026 update

Checked against primary sources, accessed 2 December 2026.

- **MiCA's transitional period ended on 1 July 2026.** ESMA's statement of 23 June 2026 tells unauthorised crypto-asset service providers to wind down while keeping AML/CFT controls, including transaction monitoring and suspicious transaction reporting, running. The Article 92 detection duty now covers every provider active in the EU. [ESMA75-113276571-1710](https://www.esma.europa.eu/sites/default/files/2026-06/ESMA75-113276571-1710_Public_Statement_MiCA_transitional_period_ends.pdf)
- **AMLA holds the EU AML/CFT mandates.** On 1 January 2026 the EBA completed the transfer of all its AML/CFT mandates to AMLA, which will also directly supervise 40 of the most complex institutions or groups. [AMLA press release](https://www.amla.europa.eu/eba-and-amla-complete-handover-amlcft-mandates_en)
- **FATF, 16 July 2026.** 83% of surveyed jurisdictions have passed Travel Rule legislation (73% in 2025); DeFi is named as a possibly growing gap, and most identified on-chain illicit activity now involves stablecoins. The report's Ethereum labels run from 2017 to 2024, so label coverage should be re-checked before reuse. [FATF](https://www.fatf-gafi.org/en/news/targeted-updated-va-vasps-2026.html)
- **Bybit, 21 February 2025.** The FBI attributes the theft of about 1.5 billion USD from the exchange to North Korea (TraderTraitor) and asks exchanges, DeFi services and analytics firms to block transactions linked to the laundering addresses. The loss came from an exchange compromise, outside the five fraud types; the follow-up is suspicious-wallet tracing, where a DP-trained classifier is still the unmeasured case. [FBI IC3 PSA](https://www.ic3.gov/PSA/2025/PSA250226)
- **NIST SP 800-226 (March 2025)** is final: guidelines for evaluating differential privacy guarantees, with a pyramid of factors and a list of privacy hazards. The report uses it to argue a declared ε is not evidence; its audit and its unmet control C4 are what a reviewer would check against it. [NIST CSRC](https://csrc.nist.gov/pubs/sp/800/226/final)

## Run the checks

```
node scripts/build.mjs   # regenerate results/summary.json and the data embedded in docs/index.html
node --test              # Node 22, no dependencies
```

To re-run the experiments themselves, see [`repro/README.md`](repro/README.md).

## How to cite

```
Pal Singh, A. (2026) Fraud Detection in Decentralised Finance: Privacy-Aware
Analytics and Security Measures. MSc dissertation. University of Warwick.
https://itsashutoshpsingh.github.io/portfolio/live/defi-fraud-detection-differential-privacy/
```

## Licence

Code (scripts, tests, page markup and scripts) is MIT. The written content and the transcribed results are © 2026 Ashutosh Pal Singh. Fonts are under the SIL Open Font License. See `LICENSE`.
