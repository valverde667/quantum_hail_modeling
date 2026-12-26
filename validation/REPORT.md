# [q-hail] Classical numerical validation and reproduction

**25 December 2026 | Review only.** Source baseline `aa709c419cfa8274a701471ff35c9d5918f7ea76` (main); historical PMF bug reproduced from `88fb2b5`, fixed in `9b219a8a5ba1a97e18a24cf2bba643423761e0c6`. Original scripts are untouched. All simulations in this audit are classical, from the repository's NOAA exports and synthetic severity functions. No insurance claim data, quantum experiments, or manuscript edits were used. This is a validation of an illustrative proxy-loss model, not an insurance loss calibration.

## Executive conclusion

**The inconsistencies are computational, not merely editorial.** The old lookup mean and standard deviation match the manuscript to rounding *analytically* when both a probability-label mismatch and the order-dependent integer cast are retained. The unscaled Gamma mean and tails are consistent with the old PMF mismatch; its listed SD matches the corrected PMF. The scaled Gamma caption matches the committed calibration, whereas the table closely matches an uncommitted shape override that leaves the scale map stale. The exact original random streams, arrays, sample sizes, and figure-generation session have not been recovered, so we can establish root mechanisms and their quantitative fingerprints, not prove exact historical file lineage.

The old annual proxy loss of 2.76 is not a valid calibration target. Exact corrected lookup mean is **0.62**, SD **0.664748**, VaR95 **1.9**, ES95 **2.55778124**. A finite positive-dispersion Gamma cannot exactly match *both* the correct lookup conditional means and its aggregate variance. Two transparent review scenarios are evaluated rather than selecting a new dispersion to mimic old results.

## Reproduction design

- Historical numerical bodies executed from the pinned Git revisions (omit plotting imports/output only; select lookup or Gamma explicitly; inject the byte-matched reconstructed table; seed the legacy global RandomState with 42 and keep script default_rng(42)). This is a deterministic *diagnostic replay* of the historical logic, not the unrecovered original random sequence. `scaled_dirty_override` inserts only the observed Mac working-tree line `k = 0.0691` after calibration, leaving theta_map unchanged. The local tracked base was 70b4de1 with dirty MC_hail (comment only) and calibrated script. No local edits were overwritten.
- Run eight 100,000-year historical/counterfactual paths. Corrected code uses four independent, explicitly seeded NumPy Generator streams (SeedSequence(42).spawn(4): count, season, size, severity), fixed 20,000-year chunks. Corrected lookup sums in exact integer tenths to prevent binary floating point from splitting atoms. Corrected unscaled Gamma retains per-event rounding to cents from the original. Scaled Gamma retains no extra rounding. Report first 100,000 and all 1,000,000 years of each corrected path, not independent replication. Independent strict-county 1M sensitivity uses the same seed design. This addresses manuscript sample size while retaining the 100k historical configuration for diagnosis.
- Risks calculated from each saved annual array, verified independently by sorted top-tail sums and direct moments. Distinguish event severity from the aggregate annual sum. Observed maxima are realization- and sample-size-dependent, not theoretical bounds. The original numerical configuration uses Python 3.11.8, NumPy 2.3.0, pandas 2.3.0, SciPy 1.15.3 in the local environment; audit archive Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, Matplotlib 3.10.8. The local diagnostic 100k values agreed with the archived cloud results. No guarantee of bit-identical replay across other dependency versions/platforms.

## Data provenance and PMFs

[NOAA NCEI Storm Events Database](https://www.ncei.noaa.gov/access/storm-events-database/), dataset ID [gov.noaa.ncdc:C00510](https://www.ncei.noaa.gov/access/metadata/landing-page/bin/iso?id=gov.noaa.ncdc%3AC00510), source [official documentation](https://www.ncei.noaa.gov/access/storm-events-database/database-details) and [FAQ](https://www.ncei.noaa.gov/access/storm-events-database/faq) checked 25 Dec 2026. Hail magnitude in inches. Do not refresh the live data: historical files already tracked in Git match the local source SHA256 checksums. Original download timestamp unknown; repository history dates the exports to 2025. No NOAA property-damage fields used. Inputs (SHA256 in `results/manifest.json`):

- 1980–2000, 471 raw records; 2001–2017, 436; 2018–2024, 350. Total 1,257: no duplicate EVENT_ID. Two magnitudes zero, two missing/non-numeric. Legacy preprocessing yields 1,255 rows before final missing-magnitude removal, 1,253 records used, all 45 calendar years represented. Legacy raw-file order **1980–2000, 2018–2024, 2001–2017** reconstructs local concat byte for byte, SHA256 `30c874ed09b3a475b92bc47b7fd715a25c442d226c65803dfae3509a97ea25d0`. File order changes the *wrong* unsorted mapping, hence it is scientifically material for forensic replay.
- Region was intended to be Tarrant County, Texas. Nine raw records are other Texas forecast zones (7 valid positive magnitudes retained, 2 missing). Thus the full original snapshot is not strictly county-only. Preserve it as reproduction baseline; provide separate county-filtered 1,246-record sensitivity (CZ_TYPE=C, CZ_FIPS=439, state TX) rather than silently changing sample. Recommend county-only for public geographical claim or explicitly disclose extras. Current NOAA collection procedures changed over the years; stationary event frequency and iid size assumptions are illustrative, not established forecasting validity.
- Sample count mean 27.844444, sample variance 557.407071; NB failures-before-r-successes convention: r=mu²/(v−mu)=1.464063074, p=r/(r+mu)=.04995351855. EN=r(1−p)/p, VarN=r(1−p)/p². Correct fit to historical counts. P(N=0)=.01243422324. `p` is success probability, not probability of event. No unobserved year inserted. Invalid Poisson fallback in legacy helper (infinite r) is unexercised; corrected audit rejects underdispersion rather than silently changing count model.
- Size PMF has 18 observed sizes; probabilities aligned with labels from one sorted groupby, sum to 1. Mean hail size 1.303615 in. Old source paired sorted probabilities with first-occurrence-order sizes; e.g. the probability assigned to 0.75 in was applied to 1.75 in, 0.88 to 4.5 in, 1.0 to 3 in. Correct table in `results/size_pmf.csv`. Week probabilities normalized from historical counts; legacy bin formula (month−1)*4+floor((day−1)/7)+1 aliases days 29–31 to next month's first bin (93 observations); no December bin 49 in this sample. Clamp within four *submonth bins* for clean seasonal figure; not uniform seven-day weeks. Original divides average weekly counts by 44 rather than 45, but averages unused. Season and size sampled independently; sampled weeks unused in sum, so aggregation is insensitive to season PMF when separate random streams used (verified exact sample path equality for all three models). Season correction only changes temporal labels/figure, not annual risk.

## Risk definitions and atom treatment

For empirical F, report q=inf{x:F(x)≥α}, sample population SD (ddof=0). ES/TVaR is integrated quantile, or q + E[(L−q)+]/(1−α); the independent finite-sample calculation averages exactly the highest 5% of annual observations (fractional weight for arbitrary sample/alpha). Always ES≥VaR. Legacy `np.percentile` linearly interpolates and averages strictly above that value. Those estimands differ at atoms; e.g. toy sorted sample 20 zeros, 19 ones, one nine: VaR95=1, ES95=5, strict-exceedance mean=9. Zero severity is counted, not removed: lookup and scaled size<2 give exact zero, unscaled Gamma positive at all observed sizes, so zeros only when count=0. Gamma scale=0 is implemented as a point mass, not passed as a positive Gamma distribution. Round-to-cent unscaled draws have negligible probability of rounding to zero for current parameter values; annual zero matches count-zero in runs.

## Mathematical and implementation findings

### Lookup
Intended D(s) = 0, .1, .4, .9 at thresholds 2,3,5 inches. `np.vectorize(damage_function)` infers output dtype from the first result. If the first annual size returns integer 0, every positive fractional damage is cast to 0. When first size is damaging, float output works; entire-year loss depends on order. Historical `98f1a2e` fixes dtype in calibrated script only; unscaled script still has defective lookup branch. With old mislabeled probabilities, P(first size damaging)=.521947. Let m=E[D], m2=E[D²], b=Pr(D>0), P0=Pr(N=0), M1=EN−(1−P0), M2=VarN+(EN)²−2EN+(1−P0). Old moments: E[L]=m(1−P0)+b m M1, E[L²]=m2(1−P0)+2m² M1+b[(m2−m²)M1+m² M2]. They yield mean 2.761576, SD 4.169393, zero fraction 48.4543%, matching Table 1. Fix dtype alone with wrong PMF gives mean 5.124444, SD 4.463868; PMF fix alone retaining cast gives mean .096920, SD .350711 and 87.6259% zero. **Both fixes required.**

Independent Panjer recursion of compound NB and discrete lookup on tenths (limit 1000, Chernoff omitted mass <3e−22) gives exact corrected mean .62, variance .4418903275, SD .664748319, zero mass .16790556, VaR95 1.9, atom probability .00859349, strict exceedance probability .04939360, integrated ES95 2.55778124 vs strict tail mean 2.56585676. This is stronger evidence than MC alone.

### Unscaled Gamma
Preserve shape k(s)=2+0.3s, scale theta(s)=100 exp(0.8s), NumPy uses shape/scale (not rate). E[X|s]=k theta, Var[X|s]=k theta². Finite mixture of Gammas is light-tailed in the strict asymptotic sense; describe right-skewed/wider-tailed, not evidence of Pareto heavy tails. Per-event mean 899.353, SD 1557.833 with correct PMF; EN 27.8444 -> aggregate E[L]=25,041.976375999, SD 22,768.939219. Old mislabeled PMF per-event mean 2907.708 gives aggregate E[L]=80,963.521152, SD 71,955.66795. The old 100k replay gives 81,010.41, SD 72,245.39, linear VaR 222,805.78, strict TVaR 289,050.80, max 770,428.25. Corrected 100k legacy replay gives mean 25,030.64, SD 22,782.14, VaR 70,312.24. Therefore reported 80,600/223,000/288,600/777,700 match the pre-fix scale while 22,900 matches the post-fix SD; exact provenance unknown. Cantelli at quoted 223,000 with mean 80,600 and SD 22,900 bounds tail at 22,900²/(22,900²+142,400²)=2.52%, contradicting the ~5% tail at the quoted quantile. The factor of 1000 itself is a labeling issue (original Fig 4 annotation 223×10³; locally edited SVG labels $223K). But these numbers must be replaced, not simply rescaled. Proxy loss arbitrary units, not currency.

### Scaled Gamma
For N independent of iid severities, E[L]=EN mu, Var[L]=EN Var(X)+VarN mu². With mean mu_i=D(s_i), constant k>0, theta_i=mu_i/k, let mu=Σp_i mu_i, M2=Σp_i mu_i². Var(X)=Var(mu(S))+M2/k, so Var(L_gamma)=Var(L_lookup)+EN M2/k. In this dataset EN M2>0; a finite Gamma cannot preserve lookup aggregate variance while retaining all conditional means. Equality only in deterministic limit k→∞. For an externally **chosen** annual variance V>Var(L_lookup), solve k=EN M2/(V−Var(L_lookup)); scale map must be recomputed with this k. Feasibility must use consistent mean/PMF.

Historical code instead back-solves event variance using hardcoded mu_L=2.76 and var_L=17.29 (the latter does not even equal 4.17²=17.3889). mu_L/EN=.0991221, inconsistent with actual weighted conditional mean .02226656; diagnostic Var(mu(S)) becomes negative −.00338465. Inner calibration uses the correct conditional mean but wrong target event variance .424263. It returns k=.0153962732 and theta_i=D(s)/k, yielding true annual mean .62 and SD 3.477029, NOT annual variance 17.29. Committed 100k replay VaR95=2.8144 -> matches original Fig 9 caption 2.81. The local uncommitted line sets k=.0691 after map creation without recomputing theta; every positive conditional mean multiplied by .0691/.0153962732=4.488099. True annual mean becomes 2.782621 and SD 7.821616; replay 2.802555, 7.93558 and VaR14.4169. Original Fig9 caption 2.81, table 14.18 and annotation 14.81 are three different values; stale scales explain clustering near 14, not which figure/table exact sample. Historical match of lookup mean is accidental. Do not calibrate to faulty historical numbers. Candidate A keeps published k=.0691 with consistent theta=D/k; exact mean .62, annual SD1.742746. Candidate B deliberately uses numerical variance 17.29 as an illustrative higher variance target (not lookup variance); k=.01064412191, exact mean .62, annual SD4.158125. Choice of dispersion requires scientific approval; no physical calibration data support either.

## Quantitative comparison

All values arbitrary proxy units; ES means integrated quantile except manuscript TVaR (historical strict-exceedance convention). All corrected rows use one million years unless stated. Historical paper rows are reported, not verified.

| Model / revision | Years | Mean | SD | VaR95 | ES/TVaR95 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Lookup (manuscript) | unverified | 2.76 | 4.17 | 11.4 | 15.5 | 41.1 |
| lookup old both | 100,000 | 2.7818 | 4.1979 | 11.5000 | 15.5891 | 47.6000 |
| lookup old float | 100,000 | 5.1298 | 4.4702 | 13.9000 | 17.9608 | 47.6000 |
| lookup sorted dtype bug | 100,000 | 0.0981 | 0.3543 | 0.8000 | 1.4217 | 6.3000 |
| lookup sorted float | 100,000 | 0.6214 | 0.6685 | 1.9000 | 2.5765 | 6.7000 |
| lookup correct 1m | 1,000,000 | 0.6189 | 0.6636 | 1.9000 | 2.5519 | 8.9000 |
| Unscaled Gamma (manuscript) | unverified | 80,600 | 22,900 | 223,000 | 288,600 | 777,700 |
| unscaled old pmf | 100,000 | 81,010.41 | 72,245.39 | 222,805.17 | 289,050.80 | 770,428.25 |
| unscaled sorted | 100,000 | 25,030.64 | 22,782.14 | 70,312.23 | 91,031.88 | 263,025.11 |
| unscaled correct 1m | 1,000,000 | 25,000.11 | 22,737.42 | 69,989.16 | 90,917.05 | 316,484.58 |
| Scaled Gamma (manuscript) | unverified | 2.76 | 7.75 | 14.18 | 29.11 | 232.13 |
| scaled committed | 100,000 | 0.6213 | 3.4111 | 2.8144 | 10.3085 | 154.79 |
| scaled dirty override | 100,000 | 2.8026 | 7.9356 | 14.4169 | 29.4562 | 308.44 |
| scaled explicit shape 1m | 1,000,000 | 0.6182 | 1.7395 | 3.1662 | 6.4732 | 81.2216 |
| scaled fixed annual variance 1m | 1,000,000 | 0.6175 | 4.1546 | 2.2624 | 11.0497 | 480.66 |

Strict county-only sensitivity (1,246 valid records, same year span):

| Model | Years | Mean | SD | VaR95 | ES95 | Max |
|---|---:|---:|---:|---:|---:|---:|
| lookup | 1,000,000 | 0.6076 | 0.6548 | 1.9000 | 2.5148 | 8.0000 |
| unscaled | 1,000,000 | 24,693.67 | 22,447.26 | 69,188.26 | 89,864.72 | 310,664.58 |
| scaled_shape | 1,000,000 | 0.6068 | 1.7353 | 3.1039 | 6.4459 | 76.7672 |
| scaled_fixed_target | 1,000,000 | 0.6074 | 4.1846 | 2.1468 | 10.9572 | 442.52 |

### Sample-size and tail sensitivity

| Model | 100k VaR / ES | 1M VaR / ES | 1M legacy strict TVaR | Atom at VaR / N | 1M mean MCSE |
|---|---:|---:|---:|---:|---:|
| lookup_correct | 1.9 / 2.5435 | 1.9 / 2.5519 | 2.56213 | 8,593 / 1M | 0.00066356 |
| unscaled_correct | 69941 / 90711 | 69989 / 90917 | 90917.1 | 1 / 1M | 22.737 |
| scaled_explicit_shape | 3.1746 / 6.4912 | 3.1662 / 6.4732 | 6.47322 | 1 / 1M | 0.0017395 |
| scaled_fixed_annual_variance | 2.2854 / 10.733 | 2.2624 / 11.05 | 11.0497 | 1 / 1M | 0.0041546 |

The 100k results are prefixes of the 1M runs; sample-size sensitivity is not independent replication. Twenty 50k block summaries are archived to describe simulation variation, not formal confidence intervals. Corrected lookup agrees with the independent Panjer tail benchmark. Conditional Gamma compound first/second moments agree with path estimates within ordinary MC sampling variation. The saved array maximum is not fitted severity support.

## Manuscript corrections, gated on review

| Location | Correction |
|---|---|
| Executive summary, §§1, 7.1 | No dollar calibration or claim of equal variance; describe proxy loss and within-size dispersion. Refrain from quantum benefit claims until correct target and independent quantum provenance vetted. |
| §3.1, listing 1, Fig 1, Fig 2 | Year count 45 inclusive, sample definition/region disclosure (7 off-county valid rows), hail frequency NB r,p and 18 aligned size probabilities; choose strict county or disclose historical mixed geography. Fix seasonal aliases, use submonth bins; no aggregate effect. Use provenance/citation above. |
| §3.2 | Clarify 44-year endpoint difference vs 45 annual observations; count sample variance 557.407; mean hail size 1.3036 in. |
| §3.3 and Fig 3/Table 1 | Replace all historical metrics, both PMF and dtype fixes; report million-year actual N, exact zero atom, correct VaR and ES, no truncation of entire first histogram bin (it includes positives). Corrected Fig 3 candidates use unconditional positive-loss probability and explicit zero mass. |
| §3.4 Eq 5–6, Fig 4/Table 2 | Shape and scale unchanged; replace all annual numbers with same corrected annual array. Axis in proxy units or thousands of units, not USD. Keep figure annotation, prose and table on same scale; don't merely relabel 223. |
| Appendix C Eq 15–19, Fig 9/Table 6 | State zero point mass and law of total variance; conditional means and higher variance, no finite exact match to lookup variance. Select dispersion (candidate A recommended as closest to specified shape, or B if explicit higher variance is justified). Recompute all scales consistently and report new values from one array. Replace caption2.81/annotation14.81/table14.18. |
| §6.3 | Inverse empirical CDF and integrated quantile ES with atoms; legacy linear quantile and strict-exceedance documented separately. |
| §3.4 vs §§6.2–6.4 | Manuscript switches between unscaled and calibrated Gamma annual-loss QAE targets. The checked QMC_hail.py uses sorted empirical event-size PMF and lookup ancilla probability; source for historical 13-qubit annual-loss VaR/TVaR experiment not established here. Treat the reported ~2% comparison as unverified against corrected classical references, not automatically transferable. QCBM size PMF may be unaffected but was not executed or independently validated. |

Potential publication-quality replacements in figures directory (vector PDFs, 300dpi PNG in private review bundle): one pair per corrected historical-snapshot model and two alternative calibrated figures; strict county candidates plus season-binning comparison. Display window ends at sample 99.9th percentile (no statistical clipping); probabilities (lookup) or density (Gamma) are unconditional over positive losses, zero mass annotated. ECDF computed on exact lookup support or Gamma plotted grid with exact inverse-quantile marker. Full arrays and all tail values archived; all metrics include full support.

## Review decisions

1. **Recommended** strict Tarrant County for public claim, retaining original-snapshot numbers in reproducibility supplement and separate forensic audit. Removing 7 valid off-county records is a deliberate data-scope change, not needed to explain historical bugs. Confirm before replacing manuscript.
2. **Recommended** illustrative shape k=.0691 with consistent scale map, explicitly acknowledging higher aggregate variance. Alternatively justify V=17.29 (or another independently chosen higher target), not exact lookup variance. Do not treat a manuscript value or synthetic proxy as empirical damage data.
3. Adopt canonical integrated ES and truthful count of 1,000,000 simulated years in corrected experiments. Audit and tests isolate calculation fixes. No quantum experiments, manuscript edit, or merge until review. Before Phase II, recover exact historical quantum data/experiment code and determine whether the changed classical targets require a revised scientific claim.

## Reproduction and archive

Run from a full (not shallow) Git clone to access historical commit objects. Commands in README; manifest and CSVs record all source hashes, label alignment, NB parameters, analytical values, sample paths and per-array SHA256. Archive includes all .npy arrays and independent verify script. Eleven automated unittest regression tests and all 20 annual arrays verified, with exact replay of all four corrected million-year arrays. The tests cover data reconstruction, frequency and PMF alignment, exact compound lookup, dtype truncation, stale shape/scales, calibration feasibility, fractional atoms, seeded replay, zero severity, and analytical checks. No third-party claim data or quantum SDK needed. The repository review branch contains only the new validation files and compact outputs, preserving original source; private review bundle contains full arrays and figures.
