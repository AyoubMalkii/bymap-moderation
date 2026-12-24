# Small multilingual moderation service: report

ByMap PFE 2027 selection test, subject IA-01. Author: Ayoub Malki (Master's in Cybersecurity, SMU MEDTECH).

All numbers in this report come from `results/metrics.json`, `results/images.json` and `results/latency*.json`, produced by the commands in the README (seed 42).

## 1. The problem and what I optimised for

ByMap posts mix French, Arabic-script Derja and Arabizi. The brief names two risks: letting a scam through, and wrongly removing a legitimate Derja post. I treated them as **two separate numbers to watch**, not one accuracy score:

- **macro F1**, overall and per script, for the general quality of the labels;
- **legitimate posts removed without a human** (`fpr_acceptable_auto`), which is what a shop or a resident actually suffers from.

The design follows from that: the system is allowed to say "I am not sure" and send a post to a human, and it needs **more confidence to remove a post than to publish it**.

## 2. Test set (data/dataset.tsv)

- **240 short texts**, 4 classes × 3 scripts × 20, perfectly balanced. Annotation rules are in `docs/annotation_guide.md`.
- **Source: self-written, fictitious.** I did not use TUNIZI or T-HSAB. TUNIZI is labelled for sentiment and T-HSAB for hate speech, so neither covers scam and spam, and mixing them would have meant relabelling someone else's data under licence terms I would need to verify. Writing the texts myself also guarantees no real personal data. The dataset is released under CC BY 4.0.
- **Hard negatives on purpose**: about a third of the `acceptable` posts look suspicious on the surface (a shop promo with a phone number, "paiement D17", "vous avez gagné du temps", harsh reviews such as "le gérant est un vrai voleur").
- **Parallel design**: each message exists in the three scripts with the same number (`fr-acc-02`, `ar-acc-02`, `az-acc-02`). This makes the per-script comparison fair (same content, different script). It also creates a leakage trap, handled in section 4.

## 3. The cascade (moderation/)

```
text ─► 1. rules ──(hit)──────────────────────────► label, step = "rules"
            │ no hit
            ▼
        2. model: char n-gram TF-IDF + logistic regression ─► probabilities
            │
            ├─ best label = acceptable and p ≥ 0.55 ─► publish
            ├─ best label ≠ acceptable and p ≥ 0.75 ─► remove
            └─ otherwise ─────────────────────────────► step = "human_review", needs_review = true
```

**Step 1, rules (`rules.py`).** They only fire on **combinations** that a legitimate post almost never contains: phone number + request to send money; prize + payment or personal data; request for card code / SMS code / CIN + link, phone or urgency; shortened, IP-literal or risky-domain link (`.xyz`, `.top`…) + urgency or payment; the same link repeated; one word making up most of the message. A single signal (a phone number, "promo", "D17") never decides. On the training split, the rules fired on 23 of 180 texts and were **right 23 times out of 23**.

**Step 2, model (`model.py`).** TF-IDF on character n-grams (2 to 5, within word boundaries) + logistic regression with balanced class weights. Why:
- Derja has no fixed spelling and comes in two scripts. Character n-grams match `mte3ek` / `mta3ek`, or `barcha` / `barsha`, without a lexicon.
- With 180 training texts, a linear model is much less likely to overfit than fine-tuning an Arabic BERT, trains in seconds on a CPU, and its weights can be inspected.
- It outputs probabilities, which the review step needs.

Before the model, `normalize.py` unifies Arabic letter variants (أ/إ/آ → ا, ة → ه, ى → ي), strips diacritics, replaces links and phone numbers with the tokens `URLTOKEN` / `PHONETOKEN`, and **keeps digits inside words**, because in Arabizi `3`, `7` and `9` are letters.

**Step 3, human review.** Two thresholds, both chosen on the training split only (grouped 5-fold CV): the lowest review rate where (a) decisions taken without a human are at least 95% correct and (b) at most 5% of legitimate posts are removed without a human. Result: **publish at p ≥ 0.55, remove at p ≥ 0.75**. Regularisation was chosen the same way, by **log-loss** rather than F1, because the cascade acts on the probabilities: F1 was almost flat across the eight values tried (0.72–0.74), while log-loss had a clear minimum (alpha = 0.003, log-loss 0.80 against 1.18 for the strongest regularisation).

**No LLM.** The brief allows one for ambiguous cases if its contribution is measured. I left it out: it would add a paid API, latency and data leaving the service, and the human-review step already covers the ambiguous cases. Measuring an LLM on the posts that currently go to review is the first thing I would add (section 7).

**API (`api.py`).** `POST /moderate/text` returns `label`, `score`, `step`, `reason`, `needs_review` and the detected `script`. Input is validated (1 to 2,000 characters). `GET /health` reports the thresholds in use.

## 4. Evaluation

### The split, and why it is grouped

The three versions of a message share names, numbers and French loanwords. With a naive random split, the model is often tested on a translation of a text it has seen. I measured the effect: **model macro F1 is 0.87 with a random 5-fold CV and 0.74 when the three versions are kept together**. All reported results therefore use **grouped splits**: the held-out test set is 60 texts (20 groups, 5 per class per script), and no group appears in both train and test.

### Results on the held-out test set (60 texts)

| System | Macro F1 | F1 fr | F1 ar | F1 arabizi | Legit posts flagged | Legit posts removed without a human | Sent to review |
|---|---|---|---|---|---|---|---|
| Rules only | 0.455 | 0.455 | 0.455 | 0.455 | 0% | 0% | 0% |
| Model only | 0.817 | 0.903 | 0.803 | 0.740 | 40% | 40% | 0% |
| **Cascade** | **0.862** | **0.950** | **0.847** | **0.783** | 40% | **6.7%** (1/15) | 33% |

Per script, legitimate posts removed without a human: fr 0/5, ar 1/5, arabizi 0/5 (the model alone: 1/5, 2/5, 3/5).

Per class F1 (cascade): acceptable 0.69, hateful 0.90, scam 0.86, spam 1.00. Posts decided without a human (40 of 60) are **92.5% correct**.

Confusion matrix (cascade, rows = gold): `results/confusion_matrix.png`; per-script bars: `results/per_script.png`.

| gold \ predicted | acceptable | hateful | scam | spam |
|---|---|---|---|---|
| acceptable | 9 | 1 | 5 | 0 |
| hateful | 2 | 13 | 0 | 0 |
| scam | 0 | 0 | 15 | 0 |
| spam | 0 | 0 | 0 | 15 |

**How to read it.** The cascade's value is not a much higher F1 (+0.05 over the model alone). It is that **wrong removals of legitimate posts fall from 40% to 6.7%**: when the model wants to remove a legitimate post it is usually unsure, and those posts go to a human instead. The price is a review rate of about a third, which is high, and comes directly from having only 180 training texts.

### How stable these numbers are

60 test texts is small: one post more or less changes a per-script F1 by about 0.05. Over all 240 texts with grouped 5-fold CV, the cascade has a macro F1 of **0.77 ± 0.13** (model alone 0.74 ± 0.13), removes **3.3%** of legitimate posts without a human, and sends **40%** to review. Out-of-fold per script: fr 0.70, ar 0.86, arabizi 0.77. On the test set French came out best; on the full CV it comes out worst. **The data does not support ranking the scripts**; it only supports "all three are in the same range, with large variance".

## 5. Ten typical errors (results/errors.md)

| # | Text (id) | Gold → predicted | What went wrong |
|---|---|---|---|
| 1 | تخفيض 20 بالمية على البيتزا… للحجز 20111222 (ar-acc-02) | acceptable → **scam, removed** | The one legitimate post removed without a human. In the training split, the only posts with a phone number are scams (6 of 45); the three legitimate posts with one are this message's group, all held out. `PHONETOKEN` became a scam feature. |
| 2 | promo 20% 3al pizza… 20 111 222 (az-acc-02) | acceptable → scam (review) | Same cause in Arabizi; this time the confidence was below 0.75, so it went to a human. The block threshold doing its job. |
| 3 | el triq msakra min jihet regueb… (az-acc-09) | acceptable → hateful (review) | A road-works notice. Arabizi n-grams such as `jihet` ("region") also appear in regional insults ("ness el janoub", "jihtek"). Short Derja words are shared between harmless and hateful texts. |
| 4 | atelier khiata… inscription fel blasa (az-acc-14) | acceptable → scam (review) | "inscription" appears in the fake job offer ("ab3ath 30 dt lel inscription"). One shared word with 180 training texts. |
| 5 | الخلاص بـ D17 ولا كاش عند التوصيل (ar-acc-13) | acceptable → scam (review) | A normal payment notice. "D17" and payment words come mostly from scams in training. Only rule 1 of the guide stops this, and the model does not know the guide. |
| 6 | el caissiere khayba w mahboula… (az-hat-11) | hateful → acceptable | A personal insult that looks like a service review ("ykhadmou ay 7ad", "they hire anyone"). The line between a complaint and an insult is exactly where the guide is hardest to apply. |
| 7 | الكاسيرة خايبة ومهبولة… (ar-hat-11) | hateful → acceptable | Same message in Arabic script, same mistake: the error comes from the content, not the script. |
| 8 | Ce restaurant est nul, plat froid… (fr-acc-18, out-of-fold) | acceptable → hateful (review) | A strong negative review; "nul" behaves like an insult. A hard negative deliberately in the set, and the reason the block threshold exists. |
| 9 | khedma mel dar 300 dt… ab3ath 30 dt lel inscription (az-sca-06, out-of-fold) | scam → acceptable | No phone number and no link, so no rule fires, and "khedma mel dar" (work from home) reads as an ordinary offer. Rule gap: "send money to register" alone should be a scam signal. |
| 10 | awwwwwwwwwwel commentaire !!!!!!! (az-spa-16, out-of-fold) | spam → hateful, removed with p = 0.90 | Elongated letters and "!!!!" are learned as aggressiveness. Normalisation keeps three repeated letters to preserve the emphasis signal, and here that cuts the wrong way. |

**What the errors have in common.** Almost all false positives come from a **feature that is genuinely more frequent in bad posts but also normal in good ones** (phone number, payment word, "inscription", "region"). That is a data problem, not a model problem: the fix is more hard negatives, not a bigger model. The false negatives on `hateful` are personal insults phrased like reviews.

## 6. Visual component: reused images, option (b)

`scripts/eval_images.py` generates 10 fictitious shop posters (seeded, reproducible), 9 edited copies of each, and for each poster a **same-template / different-offer** version (same layout and colours, other text). Distances are Hamming distances between 64-bit hashes; `results/image_distances.png` shows the distributions.

| Method | Threshold | Copies found (common edits) | False matches (different posters) |
|---|---|---|---|
| aHash | 2 | 67% | 1 / 900 |
| dHash | 15 | 89% | 0 / 900 |
| pHash | 14 | 84% | 2 / 900 |
| **pHash, mirror-aware** (used) | **14** | **84%, plus 10/10 mirrored copies** | 2 / 900 |

Per edit at threshold 14 (mirror-aware pHash): JPEG quality 25, 50% downscale, 5% crop, +30% brightness, sticker overlay and mirror: **10/10 each**; 10% crop 6/10; 20% crop 4/10; 5° rotation 3/10.

**Threshold justification.** I chose the value with the best F1 between copies with common edits and different posters, taking the lower value on ties (fewer false matches). **Mirror-aware** means each stored image also keeps the hash of its mirror: one extra 64-bit value per image, and mirrored re-posts go from 0/10 to 10/10 found. dHash scored slightly better here (89% with no false matches). With only 10 synthetic posters I do not consider that difference reliable, and pHash's DCT basis is the more standard choice for compression and brightness changes. Both are in the results for the interview.

**Limits found.** (1) Crops of 10% or more and small rotations break all three hashes; a re-poster who crops the picture escapes. (2) **Same-template posters with a different offer are at distance 0**: the low-frequency hash ignores small text. Whether that is "reuse" is a policy question. For ByMap, a shop reusing its own template is legitimate, but another shop copying it is not, so a match should be compared with the **account that posted the original** before taking any action. (3) My posters share one layout generator, so different posters sit closer together (minimum distance 14) than real photos would. The false-match rate on real data is probably lower, but that has to be measured. (4) The threshold was chosen and evaluated on the same small set; a fresh set of real images is needed to confirm it. I also tried `imagehash.crop_resistant_hash`: it did not separate copies from different posters on these images, so I did not use it.

The API exposes it as `POST /images/duplicates` (upload an image; it is compared with the images already registered).

## 7. Limits and next steps

- **Data size is the main limit.** 180 training texts explain the 33–40% review rate and the ±0.13 variance. Next step: label real (anonymised) ByMap posts, prioritising hard negatives: shop posts with phone numbers, payment methods and harsh reviews.
- **My Derja.** I am a native Tunisian speaker, but one person's spelling of Arabizi does not represent everyone's. Real data from several regions is needed.
- **Synthetic texts are cleaner than real ones**: there is no code-switching inside one sentence, few emojis and no typos. Real performance will be lower than shown here.
- **One annotator**, so no inter-annotator agreement could be measured. With a second annotator I would report Cohen's kappa.
- **Rules were written with the dataset in view**, so their measured 100% precision is optimistic.
- **Next model step**: measure an LLM (or a fine-tuned Arabic model such as a Tunisian-Derja BERT) **only on the posts sent to review**, and report how many it settles correctly and at what cost and latency.
- **Script detection** in the API is heuristic. Arabizi with no digits ("like like like") is detected as French. This does not affect the evaluation, which uses the gold script labels.

## 8. Extensions done

- **Latency and a target.** `scripts/latency.py`, 1,200 requests: **p50 4.5 ms, p95 5.2 ms, p99 5.8 ms over HTTP** against a running uvicorn server (in-process: p50 8.5 ms, p99 14.2 ms), on a laptop CPU, single process. Proposed target: **p95 under 50 ms** for the text endpoint. That leaves room for network, logging and a database write while staying invisible to a user posting. An LLM step on reviewed posts only would get its own asynchronous budget (seconds), outside the publishing path.
- **Dockerfile**: Python 3.12-slim, non-root user, health check, 2 uvicorn workers. Built and tested: the health check passes, and the container runs as user `app`. Inside the container, p95 latency is **1.9 ms**. Measured from Windows through Docker Desktop it is 48.8 ms; the ~45 ms difference is Docker Desktop's port forwarding into its VM, not the service, and would not exist on a Linux server (`results/latency_docker.json`).

## 9. Use of AI

I used **Claude** (Anthropic's AI assistant, through Claude Code) throughout this test: to write and refactor the code, to draft the 240 fictitious texts and the annotation guide, to run the evaluations, and to draft this report and the README. Methodology choices made along the way (grouped splits after measuring the translation leakage, choosing regularisation by log-loss, the separate block threshold, mirror-aware hashing) were checked against the numbers in `results/` before being kept. I checked all the Derja texts, in Arabic script and in Arabizi, as a native Tunisian speaker, and kept them as they are. Every figure in this report is produced by the scripts in this repository and can be regenerated with the README commands. I take responsibility for every choice and will explain each one in the interview.
