# ByMap moderation service: PFE 2027 selection test (IA-01)

A small Python service that moderates short local posts written in **French, Arabic-script Derja and Arabizi**. It combines rules, a statistical model and a hand-off to human review, and comes with an honest evaluation of its errors. It also detects **reused images** with perceptual hashing.

```
POST /moderate/text  {"text": "mabrouk rba7t iphone, ab3ath 20 dt 3la 99 000 111"}
→ {"label": "scam", "score": 1.0, "step": "rules",
   "reason": "rule 'phone+money': phone number together with a request to send money",
   "needs_review": false, "script": "arabizi"}
```

**Report (3–5 pages): [`docs/report.md`](docs/report.md)** · Annotation guide: [`docs/annotation_guide.md`](docs/annotation_guide.md) · Error list: [`results/errors.md`](results/errors.md)

## Results at a glance

Held-out test set of 60 texts, **grouped split** (the three script versions of a message never appear on both sides). Everything was tuned on the training split only.

| System | Macro F1 | F1 fr / ar / arabizi | Legit posts removed without a human | Sent to review |
|---|---|---|---|---|
| Rules only | 0.455 | 0.455 / 0.455 / 0.455 | 0% | 0% |
| Model only | 0.817 | 0.903 / 0.803 / 0.740 | 40% | 0% |
| **Cascade** | **0.862** | **0.950 / 0.847 / 0.783** | **6.7%** | 33% |

- Grouped 5-fold CV on all 240 texts: cascade macro F1 **0.77 ± 0.13**. The test set is small, so read per-script differences with care (report, section 4).
- Images (mirror-aware pHash, threshold 14/64): **84%** of edited copies found, plus all mirrored copies, with **2 false matches out of 900** pairs of different posters.
- Latency: **p95 5.2 ms** per text request over HTTP on a laptop CPU.

## How to run

Requires Python 3.12. All commands are run from the repository root.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/evaluate.py     # text evaluation → results/metrics.json, *.png, errors.md; saves artifacts/
python scripts/eval_images.py  # generates the images in data/images/ → results/images.json, image_distances.png
python scripts/latency.py      # → results/latency.json
pytest -q                      # 19 tests

uvicorn moderation.api:app --port 8000
# open http://localhost:8000/docs to try both endpoints
```

All results are reproducible: fixed seed (42), deterministic image generation, and pinned library versions. `scripts/evaluate.py` takes about a minute on a laptop.

Optional:

```bash
python scripts/train.py --all                        # retrain on all 240 texts for serving, same settings
python scripts/latency.py --url http://localhost:8000 # latency against a running server → results/latency_http.json
docker build -t bymap-moderation . && docker run -p 8000:8000 bymap-moderation
```

> Tested: the image builds, the health check passes, and the container runs as an unprivileged user. Inside the container, p95 latency is 1.9 ms (`results/latency_docker.json`).

## API

| Endpoint | Input | Output |
|---|---|---|
| `POST /moderate/text` | `{"text": "..."}`, 1–2,000 characters | `label` (acceptable / hateful / scam / spam), `score` (0–1), `step` (rules / model / human_review), `reason`, `needs_review`, `script` (fr / ar / arabizi) |
| `POST /images/duplicates` | image file (max 5 MB), `register` query flag | `is_reused`, `threshold`, `matches` [{id, distance}] |
| `GET /health` | — | status and the thresholds in use |

## How it decides

1. **Rules** catch only high-precision combinations (phone + money request, prize + payment, card or SMS code requests, shortened / IP / risky-domain links combined with urgency, repeated links or words). They were right 23 times out of 23 on the training split.
2. **Model**: TF-IDF on character n-grams (2–5) + logistic regression. It copes with Derja's free spelling in both scripts, is light enough for 180 training texts, and its probabilities feed step 3.
3. **Human review** when the model is unsure. Publishing needs p ≥ 0.55; **removing needs p ≥ 0.75**, because wrongly removing a legitimate Derja post costs more than a short review delay. Both thresholds were chosen by cross-validation on the training split.

## Repository layout

```
moderation/            the service
  normalize.py         Arabic normalisation, link/phone masking, script detection
  rules.py             step 1
  model.py             step 2
  cascade.py           steps 1–3 combined
  image_hash.py        perceptual-hash index (mirror-aware)
  api.py               FastAPI app
  data.py              dataset loading, grouped split
scripts/               evaluate.py, eval_images.py, latency.py, train.py
data/dataset.tsv       240 annotated texts (id, text, label, script, note)
data/images/           generated posters, edited copies, same-template posters
docs/                  report.md, annotation_guide.md
results/               every number quoted in the report
artifacts/             trained model + chosen hyperparameters (config.json)
tests/                 19 pytest tests (rules, normalisation, API contract, cascade logic, images)
```

## Dataset

| | fr | ar (Arabic script) | arabizi | total |
|---|---|---|---|---|
| acceptable | 20 | 20 | 20 | 60 |
| hateful | 20 | 20 | 20 | 60 |
| scam | 20 | 20 | 20 | 60 |
| spam | 20 | 20 | 20 | 60 |
| **total** | 80 | 80 | 80 | **240** |

All texts are **fictitious and written for this test**: no real person, account or message. Names, phone numbers and links are invented. About a third of the `acceptable` posts are deliberate hard negatives (shop promos with phone numbers, payment mentions, harsh reviews). Each message exists in the three scripts, which is why every split is grouped. Public corpora (TUNIZI, T-HSAB) were considered and not used; the reasons are in the report, section 2.

## Licences

- Code: MIT (`LICENSE`).
- Dataset (`data/dataset.tsv`) and generated images: CC BY 4.0.
- Dependencies: FastAPI, scikit-learn, pandas, NumPy, Pillow, ImageHash, Matplotlib (MIT / BSD / HPND licences).

## Secrets

The service uses no API key and no external service. `.env.example` lists the optional overrides (model path, thresholds); `.env` is in `.gitignore`.

## Use of AI

See the report, section 9.
