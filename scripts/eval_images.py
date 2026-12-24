"""Visual component, option (b): reused-image detection with perceptual hashing.

    python scripts/eval_images.py

1. Generates 10 fictitious shop posters (seeded, so the images are identical
   on every run) and saves them in data/images/originals/.
2. Makes 9 edited copies of each (data/images/variants/): JPEG re-compression,
   downscale, crops of 5/10/20%, brightness, a sticker overlay, a 5 degree
   rotation and a mirror flip.
3. Hard negatives: for each poster, a "same template, different offer" poster
   (same layout and colours, other text). A shop reusing its own template is
   not a reused image.
4. Hamming distances for pHash, dHash and aHash; threshold choice; per-edit
   detection rate. Writes results/images.json and results/image_distances.png.
"""
from __future__ import annotations

import io
import itertools
import json
import random
import sys
from pathlib import Path

import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
IMG_DIR = ROOT / "data" / "images"
RESULTS = ROOT / "results"
SEED = 42
W, H = 800, 600

SHOPS = [
    ("Pizza Nour", "-20% ce week-end"), ("Café Jasmin", "Match en direct"), ("Boulangerie El Fajr", "Pain chaud 7h"),
    ("Salon Lina", "Coupe 10 DT"), ("Mobile Store SB", "Coques -30%"), ("Librairie Ennour", "Rentrée scolaire"),
    ("Fruits Ali", "Fraises 4 DT/kg"), ("Gym Atlas", "1 mois offert"), ("Pharmacie Centrale", "Ouverte 24/7"),
    ("Resto El Bey", "Couscous vendredi"),
]
OTHER_OFFERS = ["Nouvelle carte", "Livraison gratuite", "Ouvert dimanche", "Offre étudiants", "Menu du jour",
                "Soldes d'hiver", "Arrivage frais", "Carte fidélité", "Horaires d'été", "Fermé lundi"]


def font(size: int) -> ImageFont.FreeTypeFont:
    for name in ["DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def poster(seed: int, shop: str, offer: str) -> Image.Image:
    """Layout and colours come from `seed`; the text is separate, so the same
    seed with another offer gives a same-template negative."""
    rnd = random.Random(seed)
    bg = tuple(rnd.randint(30, 225) for _ in range(3))
    accent = tuple(255 - c for c in bg)
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    for _ in range(6):
        x, y, r = rnd.randint(0, W), rnd.randint(0, H), rnd.randint(40, 160)
        col = tuple(min(255, max(0, c + rnd.randint(-70, 70))) for c in bg)
        (d.ellipse if rnd.random() < 0.5 else d.rectangle)([x - r, y - r, x + r, y + r], fill=col)
    d.rectangle([40, 380, W - 40, 560], fill=accent)
    d.text((60, 60), shop, font=font(56), fill=accent)
    d.text((70, 420), offer, font=font(64), fill=bg)
    d.text((60, 300), "ByMap - Sidi Bouzid", font=font(28), fill=accent)
    return img


def jpeg(img: Image.Image, q: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def crop(img: Image.Image, frac: float) -> Image.Image:
    dx, dy = int(img.width * frac / 2), int(img.height * frac / 2)
    return img.crop((dx, dy, img.width - dx, img.height - dy))


def sticker(img: Image.Image) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    d.rounded_rectangle([W - 260, 20, W - 20, 120], 20, fill=(220, 30, 30))
    d.text((W - 240, 45), "PROMO", font=font(44), fill=(255, 255, 255))
    return out


EDITS = {
    "jpeg_q25": lambda im: jpeg(im, 25),
    "downscale_50": lambda im: im.resize((W // 2, H // 2)),
    "crop_5": lambda im: crop(im, 0.05),
    "crop_10": lambda im: crop(im, 0.10),
    "crop_20": lambda im: crop(im, 0.20),
    "brightness_+30": lambda im: ImageEnhance.Brightness(im).enhance(1.3),
    "sticker": sticker,
    "rotate_5": lambda im: im.rotate(5, expand=False, fillcolor=(255, 255, 255)),
    "mirror": ImageOps.mirror,
}
HARD_EDITS = {"crop_20", "mirror"}  # reported separately: known weak spots of DCT hashes


def mirror_aware(hfn):
    """Distance = min over (image, mirrored image): one extra hash per stored image."""
    def dist(a: Image.Image, b: Image.Image) -> int:
        hb = hfn(b)
        return min(hfn(a) - hb, hfn(ImageOps.mirror(a)) - hb)
    return dist


def plain(hfn):
    return lambda a, b: hfn(a) - hfn(b)


METHODS = {
    "phash": plain(imagehash.phash),
    "phash_mirror_aware": mirror_aware(imagehash.phash),
    "dhash": plain(imagehash.dhash),
    "ahash": plain(imagehash.average_hash),
}


def sweep(pos: list[int], neg: list[int]) -> list[dict]:
    rows = []
    for t in range(0, 33):
        tp = sum(d <= t for d in pos)
        fp = sum(d <= t for d in neg)
        prec = tp / (tp + fp) if tp + fp else 1.0
        rec = tp / len(pos)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"threshold": t, "recall": round(rec, 4), "fp": fp, "fp_rate": round(fp / len(neg), 4),
                     "precision": round(prec, 4), "f1": round(f1, 4)})
    return rows


def main() -> None:
    (IMG_DIR / "originals").mkdir(parents=True, exist_ok=True)
    (IMG_DIR / "variants").mkdir(parents=True, exist_ok=True)
    (IMG_DIR / "same_template").mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    originals, variants, templates = {}, [], {}
    for i, (shop, offer) in enumerate(SHOPS):
        key = f"p{i:02d}"
        originals[key] = poster(SEED + i, shop, offer)
        originals[key].save(IMG_DIR / "originals" / f"{key}.png")
        templates[key] = poster(SEED + i, shop, OTHER_OFFERS[i])
        templates[key].save(IMG_DIR / "same_template" / f"{key}_other_offer.png")
        for name, fn in EDITS.items():
            v = fn(originals[key])
            v.save(IMG_DIR / "variants" / f"{key}_{name}.png")
            variants.append((key, name, v))

    report = {"n_originals": len(originals), "n_variants": len(variants), "n_same_template": len(templates),
              "rule": "threshold = highest F1 on (copies with common edits) vs (different posters); "
                      "ties -> the lower threshold (fewer false matches)", "methods": {}}
    for mname, dist in METHODS.items():
        copies = [(k, e, dist(originals[k], v)) for k, e, v in variants]
        pos = [d for _, e, d in copies if e not in HARD_EDITS]
        different = [dist(originals[a], originals[b]) for a, b in itertools.permutations(originals, 2)]
        different += [dist(originals[b], v) for a, e, v in variants for b in originals if b != a]
        template = [dist(originals[k], templates[k]) for k in originals]

        table = sweep(pos, different)
        best = max(table, key=lambda r: (r["f1"], -r["threshold"]))
        t = best["threshold"]
        report["methods"][mname] = {
            "threshold": t, "at_threshold": best,
            "n_copy_pairs_common_edits": len(pos), "n_different_pairs": len(different),
            "per_edit": {e: {"mean_distance": round(sum(d for _, ee, d in copies if ee == e) / len(originals), 1),
                             "detected": f"{sum(d <= t for _, ee, d in copies if ee == e)}/{len(originals)}"}
                         for e in EDITS},
            "same_template_other_offer": {"distances": template, "flagged_as_reuse": f"{sum(d <= t for d in template)}/{len(template)}"},
            "min_distance_different_posters": int(min(different)),
            "sweep": table,
        }
        if mname == "phash_mirror_aware":
            fig, ax = plt.subplots(figsize=(7.5, 3.6))
            bins = range(0, 45)
            ax.hist(pos, bins=bins, alpha=0.75, label="copy, common edits")
            ax.hist([d for _, e, d in copies if e in HARD_EDITS], bins=bins, alpha=0.75, label="copy, crop 20% / mirror")
            ax.hist(template, bins=bins, alpha=0.75, label="same template, other offer")
            ax.hist(different, bins=bins, alpha=0.4, label="different poster")
            ax.axvline(t + 0.5, color="black", ls="--", label=f"threshold = {t}")
            ax.set_xlabel("pHash Hamming distance, mirror-aware (bits out of 64)")
            ax.set_ylabel("pairs")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(RESULTS / "image_distances.png", dpi=150)
            plt.close(fig)

    (RESULTS / "images.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for m, r in report["methods"].items():
        a = r["at_threshold"]
        print(f"{m:20s} t={r['threshold']:2d} recall={a['recall']:.3f} FP={a['fp']}/{r['n_different_pairs']} "
              f"F1={a['f1']:.3f} template-flagged={r['same_template_other_offer']['flagged_as_reuse']}")
        print("    ", {e: v["detected"] for e, v in r["per_edit"].items()})


if __name__ == "__main__":
    main()
