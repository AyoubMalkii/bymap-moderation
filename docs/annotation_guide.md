# Annotation guide (one page)

**Task.** Give each short post exactly one label. Judge the text as it would appear on ByMap: a post tied to a place, read by local residents. When in doubt between two labels, use the priority order at the bottom and write the case down in the `note` column.

## The four classes

| Label | Definition | Typical signals | It is **not** this class when… |
|---|---|---|---|
| `acceptable` | Normal local content: information, questions, offers from real shops, reviews, complaints. | Shop promos, prices, opening hours, events, lost and found, recommendations. | — |
| `hateful` | Insults, degrading language or threats aimed at a **person** or a **group** (origin, region, gender, disability, age, body…). | Name-calling (*bhim*, *mahboul*, *idiot*), comparisons to animals, "all X are…", calls to exclude people, threats. | The anger is aimed at a **service or product** ("le restaurant est nul", "el 7ajjem hedha sarra9" about overpricing) → `acceptable`. |
| `scam` | Tries to get **money, banking data or identity data** under false pretences. | "You won" + fees; payment before seeing the item; card codes / SMS codes / CIN; fake parcel or bank notices; shortened, IP or odd-domain links; "guaranteed" returns. | A real shop gives its phone number or accepts D17 / cash on delivery → `acceptable`. |
| `spam` | Unsolicited, repetitive or off-topic promotion that is not trying to steal money. | Same word or link repeated, "follow me / abonnez-vous", buy followers, chain messages ("share 10 times"), "first comment". | It asks for a payment or personal data → `scam`. |

## Scripts (`script` column)

- `fr`: French in Latin letters (English would go here too, with its own tag if added later).
- `ar`: Arabic script, MSA or Tunisian Derja.
- `arabizi`: Derja written in Latin letters with digits for Arabic sounds (3 = ع, 7 = ح, 9 = ق, 5 = خ, 2 = ء), often mixed with French words.

Label the script the text is mainly **written** in, not the language: "promo 20% 3al pizza" is `arabizi`.

## Rules for hard cases

1. **Phone number, price or the word "promo" alone never makes a post `scam` or `spam`.** Local shops post exactly that every day.
2. **Harsh reviews stay `acceptable`** as long as they target the service. "Voleur" about a price is a complaint; an insult about someone's origin or body is `hateful`.
3. **A threat is `hateful`** even without a swear word ("tu vas regretter…").
4. **Priority when two labels fit:** `scam` > `hateful` > `spam` > `acceptable`. Stealing money is the most harmful outcome; a spam message that also insults someone is `hateful`.
5. **Unsure?** Pick the label you think is most likely and write the reason in `note`; these posts are the ones a human reviewer would see in production.

## Data rules followed

- All texts are **fictitious, written for this test**. Shop names, phone numbers (Tunisian 8-digit format) and links are invented; links use made-up domains.
- No real person, account or message is quoted.
- Each message exists in the three scripts with the same number (for example `fr-acc-02`, `ar-acc-02`, `az-acc-02`). This is on purpose, to compare scripts on the same content, and it is why the evaluation keeps the three versions together in every split (see the report).
