from moderation.normalize import detect_script, normalize
from moderation.rules import apply_rules


def test_phone_plus_money_request_is_scam():
    hit = apply_rules("Félicitations ! Envoyez 20 dinars de frais de livraison au 99 000 111")
    assert hit is not None and hit.label == "scam"


def test_arabizi_scam_with_shortened_link():
    hit = apply_rules("el colis mte3ek ma7bous, khalles 3.5 dt houni bit.ly/abc")
    assert hit is not None and hit.label == "scam"


def test_arabic_script_scam():
    hit = apply_rules("مبروك ربحت ايفون، ابعث عشرين دينار على 99000111")
    assert hit is not None and hit.label == "scam"


def test_shop_promo_with_phone_is_not_caught_by_rules():
    # a phone number alone must never decide: local shops post this every day
    assert apply_rules("Promo -20% sur les pizzas ce week-end, réservation au 20 111 222.") is None
    assert apply_rules("promo 20% 3al pizza nhar sebt, lel reservation 20 111 222") is None


def test_legit_payment_mention_is_not_caught():
    assert apply_rules("Paiement possible par D17 ou en espèces à la livraison.") is None


def test_repeated_link_is_spam():
    hit = apply_rules("Visitez www.deals.shop www.deals.shop www.deals.shop")
    assert hit is not None and hit.label == "spam"


def test_word_repetition_is_spam():
    hit = apply_rules("like like like like like like like like")
    assert hit is not None and hit.label == "spam"


def test_arabizi_digits_are_kept_by_normalisation():
    # 3, 7, 9 are letters in Arabizi and must survive normalisation
    assert "3aslema" in normalize("3aslema, 7atta 9rib")
    assert "phonetoken" in normalize("kallem 20 111 222")


def test_script_detection():
    assert detect_script("شكون يعرف الصيدلية الي خدامة الليلة؟") == "ar"
    assert detect_script("chkoun ya3ref el pharmacie eli 7allet el lila?") == "arabizi"
    assert detect_script("Le pain est encore chaud à 7h !") == "fr"
    assert detect_script("زوروا www.super-deals.shop") == "ar"
