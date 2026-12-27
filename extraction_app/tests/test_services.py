import pytest

from app.services.classifier import DocumentClassifier
from app.services.extractors import ContractExtractor, GenericExtractor, InvoiceExtractor, ReceiptExtractor
from app.services.models import FieldResult
from app.services.normalize import detect_currency, parse_amount, parse_date
from app.services.validator import Validator


@pytest.mark.parametrize("raw,iso", [
    ("25/12/2018", "2018-12-25"), ("12-01-19", "2019-01-12"), ("12 mars 2026", "2026-03-12"),
    ("1er janvier 2025", "2025-01-01"), ("March 5, 2018", "2018-03-05"), ("2026-03-12", "2026-03-12"),
    ("12/28/2017", "2017-12-28"), ("31/02/2026", None), ("n'importe quoi", None)])
def test_parse_date(raw, iso):
    assert parse_date(raw) == iso


@pytest.mark.parametrize("raw,val", [
    ("1 234,56", 1234.56), ("1,234.56", 1234.56), ("RM 9.00", 9.0), ("12,5", 12.5), ("1.234.567", 1234567.0),
    ("abc", None)])
def test_parse_amount(raw, val):
    assert parse_amount(raw) == val


def test_devises():
    assert detect_currency("Total 12,00 €") == "EUR" and detect_currency("150 DH") == "MAD"
    assert detect_currency("RM9.00") == "MYR" and detect_currency("rien") is None


def test_extracteur_facture_complet():
    text = ("Société ABC SARL\nFACTURE N° FA-2026-0123\nDate d'émission : 12 mars 2026\nPayable avant le 11/04/2026\n"
            "Client :\nDupont Conseil SAS\nTotal HT : 1 000,00 DH\nTVA (20 %) : 200,00 DH\nNet à payer : 1 200,00 DH")
    f = {x.name: x.value for x in InvoiceExtractor().extract(text, [])}
    assert f["numero_facture"] == "FA-2026-0123" and f["date_echeance"] == "2026-04-11"
    assert f["total_ht"] == "1000.00" and f["tva"] == "200.00" and f["total_ttc"] == "1200.00"
    assert f["taux_tva"] == "20" and f["devise"] == "MAD" and f["client"] == "Dupont Conseil SAS"


def test_extracteur_recu_ignore_sous_total_et_tva():
    text = ("MR D.I.Y. (JOHOR) SDN BHD\nNO 1, JALAN KPB 6, 43300 SERI KEMBANGAN\nDate : 12/01/2019\n"
            "Sub Total 30.00\nTotal GST 1.80\nTotal Incl. GST 31.80\nCASH 50.00\nCHANGE 18.20\n"
            "GST SUMMARY\nTotal : 99.99 0.00")
    f = {x.name: x.value for x in ReceiptExtractor().extract(text, [])}
    assert f["total"] == "31.80" and f["date"] == "2019-01-12" and f["company"].startswith("MR D.I.Y.")


def test_extracteur_recu_decimales_separees_par_ocr():
    f = {x.name: x.value for x in ReceiptExtractor().extract("BOUTIQUE XYZ SDN BHD\nTOTAL : RM 73. 00", [])}
    assert f["total"] == "73.00"


def test_extracteur_contrat():
    text = ("CONTRAT DE PRESTATION DE SERVICES\nENTRE LES SOUSSIGNÉS\n"
            "D'une part, la société Alpha Conseil SAS, domiciliée à Paris, ci-après « le Prestataire »,\n"
            "Et d'autre part, la société Delta Services SA, domiciliée à Lyon, ci-après « le Client ».\n"
            "Le contrat est conclu pour une durée de 6 mois. Le prix forfaitaire est de 5 500,00 euros.\n"
            "Fait à Tanger, le 12 mars 2026")
    f = {x.name: x.value for x in ContractExtractor().extract(text, [])}
    assert f["type_contrat"] == "prestation" and f["partie_1"] == "Alpha Conseil SAS"
    assert f["partie_2"] == "Delta Services SA" and f["montant"] == "5500.00"
    assert f["duree"] == "6 mois" and f["date_signature"] == "2026-03-12"


def test_extracteur_generique():
    f = {x.name: x.value for x in GenericExtractor().extract("Note interne\nObjet : Horaires d'été\ncontact@exemple.fr", [])}
    assert f["objet"] == "Horaires d'été" and f["email"] == "contact@exemple.fr"


def _fields(**kw):
    return {k: FieldResult(k, v, 0.95) for k, v in kw.items()}


def test_validation_coherence_ht_tva_ttc():
    ok = Validator().validate("facture", _fields(total_ht="100.00", tva="20.00", total_ttc="120.00"))
    assert not [i for i in ok if "Incohérence" in i.message]
    ko = Validator().validate("facture", _fields(total_ht="100.00", tva="20.00", total_ttc="150.00"))
    assert any("Incohérence" in i.message for i in ko)


def test_validation_champs_obligatoires_et_dates():
    f = _fields(date_emission="2026-13-45", numero_facture=None)
    issues = Validator().validate("facture", f)
    assert any(i.field == "numero_facture" for i in issues) and f["numero_facture"].validation == "missing"
    assert f["date_emission"].validation == "error"


def test_validation_confiance_faible():
    f = {"total": FieldResult("total", "10.00", 0.4)}
    assert any("Confiance faible" in i.message for i in Validator().validate("recu", f))


def test_classifieur_regles_de_secours():
    clf = DocumentClassifier(model_path="/inexistant.joblib")
    assert clf.model is None
    assert clf.predict("FACTURE N° 12 Total HT Total TTC SIRET").label == "facture"
    assert clf.predict("CONTRAT entre les soussignés ci-après article 1").label == "contrat"
    assert clf.predict("bonjour").label == "autre"
