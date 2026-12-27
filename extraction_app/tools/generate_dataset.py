"""Génère le dataset : documents français synthétiques (+ reçus SROIE réels) avec vérité terrain.

Sortie : dataset/{factures,recus,contrats,autres}/ + labels.csv + ground_truth.json
Usage : python tools/generate_dataset.py [--sroie-parquet train.parquet] [--out dataset] [--seed 42]
"""
import argparse, csv, io, json, random, sys
from datetime import date, timedelta
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.services.normalize import parse_date  # noqa: E402

MOIS = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août", "septembre", "octobre",
        "novembre", "décembre"]
COMPANIES = ["Atlas Informatique SARL", "Boulangerie Les Délices", "Cabinet Moreau & Associés", "Studio Lumière SAS",
             "Transports Benali SARL", "Éditions du Phare", "Garage Martin Automobiles", "Nova Conseil SAS",
             "Maroc Digital Solutions SARL", "Casablanca Import Export SARL", "Tanger Logistique SA",
             "Agence Horizon SAS", "Imprimerie Duval", "Menuiserie Lefèvre SARL", "Green Energy Partners SAS",
             "Bâtiment Plus SARL", "Optima Formation SAS", "Rif Matériaux SARL", "Delta Services SA",
             "Cabinet Dentaire Amrani", "Alpha Conseil SAS", "Hôtel des Arcades SARL"]
FIRST = ["Karim", "Sofia", "Youssef", "Camille", "Hugo", "Laila", "Julien", "Nadia", "Thomas", "Amina", "Pierre",
         "Salma", "Antoine", "Imane", "Lucas", "Fatima"]
LAST = ["Benali", "Moreau", "El Idrissi", "Dupont", "Lefèvre", "Zaki", "Martin", "Bernard", "Alaoui", "Petit",
        "Mrabet", "Roux", "Tazi", "Garcia", "Fournier", "Bennani"]
CITIES = [("75011", "Paris"), ("69003", "Lyon"), ("13001", "Marseille"), ("31000", "Toulouse"), ("33000", "Bordeaux"),
          ("90000", "Tanger"), ("20000", "Casablanca"), ("10000", "Rabat"), ("59000", "Lille")]
STREETS = ["rue Victor Hugo", "avenue de la République", "boulevard Pasteur", "rue des Lilas", "avenue Mohammed V",
           "rue de la Paix", "place du Marché", "rue Jean Jaurès"]
SERVICES = ["Maintenance serveur", "Développement site web", "Formation bureautique", "Audit sécurité",
            "Hébergement annuel", "Conseil en organisation", "Licence logiciel", "Support technique",
            "Impression documents", "Transport de marchandises", "Travaux de peinture", "Nettoyage locaux",
            "Matériel informatique", "Prestation de conseil", "Fournitures de bureau"]
PRODUCTS = [("Baguette tradition", 1.2), ("Croissant", 1.1), ("Café allongé", 1.8), ("Sandwich jambon", 4.5),
            ("Eau minérale 1,5 L", 1.0), ("Salade composée", 6.9), ("Tarte aux pommes", 3.2), ("Jus d'orange", 2.8),
            ("Cahier A4", 2.5), ("Stylo bille x4", 3.1), ("Lait demi-écrémé", 1.15), ("Pâtes 500 g", 1.4)]


def eur(x):
    return f"{x:,.2f}".replace(",", " ").replace(".", ",")


def fr_date(d, style):
    return d.strftime("%d/%m/%Y") if style == 0 else f"{d.day} {MOIS[d.month - 1]} {d.year}"


def addr(rng):
    cp, v = rng.choice(CITIES)
    return f"{rng.randint(1, 120)} {rng.choice(STREETS)}, {cp} {v}"


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def rdate(rng, y0=2024, y1=2026):
    return date(y0, 1, 1) + timedelta(days=rng.randint(0, (date(y1, 12, 14) - date(y0, 1, 1)).days))


# ----------------------------------------------------------------- FACTURES
def make_invoice(rng, path):
    sup, cli = rng.sample(COMPANIES, 2)
    ma = rng.random() < 0.25
    cur = "DH" if ma else "€"
    rate = rng.choice([20, 20, 10, 5.5]) if not ma else rng.choice([20, 14, 10])
    rows = [(rng.choice(SERVICES), rng.randint(1, 8), rng.randint(30, 900)) for _ in range(rng.randint(2, 5))]
    ht = round(sum(q * p for _, q, p in rows), 2)
    tva = round(ht * rate / 100, 2)
    ttc = round(ht + tva, 2)
    d = rdate(rng)
    due = d + timedelta(days=rng.choice([15, 30, 45, 60]))
    style = rng.randint(0, 1)
    num = rng.choice([f"FA-{d.year}-{rng.randint(1, 9999):04d}", f"F{d.year}{rng.randint(1, 999):03d}",
                      f"INV-{rng.randint(1000, 99999)}", f"{d.year}/{rng.randint(1, 999):03d}"])
    tpl = rng.randint(0, 2)
    c = canvas.Canvas(str(path), pagesize=A4)
    W, H = A4
    y = H - 25 * mm
    c.setFont("Helvetica-Bold", 15); c.drawString(20 * mm, y, sup)
    c.setFont("Helvetica", 9); y -= 6 * mm; c.drawString(20 * mm, y, addr(rng))
    y -= 5 * mm
    c.drawString(20 * mm, y, f"ICE : {rng.randint(10**14, 10**15 - 1)}" if ma else
                 f"SIRET : {rng.randint(10**13, 10**14 - 1)}  -  N° TVA : FR{rng.randint(10**10, 10**11 - 1)}")
    y -= 18 * mm
    lbl_num = ["Facture N° ", "FACTURE ", "Facture : "][tpl]
    c.setFont("Helvetica-Bold", 14); c.drawString(20 * mm, y, lbl_num + num)
    c.setFont("Helvetica", 10)
    y -= 9 * mm; c.drawString(20 * mm, y, f"Date d'émission : {fr_date(d, style)}")
    y -= 5.5 * mm
    due_lbl = rng.choice(["Date d'échéance : ", "Échéance : ", "Payable avant le "])
    c.drawString(20 * mm, y, due_lbl + fr_date(due, style))
    y -= 12 * mm
    c.setFont("Helvetica-Bold", 10); c.drawString(20 * mm, y, "Facturé à :" if tpl != 1 else "Client :")
    c.setFont("Helvetica", 10); y -= 5.5 * mm; c.drawString(20 * mm, y, cli)
    y -= 5 * mm; c.drawString(20 * mm, y, addr(rng))
    y -= 14 * mm
    c.setFont("Helvetica-Bold", 9)
    for x, t in [(20, "Désignation"), (110, "Qté"), (130, "Prix unitaire"), (165, "Montant")]:
        c.drawString(x * mm, y, t)
    c.line(20 * mm, y - 2 * mm, 190 * mm, y - 2 * mm)
    c.setFont("Helvetica", 9)
    for desc, q, p in rows:
        y -= 6 * mm
        c.drawString(20 * mm, y, desc); c.drawString(112 * mm, y, str(q))
        c.drawRightString(155 * mm, y, eur(p)); c.drawRightString(190 * mm, y, eur(q * p))
    y -= 14 * mm
    lab_ht = ["Total HT : ", "Montant HT : ", "Total HT : "][tpl]
    lab_ttc = ["Total TTC : ", "Net à payer : ", "Total TTC : "][tpl]
    rate_s = f"{rate:g}".replace(".", ",")
    lab_tva = [f"TVA ({rate_s} %) : ", f"TVA {rate_s}% : ", f"TVA ({rate_s} %) : "][tpl]
    c.setFont("Helvetica", 10)
    for lab, v in [(lab_ht, ht), (lab_tva, tva)]:
        c.drawRightString(150 * mm, y, lab); c.drawRightString(190 * mm, y, f"{eur(v)} {cur}"); y -= 6 * mm
    c.setFont("Helvetica-Bold", 11)
    c.drawRightString(150 * mm, y, lab_ttc); c.drawRightString(190 * mm, y, f"{eur(ttc)} {cur}")
    c.setFont("Helvetica", 8); y -= 22 * mm
    c.drawString(20 * mm, y, f"Paiement par virement - IBAN FR76 {rng.randint(1000, 9999)} {rng.randint(1000, 9999)} "
                             f"{rng.randint(1000, 9999)}")
    c.drawString(20 * mm, y - 4.5 * mm, "En cas de retard, des pénalités seront appliquées conformément à la loi.")
    c.save()
    gt = {"numero_facture": num, "date_emission": d.isoformat(), "date_echeance": due.isoformat(), "fournisseur": sup,
          "client": cli, "total_ht": f"{ht:.2f}", "taux_tva": f"{rate:g}", "tva": f"{tva:.2f}",
          "total_ttc": f"{ttc:.2f}", "devise": "MAD" if ma else "EUR"}
    return gt


# ----------------------------------------------------------------- TICKETS
def make_ticket(rng, path):
    name = rng.choice(["SUPERMARCHÉ CASINO", "BOULANGERIE DU COIN", "PHARMACIE CENTRALE", "CAFÉ DE LA PLACE",
                       "MARCHÉ FRAIS SARL", "LIBRAIRIE PAPETERIE", "CARREFOUR MARKET", "ÉPICERIE BENALI"])
    d = rdate(rng); items = rng.sample(PRODUCTS, rng.randint(2, 6))
    lines = [(n, q := rng.randint(1, 3), p) for n, p in items]
    total = round(sum(q * p for _, q, p in lines), 2)
    h = 230 + 14 * len(lines) + 140
    c = canvas.Canvas(str(path), pagesize=(226, h))
    y = h - 24
    c.setFont("Courier-Bold", 11); c.drawCentredString(113, y, name)
    c.setFont("Courier", 8); y -= 13; c.drawCentredString(113, y, addr(rng))
    y -= 11; c.drawCentredString(113, y, f"Tel : 0{rng.randint(1, 9)} {rng.randint(10, 99)} {rng.randint(10, 99)} "
                                         f"{rng.randint(10, 99)} {rng.randint(10, 99)}")
    y -= 18; c.drawString(10, y, f"Ticket n° {rng.randint(1000, 99999):05d}")
    y -= 11; c.drawString(10, y, f"Le {d.strftime('%d/%m/%Y')} à {rng.randint(8, 20):02d}:{rng.randint(0, 59):02d}")
    y -= 8; c.line(10, y, 216, y); y -= 12
    for n, q, p in lines:
        c.drawString(10, y, f"{n[:22]}"); c.drawRightString(216, y, f"{q} x {eur(p)}  {eur(q * p)}"); y -= 12
    y -= 2; c.line(10, y, 216, y); y -= 16
    c.setFont("Courier-Bold", 11); c.drawString(10, y, "TOTAL"); c.drawRightString(216, y, f"{eur(total)} EUR")
    c.setFont("Courier", 8); y -= 13; c.drawString(10, y, "Carte bancaire (CB)"); c.drawRightString(216, y, eur(total))
    y -= 11; c.drawString(10, y, f"dont TVA 5,5 %"); c.drawRightString(216, y, eur(total * 0.055 / 1.055))
    y -= 22; c.drawCentredString(113, y, "Merci de votre visite !")
    c.save()
    return {"company": name, "date": d.isoformat(), "total": f"{total:.2f}"}


# ----------------------------------------------------------------- CONTRATS
STY = ParagraphStyle("b", fontName="Helvetica", fontSize=10, leading=14)
STY_T = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=14, leading=18, spaceAfter=10)
STY_H = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=10.5, leading=14, spaceBefore=8)


def _render_paras(path, paras):
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=22 * mm, rightMargin=22 * mm, topMargin=20 * mm,
                            bottomMargin=20 * mm)
    flow = []
    for kind, txt in paras:
        flow.append(Paragraph(txt, {"t": STY_T, "h": STY_H, "p": STY}[kind]))
        if kind == "p":
            flow.append(Spacer(1, 3))
    doc.build(flow)


def make_contract(rng, path, kind):
    d = rdate(rng); style = rng.randint(0, 1); city = rng.choice(CITIES)[1]
    if kind == "travail":
        p1 = rng.choice(COMPANIES); p2 = person(rng); r1, r2 = "l'Employeur", "le Salarié"
        montant = rng.choice([2500, 3200, 4100, 5200, 6800]) + rng.choice([0, 50.5]); cdi = rng.random() < 0.5
        duree = "durée indéterminée" if cdi else f"{rng.choice([6, 12, 18])} mois"
        title = "CONTRAT DE TRAVAIL À DURÉE " + ("INDÉTERMINÉE" if cdi else "DÉTERMINÉE")
        body = [("h", "Article 1 – Engagement"),
                ("p", f"Le Salarié est engagé en qualité de {rng.choice(['technicien', 'comptable', 'développeur', 'assistant commercial'])}. "
                      f"Il exercera ses fonctions sous l'autorité de l'Employeur."),
                ("h", "Article 2 – Durée"),
                ("p", "Le présent contrat est conclu pour une durée indéterminée." if cdi else
                      f"Le présent contrat est conclu pour une durée de {duree}, à compter de la date de signature."),
                ("h", "Article 3 – Rémunération"),
                ("p", f"Le Salarié percevra un salaire mensuel brut de {eur(montant)} euros, versé à la fin de chaque mois."),
                ("h", "Article 4 – Temps de travail"),
                ("p", f"La durée hebdomadaire de travail est fixée à {rng.choice([35, 39, 40])} heures.")]
    elif kind == "bail":
        p1 = person(rng); p2 = person(rng); r1, r2 = "le Bailleur", "le Locataire"
        montant = rng.choice([450, 620, 780, 950, 1200]) + rng.choice([0, 0.5]); duree = f"{rng.choice([1, 3, 6])} ans"
        title = "CONTRAT DE BAIL D'HABITATION"
        body = [("h", "Article 1 – Objet"),
                ("p", f"Le Bailleur donne en location au Locataire un logement situé {addr(rng)}."),
                ("h", "Article 2 – Durée"),
                ("p", f"Le présent bail est consenti pour une durée de {duree}."),
                ("h", "Article 3 – Loyer"),
                ("p", f"Le loyer mensuel est fixé à {eur(montant)} euros, payable d'avance le 5 de chaque mois."),
                ("h", "Article 4 – Dépôt de garantie"),
                ("p", "Un dépôt de garantie équivalent à un mois de loyer est versé à la signature.")]
    else:
        p1, p2 = rng.sample(COMPANIES, 2); r1, r2 = "le Prestataire", "le Client"
        montant = rng.choice([3000, 5500, 8200, 12500, 18000]) + rng.choice([0, 0.5])
        duree = f"{rng.choice([3, 6, 12])} mois"
        title = "CONTRAT DE PRESTATION DE SERVICES"
        body = [("h", "Article 1 – Objet"),
                ("p", f"Le Prestataire s'engage à réaliser pour le Client une mission de {rng.choice(['développement logiciel', 'conseil', 'maintenance informatique', 'formation'])}."),
                ("h", "Article 2 – Durée"),
                ("p", f"Le présent contrat est conclu pour une durée de {duree}."),
                ("h", "Article 3 – Prix"),
                ("p", f"Le prix forfaitaire de la mission est de {eur(montant)} euros hors taxes."),
                ("h", "Article 4 – Confidentialité"),
                ("p", "Chaque partie s'engage à garder confidentielles les informations échangées.")]
    extra = rng.sample([
        ("h", "Article 5 – Résiliation"), ("p", "Chaque partie peut résilier le contrat moyennant un préavis écrit d'un mois."),
        ("h", "Article 6 – Litiges"), ("p", "Tout litige relèvera des tribunaux compétents du lieu de signature."),
        ("h", "Article 7 – Loi applicable"), ("p", "Le présent contrat est soumis au droit applicable dans le pays de signature.")], 6)
    extra = [extra[i] for i in range(0, 6)]
    paras = [("t", title), ("h", "ENTRE LES SOUSSIGNÉS"),
             ("p", f"D'une part, {'la société ' if p1 in COMPANIES else 'M. '}{p1}, domicilié(e) au {addr(rng)}, "
                   f"ci-après désigné(e) « {r1} »,"),
             ("p", f"Et d'autre part, {'la société ' if p2 in COMPANIES else 'M. '}{p2}, domicilié(e) au {addr(rng)}, "
                   f"ci-après désigné(e) « {r2} »."),
             ("p", "Il a été convenu et arrêté ce qui suit :")] + body + [
        ("h", "Article 5 – Résiliation"), ("p", "Chaque partie peut résilier le contrat moyennant un préavis écrit d'un mois."),
        ("h", "Article 6 – Litiges"), ("p", "Tout litige relèvera des tribunaux compétents du lieu de signature."),
        ("p", f"Fait à {city}, le {fr_date(d, style)}, en deux exemplaires originaux."),
        ("p", f"Signature de {r1} : ____________ &nbsp;&nbsp;&nbsp; Signature de {r2} : ____________")]
    _render_paras(path, paras)
    return {"type_contrat": kind, "partie_1": p1, "partie_2": p2, "date_signature": d.isoformat(),
            "montant": f"{montant:.2f}", "devise": "EUR", "duree": duree}


# ----------------------------------------------------------------- AUTRES
def make_other(rng, path, kind):
    d = rdate(rng); style = rng.randint(0, 1); sender = person(rng); city = rng.choice(CITIES)[1]
    objs = {"convocation": "Convocation à la réunion annuelle", "reclamation": "Réclamation concernant une commande",
            "attestation": "Attestation de scolarité", "note": "Note de service : horaires d'été",
            "invitation": "Invitation à la cérémonie de remise des diplômes"}
    obj = objs[kind]
    mail = f"{sender.split()[0].lower()}.{sender.split()[1].lower().replace(' ', '')}@exemple.fr"
    bodies = {
        "convocation": "Nous avons le plaisir de vous convier à la réunion annuelle qui se tiendra dans nos locaux. "
                       "Votre présence est vivement souhaitée. Merci de confirmer votre venue par retour de courrier.",
        "reclamation": "Je me permets de vous écrire au sujet de ma dernière commande, arrivée endommagée. "
                       "Je vous prie de bien vouloir procéder à un remplacement ou à un remboursement dans les meilleurs délais.",
        "attestation": "Je soussigné, directeur de l'établissement, atteste que l'étudiant(e) est régulièrement inscrit(e) "
                       "pour l'année universitaire en cours. Cette attestation est délivrée pour servir et valoir ce que de droit.",
        "note": "Nous informons l'ensemble du personnel que les horaires d'ouverture évoluent pour la période estivale. "
                "Les équipes sont invitées à s'organiser en conséquence.",
        "invitation": "Nous avons l'honneur de vous inviter à la cérémonie de remise des diplômes, suivie d'un cocktail. "
                      "Merci de bien vouloir nous retourner le coupon-réponse ci-joint."}
    paras = [("p", f"{sender}<br/>{addr(rng)}<br/>Email : {mail}<br/>Tél : 0{rng.randint(1, 9)} {rng.randint(10, 99)} "
                   f"{rng.randint(10, 99)} {rng.randint(10, 99)} {rng.randint(10, 99)}"),
             ("p", f"{city}, le {fr_date(d, style)}"), ("p", f"<b>Objet : {obj}</b>"), ("p", "Madame, Monsieur,"),
             ("p", bodies[kind]), ("p", "Veuillez agréer, Madame, Monsieur, l'expression de mes salutations distinguées."),
             ("p", sender)]
    _render_paras(path, paras)
    return {"objet": obj, "date": d.isoformat(), "email": mail}


# ----------------------------------------------------------------- DÉGRADATION (scan / photo)
def degrade(img, rng, strong=False):
    h, w = img.shape[:2]
    ang = rng.uniform(-3.5, 3.5) if strong else rng.uniform(-2, 2)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    out = cv2.warpAffine(img, M, (w, h), borderValue=(235, 235, 235), flags=cv2.INTER_LINEAR)
    out = (out.astype(np.float32) * rng.uniform(0.86, 1.0) + rng.uniform(-8, 8))
    nrng = np.random.default_rng(rng.randint(0, 10**6))
    out += nrng.normal(0, rng.uniform(4, 11 if strong else 8), out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


def pdf_to_img(pdf_path, dpi=200):
    with pymupdf.open(pdf_path) as doc:
        imgs = []
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            imgs.append(cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3),
                                     cv2.COLOR_RGB2BGR))
    return imgs


def finalize(tmp_pdf, out_dir, stem, i, rng, strong=False):
    """i%3 : 0 -> PDF natif, 1 -> scan JPG, 2 -> PDF scanné (image seule). Retourne (nom, format)."""
    mode = i % 3
    if mode == 0:
        tmp_pdf.replace(out_dir / f"{stem}.pdf")
        return f"{stem}.pdf", "native_pdf"
    imgs = [degrade(im, rng, strong) for im in pdf_to_img(tmp_pdf)]
    tmp_pdf.unlink()
    if mode == 1:
        cv2.imwrite(str(out_dir / f"{stem}.jpg"), imgs[0], [cv2.IMWRITE_JPEG_QUALITY, rng.randint(55, 82)])
        return f"{stem}.jpg", "scan_image"
    doc = pymupdf.open()
    for im in imgs:
        data = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        h, w = im.shape[:2]
        pg = doc.new_page(width=w * 72 / 200, height=h * 72 / 200)
        pg.insert_image(pg.rect, stream=data)
    doc.save(out_dir / f"{stem}.pdf"); doc.close()
    return f"{stem}.pdf", "scan_pdf"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sroie-parquet", nargs="*", default=[])
    ap.add_argument("--n-sroie", type=int, default=40)
    ap.add_argument("--n-invoices", type=int, default=36)
    ap.add_argument("--n-tickets", type=int, default=20)
    ap.add_argument("--n-contracts", type=int, default=36)
    ap.add_argument("--n-others", type=int, default=20)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = Path(a.out)
    for d in ("factures", "recus", "contrats", "autres"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows, gt = [], {}
    tmp = out / "_tmp.pdf"

    def add(dtype, folder, fname, fmt, source, fields):
        rows.append([f"{folder}/{fname}", dtype, "", source, fmt]); gt[f"{folder}/{fname}"] = fields

    for i in range(a.n_invoices):
        f = make_invoice(rng, tmp); fn, fmt = finalize(tmp, out / "factures", f"facture_{i:03d}", i, rng)
        add("facture", "factures", fn, fmt, "synthetique", f)
    for i in range(a.n_tickets):
        f = make_ticket(rng, tmp); fn, fmt = finalize(tmp, out / "recus", f"ticket_fr_{i:03d}", i, rng, strong=True)
        add("recu", "recus", fn, fmt, "synthetique", f)
    kinds = ["travail", "bail", "prestation"]
    for i in range(a.n_contracts):
        f = make_contract(rng, tmp, kinds[i % 3]); fn, fmt = finalize(tmp, out / "contrats", f"contrat_{i:03d}", i // 3, rng)
        add("contrat", "contrats", fn, fmt, "synthetique", f)
    okinds = ["convocation", "reclamation", "attestation", "note", "invitation"]
    for i in range(a.n_others):
        f = make_other(rng, tmp, okinds[i % 5]); fn, fmt = finalize(tmp, out / "autres", f"autre_{i:03d}", i // 2, rng)
        add("autre", "autres", fn, fmt, "synthetique", f)

    if a.sroie_parquet:
        import pyarrow.parquet as pq
        from PIL import Image
        n = 0
        for pqf in a.sroie_parquet:
            pf = pq.ParquetFile(pqf)
            for batch in pf.iter_batches(batch_size=20, columns=["image", "key", "entities"]):
                for r in batch.to_pylist():
                    if n >= a.n_sroie:
                        break
                    fn = f"sroie_{r['key']}.jpg"
                    Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB").save(out / "recus" / fn, quality=92)
                    e = r["entities"]; fields = {"company": e["company"]}
                    if (iso := parse_date(e["date"])): fields["date"] = iso
                    try: fields["total"] = f"{float(e['total'].replace(',', '').replace('RM', '').strip()):.2f}"
                    except Exception: pass
                    add("recu", "recus", fn, "photo_reelle", "SROIE", fields); n += 1
                if n >= a.n_sroie:
                    break

    # découpage 70/30 stratifié par type
    by = {}
    for r in rows: by.setdefault(r[1], []).append(r)
    for lst in by.values():
        rng.shuffle(lst)
        for k, r in enumerate(lst): r[2] = "train" if k < round(0.7 * len(lst)) else "test"
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["filename", "doc_type", "split", "source", "format"]); w.writerows(sorted(rows))
    json.dump(gt, open(out / "ground_truth.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    tmp.unlink(missing_ok=True)
    print(len(rows), "documents ->", out)


if __name__ == "__main__":
    main()
