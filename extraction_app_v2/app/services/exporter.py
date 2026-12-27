"""Exports JSON et Excel d'un document traité."""
import io
import json

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


class Exporter:
    def to_json(self, doc):
        return json.dumps(doc, ensure_ascii=False, indent=2).encode("utf-8")

    def to_xlsx(self, doc):
        wb = Workbook()
        ws = wb.active
        ws.title = "Champs"
        head = ["Champ", "Valeur finale", "Valeur extraite", "Corrigé", "Confiance", "Validation"]
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="1F3A8A")
        warn = PatternFill("solid", fgColor="FDE68A")
        for f in doc["fields"]:
            ws.append([f["name"], f["final_value"], f["value"], "oui" if f["corrected"] else "non",
                       f["confidence"], f["validation_status"]])
            if f["validation_status"] != "ok":
                for c in ws[ws.max_row]:
                    c.fill = warn
            ws.cell(ws.max_row, 5).number_format = "0%"
        for i, w in enumerate([22, 40, 40, 10, 12, 14], 1):
            ws.column_dimensions[get_column_letter(i)].width = w
        info = wb.create_sheet("Document")
        for k in ("document_id", "filename", "doc_type", "type_confidence", "pages", "status"):
            info.append([k, doc.get(k)])
        if doc.get("issues"):
            iss = wb.create_sheet("Avertissements")
            iss.append(["Champ", "Niveau", "Message"])
            for i in doc["issues"]:
                iss.append([i["field"], i["level"], i["message"]])
        for s in wb.worksheets:
            for row in s.iter_rows():
                for c in row:
                    c.alignment = Alignment(vertical="top", wrap_text=True)
        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()
