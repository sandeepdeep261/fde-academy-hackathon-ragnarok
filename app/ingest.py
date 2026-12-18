"""Ingestion: read every file in the data room, decide what it is and whether it is in force,
and cut it into chunks that each carry the metadata retrieval needs.

One reader per kind of file:
  text PDF      pdftotext -layout (PyMuPDF fallback); tables re-read with pdfplumber so headers stay with rows
  scanned PDF   OCR of the page image (Tesseract). When a page also has a hidden text layer that disagrees
                with its image, the image wins: the text layer is someone else's OCR and can be wrong
  protected PDF opened with a password from the environment (SIU_PDF_PASSWORD), never from the data room
  damaged PDF   recorded as unreadable, so the assistant says so instead of guessing (Manual 2.8)
  Word          python-docx text as issued; tracked changes read from the XML and kept only as proposals
  Excel         every sheet, hidden ones flagged; formulas evaluated against their own workbook
  CSV           encoding detected (UTF-8, then cp1252)
  Markdown      paragraphs and bullet lines
  images        Tesseract, with a cached transcript for handwriting (by file hash)
  audio         Groq Whisper when a key is set, else PocketSphinx offline; cached by file hash

Every chunk carries: file, locator (clause, section, para, row, sheet, page), doc_type, version,
effective_from/to, status (in_force, proposed, withdrawn, lapsed, draft, archived, superseded,
future, not_lanesure, restricted, unreadable), region and authority (higher wins a conflict).
"""
import csv
import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import zipfile
from dataclasses import dataclass, field, asdict

from dates import parse_date, TODAY

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(HERE, "cache", "extracted.json")

# Authority when two documents disagree (Manual 2.1-2.9): wording first, then circulars in force,
# then the manual, SOP, guidelines; bulletins only report; FAQ and brochure simplify.
AUTHORITY = {"uploaded": 70, "wording": 100, "addon_wording": 100, "rate_card": 95, "circular": 90, "manual": 80, "sop": 75,
             "regional_memo": 70, "guideline": 70, "grievance_policy": 80, "rate_table": 65, "labour_rates": 70,
             "garage_register": 60, "bulletin": 55, "transcript": 40, "email": 40, "letter": 50,
             "field_note": 50, "chat": 50, "recording": 50, "siu": 60, "faq": 20, "brochure": 10,
             "fax": 30, "audit": 30, "other": 5, "other_insurer": 0, "archive": 0, "it_export": 5}


@dataclass
class Chunk:
    id: int
    file: str            # file name, as cited
    path: str            # path inside documents/
    locator: str         # "clause F1", "section 7.3", "para 2", "row 4"
    text: str
    doc_type: str
    title: str = ""
    version: str = ""
    effective_from: str = ""
    effective_to: str = ""
    status: str = "in_force"
    region: str = ""
    authority: int = 50
    meta: dict = field(default_factory=dict)


@dataclass
class Doc:
    file: str
    path: str
    doc_type: str
    title: str = ""
    text: str = ""
    version: str = ""
    effective_from: str = ""
    effective_to: str = ""
    status: str = "in_force"
    region: str = ""
    readable: bool = True
    reader: str = ""
    notes: list = field(default_factory=list)
    tables: list = field(default_factory=list)   # list of (locator, rows)
    sheets: dict = field(default_factory=dict)    # Excel: sheet -> {"state", "rows"}


# ---------------------------------------------------------------- cache of slow or external reads
def _load_cache():
    try:
        return json.load(open(CACHE_FILE, encoding="utf-8"))
    except Exception:
        return {}


CACHE = _load_cache()


def _save_cache():
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    json.dump(CACHE, open(CACHE_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=1, sort_keys=True)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


# ---------------------------------------------------------------- readers
def _ocr_image(png_bytes, psm="6"):
    """The ocr chain from providers.py (vision model, then PaddleOCR, then Tesseract, in the admin console's order),
    compared with local Tesseract: whichever reads the page with fewer non-words wins."""
    import providers
    text, pid = providers.run("ocr", {"image": png_bytes})
    local = _tesseract(png_bytes, psm)
    if text and garbled(text) <= garbled(local):
        return text
    return local


def _tesseract(png_bytes, psm="6"):
    """Tesseract, one uniform block of text (psm 6) keeps lines whole on letters and circulars."""
    if shutil.which("tesseract"):
        p = subprocess.run(["tesseract", "stdin", "stdout", "--psm", psm], input=png_bytes, capture_output=True)
        return p.stdout.decode("utf-8", "ignore")
    try:
        import pytesseract
        from PIL import Image
        return pytesseract.image_to_string(Image.open(io.BytesIO(png_bytes)), config=f"--psm {psm}")
    except Exception:
        return ""


VOCAB = set()   # words seen in the data room's clean text; filled while loading


def garbled(text):
    """Share of words (3+ letters) that are not real words of this data room. An illegible scan scores high."""
    words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", text)]
    if len(words) < 8:
        return 1.0
    vocab = VOCAB or set(re.findall(r"[a-z]{3,}", open(__file__, encoding="utf-8").read().lower()))
    return sum(1 for w in words if w not in vocab) / len(words)


def read_pdf(path, password=None):
    """Return (text, tables, reader, notes). Scanned pages are OCR'd from the image."""
    import pymupdf
    notes = []
    doc = pymupdf.open(path)
    protected = bool(doc.needs_pass)
    if protected:
        if not password or not doc.authenticate(password):
            return "", [], "protected", ["password-protected; no valid password configured"]
        notes.append("opened with the configured password")
    pages, scanned = [], 0
    for page in doc:
        layer = page.get_text()
        img_area = sum((r.width * r.height) for img in page.get_images(full=True) for r in page.get_image_rects(img[0]))
        is_scan = img_area > 0.5 * page.rect.width * page.rect.height
        if is_scan:
            scanned += 1
            # 150 dpi reads these scans best: at 200-300 dpi Tesseract turns the ₹ sign into a 2 or a 7
            ocr = _ocr_image(page.get_pixmap(dpi=150).tobytes("png"))
            if layer.strip() and _numbers(layer) != _numbers(ocr):
                notes.append(f"page {page.number + 1}: hidden text layer disagrees with the image; image used")
            pages.append(ocr if ocr.strip() else layer)
        else:
            extra = []
            for img in page.get_images(full=True):   # a table or figure pasted as a picture (E6)
                rects = page.get_image_rects(img[0])
                if rects and rects[0].width * rects[0].height > 0.05 * page.rect.width * page.rect.height:
                    pix = pymupdf.Pixmap(doc, img[0])
                    if pix.n - pix.alpha >= 4:
                        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                    png = pix.tobytes("png")
                    ocr = min((_ocr_image(png, m) for m in ("3", "6")), key=garbled)   # tables read better as psm 3
                    if ocr.strip():
                        extra.append("[text read from an image on this page]\n" + ocr)
                        notes.append(f"page {page.number + 1}: image OCR'd")
            pages.append(layer + ("\n" + "\n".join(extra) if extra else ""))
    reader = "ocr" if scanned else "text+image-ocr" if any("image OCR" in n for n in notes) else "text"
    text = "\n\f".join(pages)
    if reader == "text" and shutil.which("pdftotext") and not protected:   # pages without pictures only
        try:  # keeps the column layout of clause tables
            laid = subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True, timeout=30).stdout.decode()
            text = laid if laid.strip() else text
        except Exception:
            pass
    tables = []
    if reader.startswith("text") and not protected:
        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                for n, p in enumerate(pdf.pages, 1):
                    for t in p.extract_tables():
                        if t and len(t) > 1:
                            tables.append((f"page {n}", [[(c or "").replace("\n", " ").strip() for c in row] for row in t]))
        except Exception:
            pass
    return text, tables, reader, notes


def _numbers(s):
    return sorted(set(re.findall(r"\d[\d,]{2,}", s)))


def read_docx(path):
    """Text as issued (deletions kept, insertions dropped) and the tracked changes as proposals."""
    xml = zipfile.ZipFile(path).read("word/document.xml").decode("utf-8")
    proposals = []
    for m in re.finditer(r"<w:(ins|del)\b[^>]*>(.*?)</w:\1>", xml, re.S):
        t = "".join(re.findall(r"<w:(?:t|delText)[^>]*>([^<]*)<", m.group(2)))
        proposals.append((m.group(1), t))
    issued = re.sub(r"<w:ins\b[^>]*>.*?</w:ins>", "", xml, flags=re.S)
    issued = issued.replace("<w:delText", "<w:t").replace("</w:delText>", "</w:t>")
    paras = []
    for p in re.findall(r"<w:p\b.*?</w:p>", issued, re.S):
        style = re.search(r'<w:pStyle w:val="([^"]+)"', p)
        t = "".join(re.findall(r"<w:t(?:\s[^>]*)?>([^<]*)</w:t>", p))
        if t.strip():
            paras.append(("# " if style and style.group(1).lower().startswith(("heading", "title")) else "") + t)
    return "\n".join(paras), proposals


def _eval_formula(f, sheets, sheet):
    """Enough of Excel for a rate card: cell refs (with sheet names and $), + - * /, ROUND."""
    expr = f.lstrip("=")

    def ref(m):
        sh = (m.group(1) or sheet).strip("'!")
        col, row = m.group(2).replace("$", ""), int(m.group(3))
        rows = sheets[sh]["rows"]
        ci = 0
        for ch in col:
            ci = ci * 26 + ord(ch.upper()) - 64
        v = rows[row - 1][ci - 1]
        if isinstance(v, str) and v.startswith("="):
            v = _eval_formula(v, sheets, sh)
        return repr(float(v))
    expr = re.sub(r"((?:'[^']+'|[A-Za-z_][\w]*)!)?(\$?[A-Z]{1,2})\$?(\d+)", ref, expr)
    expr = re.sub(r"\bROUND\(", "_round(", expr, flags=re.I)
    return eval(expr, {"__builtins__": {}}, {"_round": lambda x, n=0: round(x + (1e-9 if x >= 0 else -1e-9), int(n))})


def read_xlsx(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=False)
    sheets = {ws.title: {"state": ws.sheet_state, "rows": [list(r) for r in ws.iter_rows(values_only=True)]} for ws in wb.worksheets}
    for name, s in sheets.items():
        for r in s["rows"]:
            for i, v in enumerate(r):
                if isinstance(v, str) and v.startswith("="):
                    try:
                        val = _eval_formula(v, sheets, name)
                        r[i] = int(val) if float(val).is_integer() else val
                    except Exception:
                        r[i] = None
    return sheets


def read_csv(path):
    raw = open(path, "rb").read()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    dialect = csv.Sniffer().sniff(text.splitlines()[0]) if text else csv.excel
    rows = list(csv.reader(io.StringIO(text), dialect))
    return rows, enc


def read_image(path):
    key = sha(path)
    if key in CACHE:
        return CACHE[key]["text"], CACHE[key].get("reader", "cache")
    png = open(path, "rb").read()
    text = min((_ocr_image(png, m) for m in ("3", "6")), key=garbled)
    CACHE[key] = {"file": os.path.basename(path), "reader": "tesseract", "text": text}
    _save_cache()
    return text, "tesseract"


def read_audio(path):
    key = sha(path)
    if key in CACHE:
        return CACHE[key]["text"], CACHE[key].get("reader", "cache")
    text, reader = "", ""
    import providers
    text, pid = providers.run("stt", {"audio": open(path, "rb").read(), "filename": os.path.basename(path)})
    reader = pid or ""
    if not text:
        try:
            import wave
            from pocketsphinx import Decoder
            w = wave.open(path)
            d = Decoder(samprate=w.getframerate())
            d.start_utt()
            d.process_raw(w.readframes(w.getnframes()), full_utt=True)
            d.end_utt()
            text, reader = (d.hyp().hypstr if d.hyp() else ""), "pocketsphinx"
        except Exception:
            pass
    if text:
        CACHE[key] = {"file": os.path.basename(path), "reader": reader, "text": text}
        _save_cache()
    return text, reader


# ---------------------------------------------------------------- what a document is
def classify(rel, text):
    """doc_type, version, effective dates, status and region, from the path and the text."""
    name = os.path.basename(rel)
    low, d = name.lower(), {"doc_type": "other", "version": "", "effective_from": "", "effective_to": "",
                            "status": "in_force", "region": "", "title": name}
    first = text[:600]
    if rel.startswith("_archive/") or "/_archive/" in rel:
        d.update(doc_type="archive", status="archived")
        if "draft" in low:
            d["status"] = "draft"
        return d
    if rel.startswith("21_Other_Insurers"):
        d.update(doc_type="other_insurer", status="not_lanesure")
        return d
    m = re.search(r"policy_wording_private_car_v(\d+)", low)
    if m:
        d.update(doc_type="wording", version=f"v{m.group(1)}")
        e = re.search(r"Effective (\d{1,2} \w+ \d{4})", first)
        if e:
            d["effective_from"] = parse_date(e.group(1)).isoformat()
        if "draft" in low or "DRAFT" in first:
            d["status"] = "draft"
        return d
    table = [("addon_covers", "addon_wording"), ("claims_desk_sop_v2.4", "sop"), ("claims_desk_sop", "sop"),
             ("surveyor_guidelines", "guideline"), ("rate_tables", "rate_table"), ("network_garages", "garage_register"),
             ("customer_faq", "faq"), ("brochure", "brochure"), ("approval_emails", "email"),
             ("helpline_call_transcripts", "transcript"), ("grievance_redressal", "grievance_policy"),
             ("motor_claims_manual", "manual"), ("field_note", "field_note"), ("authorisation", "letter"),
             ("helpline_recording", "recording"), ("rate_card_addendum", "rate_card"), ("garage_audit", "audit"),
             ("siu_case", "siu"), ("it_service_desk", "it_export"), ("labour_rate_card", "labour_rates"),
             ("fax_", "fax"), ("chat_screenshot", "chat"), ("memo_", "regional_memo"), ("facilities_notice", "other"),
             ("circular_ls-cl", "circular"), ("bulletin_", "bulletin")]
    for key, kind in table:
        if key in low:
            d["doc_type"] = kind
            break
    if "under_review" in low:
        d["status"] = "proposed"
    if d["doc_type"] == "siu":
        d["status"] = "restricted"
    if d["doc_type"] == "rate_card":
        e = re.search(r"start on or after (\d{1,2} \w+ \d{4})", text)
        if e:
            d["effective_from"] = parse_date(e.group(1)).isoformat()
    if d["doc_type"] == "bulletin":
        m = re.search(r"(\d{4}-\d{2}-\d{2})", low)
        d["effective_from"] = m.group(1) if m else ""
    if d["doc_type"] == "faq":
        d["status"] = "superseded_by_wording"
    if d["doc_type"] == "regional_memo":
        m = re.search(r"Region\s+([A-Z][a-z]+-\d)", text)
        d["region"] = m.group(1) if m else ""
    if d["doc_type"] == "circular":
        m = re.search(r"Circular\s+LS\s*/\s*CL\s*/\s*(\d{4})\s*/\s*(\d+)", text)
        if m:
            d["title"] = f"Circular LS/CL/{m.group(1)}/{m.group(2)}"
        m = re.search(r"Date:\s*(\d{1,2} \w+ \d{4})", text)
        if m:
            d["effective_from"] = parse_date(m.group(1)).isoformat()
        m = re.search(r"Region\s+([A-Z][a-z]+-\d)", text.replace("Reg1on", "Region"))
        d["region"] = m.group(1) if m else ""
    return d


# ---------------------------------------------------------------- chunking
CLAUSE = re.compile(r"^\s{0,3}([A-Z]{1,2}\d{1,2}[A-Z]?|\d{1,2}\.\d{1,2}|[RSNKP]\d{1,2})\s{1,}([A-Z\"'(₹].*)$")


def chunk_clauses(text, prefix="clause"):
    """Cut a wording, manual or policy into its numbered clauses and its schedules/annexures."""
    out, cur, head = [], None, None
    # Some PDFs put a clause number alone on its line ("7.3" then the text): join it to the text line.
    text = re.sub(r"(?m)^[ \t]{0,3}((?:[A-Z]{1,2}\d{1,2}[A-Z]?|\d{1,2}\.\d{1,2}))[ \t]*\n[ \t]*(?=[A-Z\"'(₹])", r"\1 ", text)
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip().startswith(("Fictional document", "LaneSure General Insurance Limited ")) \
                and "Page" in line or re.match(r"^\s*LaneSure General Insurance Limited\s{3,}", line):
            continue
        s = line.strip()
        sched = re.match(r"^(Schedule [A-Z]|Annexure [A-Z]|Part [A-Z]\.|\d{1,2}\. [A-Z][a-z]|Section [A-Z]:)[^\n]*", s)
        m = CLAUSE.match(line)
        if sched and not m:
            if cur:
                out.append(cur)
            label = sched.group(1).rstrip(".")
            loc = label if label.startswith(("Schedule", "Annexure")) else None
            head = s
            cur = (loc, [s]) if loc else None
            continue
        in_annexure = bool(head) and head.startswith("Annexure") and "." in m.group(1) if m else False   # a table row, not a clause
        if m and not in_annexure and not re.match(r"^\d{1,2}\.\d{1,2}\s+(am|pm)", s, re.I):
            if cur:
                out.append(cur)
            cid = m.group(1)
            kind = "section" if "." in cid else prefix
            cur = (f"{kind} {cid}", [f"{head or ''} — {cid} {m.group(2)}".strip(" —")])
            continue
        if cur:
            cur[1].append(s)
    if cur:
        out.append(cur)
    return [(loc, re.sub(r"\s+", " ", " ".join(lines)).strip()) for loc, lines in out if loc]


def chunk_paragraphs(text, numbered=True):
    out, n = [], 0
    for para in re.split(r"\n\s*\n|\n(?=\s*\d+\.\s)", text):
        p = re.sub(r"\s+", " ", para).strip()
        if len(p) < 15 or p.startswith("Fictional document"):
            continue
        m = re.match(r"^(\d+)[.,]\s", p) if numbered else None
        n += 1
        out.append((f"para {m.group(1)}" if m else f"para {n}", p))
    return out


def chunk_markdown(text):
    out, head = [], ""
    for block in re.split(r"\n\s*\n", text):
        b = block.strip()
        if not b:
            continue
        if b.startswith("#"):
            head = b.lstrip("# ").splitlines()[0]
            rest = "\n".join(b.splitlines()[1:]).strip()
            if not rest:
                continue
            b = rest
        lines = [l for l in b.splitlines() if l.strip()]
        if len(lines) > 1 and all(l.lstrip().startswith(("-", "*")) for l in lines):
            for i, l in enumerate(lines, 1):
                out.append((f"{head or 'item'}, item {i}" if head else f"item {i}", f"{head}: {l.lstrip('-* ')}"))
        else:
            out.append((head or f"para {len(out) + 1}", (head + ": " if head else "") + " ".join(lines)))
    return out


# ---------------------------------------------------------------- the whole data room
TYPED_FOLDER = re.compile(r"^\d{2}_([A-Za-z_]+)/")


def context_label(doc):
    """What kind of thing this is, read from the folder it sits in, put in front of every chunk so a search for "chat"
    or "field note" can find text that never says so itself (contextual retrieval). Circulars, bulletins, wordings and
    sheets already carry their own title."""
    m = TYPED_FOLDER.match(doc.path)
    if m and m.group(1).lower().startswith("upload"):
        return ""
    if not m or doc.doc_type in ("circular", "bulletin", "wording", "regional_memo", "other_insurer", "archive", "email", "it_export"):
        return ""
    label = m.group(1).replace("_", " ").lower()
    label = re.sub(r"s$", "", label)   # "customer chats" -> "customer chat"
    claim = re.search(r"CL-\d{2}-\d{7}", doc.file)
    return f"{label}{' for claim ' + claim.group() if claim else ''}"


def load(data_dir):
    root = os.path.join(data_dir, "documents")
    siu_pw = os.environ.get("SIU_PDF_PASSWORD", "")
    docs, chunks = [], []

    def add(doc, loc, text, **meta):
        if not text or not text.strip():
            return
        ctx = context_label(doc)
        if ctx and not text.startswith(ctx):
            text = f"{ctx}: {text}"
        chunks.append(Chunk(id=len(chunks), file=doc.file, path=doc.path, locator=loc, text=text.strip(),
                            doc_type=doc.doc_type, title=doc.title, version=doc.version,
                            effective_from=meta.pop("effective_from", doc.effective_from),
                            effective_to=meta.pop("effective_to", doc.effective_to),
                            status=meta.pop("status", doc.status), region=meta.pop("region", doc.region),
                            authority=AUTHORITY.get(doc.doc_type, 30), meta=meta))

    for path in glob.glob(os.path.join(root, "**", "*.md"), recursive=True):   # vocabulary for the legibility test
        VOCAB.update(re.findall(r"[a-z]{3,}", open(path, encoding="utf-8-sig", errors="ignore").read().lower()))
    for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        if os.path.isdir(path):
            continue
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        name, ext = os.path.basename(path), os.path.splitext(path)[1].lower()
        text, tables, reader, notes, readable, sheets = "", [], "", [], True, {}
        try:
            if ext == ".pdf":
                key = sha(path)
                hit = CACHE.get(key) if CACHE.get(key, {}).get("kind") == "pdf" else None
                if hit:   # OCR is slow: reuse what was read from this exact file before
                    text, tables, reader, notes = hit["text"], [tuple(t) for t in hit["tables"]], hit["reader"], hit["notes"]
                else:
                    text, tables, reader, notes = read_pdf(path, siu_pw if "siu" in name.lower() else None)
                    if reader not in ("text", "protected") and "password" not in " ".join(notes):   # never cache protected text
                        CACHE[key] = {"kind": "pdf", "file": name, "text": text, "tables": tables, "reader": reader, "notes": notes}
                        _save_cache()
                if reader == "protected":
                    readable = False
                elif reader == "ocr" and garbled(text) > 0.5:
                    readable, notes = False, notes + [f"OCR noise {garbled(text):.0%}: illegible"]
            elif ext == ".docx":
                text, proposals = read_docx(path)
                reader = "docx"
                notes = [f"tracked {k}: '{t}'" for k, t in proposals]
            elif ext == ".xlsx":
                sheets, reader = read_xlsx(path), "xlsx"
                text = "\n".join(" | ".join("" if v is None else str(v) for v in r) for s in sheets.values() for r in s["rows"])
            elif ext == ".csv":
                rows, enc = read_csv(path)
                reader, text = f"csv ({enc})", "\n".join("; ".join(r) for r in rows)
                tables = [("rows", rows)]
            elif ext in (".md", ".txt"):
                text, reader = open(path, encoding="utf-8-sig").read(), "markdown"
            elif ext in (".png", ".jpg", ".jpeg"):
                text, reader = read_image(path)
            elif ext in (".wav", ".mp3", ".m4a"):
                text, reader = read_audio(path)
        except Exception as e:  # a damaged file never stops the service
            readable, notes = False, [f"could not be read: {type(e).__name__}"]
        if ext in (".pdf",) and not text.strip() and readable:
            readable, notes = False, notes + ["no text"]
        info = classify(rel, text)
        if rel.startswith("90_Uploaded/") and info["doc_type"] == "other":
            info["doc_type"] = "uploaded"     # added by an admin from the console: trusted, but below wordings and circulars
        doc = Doc(file=name, path=rel, text=text, readable=readable, reader=reader, notes=notes, tables=tables,
                  sheets=sheets, **{k: info[k] for k in ("doc_type", "version", "effective_from", "effective_to",
                                                         "status", "region", "title")})
        if not readable and doc.status == "in_force":
            doc.status = "unreadable"
        docs.append(doc)
        _chunk_doc(doc, add)
    _link_versions(docs, chunks)
    _link_circulars(docs, chunks, TODAY)
    return docs, chunks


def _chunk_doc(doc, add):
    t, kind = doc.text, doc.doc_type
    if not doc.readable:
        add(doc, "whole document", f"{doc.file}: this document could not be read ({'; '.join(doc.notes)}).",
            status="unreadable")
        return
    if kind in ("wording", "addon_wording", "grievance_policy", "guideline", "manual"):
        for loc, body in chunk_clauses(t):
            add(doc, loc, body)
        for loc, rows in doc.tables:   # tables re-read so each row keeps its headers
            hdr = rows[0]
            for i, r in enumerate(rows[1:], 1):
                line = "; ".join(f"{h}: {v}" for h, v in zip(hdr, r) if v)
                if kind == "manual" and hdr and hdr[0].startswith("No."):
                    eid = r[0].replace(" ", "").replace("\n", "")
                    status = "in_force" if r[4].lower().startswith("approved") else \
                        "withdrawn" if "withdrawn" in r[4].lower() else "proposed"
                    add(doc, f"Annexure C, endorsement {eid}", f"Annexure C endorsement {eid} amends section {r[1]}: {r[2]} "
                        f"Effective {r[3]}. Status: {r[4]}.", status=status, endorsement=eid, amends=r[1],
                        effective_from=(parse_date(r[3]).isoformat() if parse_date(r[3]) else ""))
                elif kind != "manual":
                    add(doc, f"{loc}, table row {i}", line)
    elif kind == "sop":
        head, n = "", 0
        for line in t.splitlines():
            if line.startswith("# "):
                head = line[2:]
                continue
            n += 1
            sec = re.match(r"(\d+)\.", head)
            add(doc, f"section {sec.group(1)}" if sec else f"para {n}", f"{head}: {line}")
        for note in doc.notes:
            add(doc, "tracked change", f"Proposed, not in force (tracked change): {note}", status="proposed")
    elif kind in ("circular", "regional_memo", "rate_card", "letter", "audit", "other", "fax"):
        head = re.sub(r"\s+", " ", " ".join(t.split("\n")[:8]))[:300]
        subj = re.search(r"Subject:\s*(.+)", t)
        paras = chunk_paragraphs(t)
        for loc, body in paras:
            label = doc.title if " " in doc.title else ""   # a file name is not content
            add(doc, loc, f"{label + '. ' if label else ''}{('Subject: ' + subj.group(1).strip() + '. ') if subj else ''}{body}")
        if len(paras) < 2:   # a whole-document chunk only when the paragraphs did not split it: otherwise it duplicates them
            add(doc, "whole document", re.sub(r"\s+", " ", t)[:3000])
    elif kind == "bulletin":
        for loc, body in chunk_markdown(t):
            add(doc, loc, f"Bulletin of {doc.effective_from}: {body}")
    elif kind in ("faq", "transcript", "other_insurer", "archive") and doc.file.endswith(".md"):
        for loc, body in chunk_markdown(t):
            add(doc, loc, body)
    elif kind in ("email", "it_export"):
        rows = doc.tables[0][1]
        for i, r in enumerate(rows[1:], 1):
            add(doc, f"row {i}", "; ".join(f"{h}: {v}" for h, v in zip(rows[0], r)))
    elif doc.sheets:
        for sh, s in doc.sheets.items():
            rows = [r for r in s["rows"] if any(v is not None for v in r)]
            if not rows:
                continue
            hdr = [str(h) for h in rows[0]]
            status = "superseded" if "superseded" in sh.lower() or s["state"] == "veryHidden" else "in_force"
            for i, r in enumerate(rows[1:], 1):
                add(doc, f"sheet {sh}, row {i}", f"{doc.title} / {sh}: " + "; ".join(f"{h}: {v}" for h, v in zip(hdr, r) if v is not None),
                    status=status, sheet=sh, sheet_state=s["state"])
    else:  # chat, field note, recording, siu, other insurers' PDFs, archive PDFs
        for loc, body in chunk_paragraphs(t, numbered=False):
            add(doc, loc, body)


CIRC_ID = re.compile(r"LS[/\-]?CL[/\-]?(\d{4})[/\-]?(\d{1,3})", re.I)


def _circular_key(d):
    m = CIRC_ID.search(d.file) or CIRC_ID.search(d.text[:400])
    return (m.group(1), int(m.group(2))) if m else None


def _link_circulars(docs, chunks, today):
    """"Circular X is withdrawn with effect from <date>" / "replaces circular X": the target is no longer in force.
    Matches the circular named in the sentence, so a scanned circular with a garbled title is still found by its file name."""
    circ = {_circular_key(d): d for d in docs if d.doc_type == "circular" and _circular_key(d)}
    for d in docs:
        if d.doc_type != "circular" or not d.readable:
            continue
        for sent in re.split(r"(?<=[.;])\s+", re.sub(r"\s+", " ", d.text)):
            if not re.search(r"\b(withdrawn|withdraws|replaces|replaced|supersede[sd]?|revoked|revokes|cancel(?:s|led)?)\b", sent, re.I):
                continue
            for y, n in CIRC_ID.findall(sent):
                target = circ.get((y, int(n)))
                if not target or target is d:
                    continue
                m = re.search(r"(?:with effect from|effective|from|on)\s+(\d{1,2} \w+ \d{4})", sent, re.I)
                end = parse_date(m.group(1)) if m else parse_date(d.effective_from)
                if end and end <= today:
                    target.status, target.effective_to = "withdrawn", end.isoformat()
                    target.notes.append(f"withdrawn by {d.file} on {end.isoformat()}")
                    for c in chunks:
                        if c.file == target.file:
                            c.status, c.effective_to = "withdrawn", end.isoformat()


def _link_versions(docs, chunks):
    """Each wording version is in force from its date until the next one starts (clause A2)."""
    ws = sorted([d for d in docs if d.doc_type == "wording" and d.status == "in_force" and d.effective_from],
                key=lambda d: d.effective_from)
    for a, b in zip(ws, ws[1:]):
        a.effective_to = b.effective_from
    ends = {d.file: d.effective_to for d in ws}
    for c in chunks:
        if c.file in ends:
            c.effective_to = ends[c.file]


if __name__ == "__main__":
    import sys
    docs, chunks = load(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data"))
    for d in docs:
        print(f"{d.path:<60} {d.doc_type:<15} {d.version:<3} {d.status:<12} {d.reader:<14} {d.region:<9} {'; '.join(d.notes)[:80]}")
    print(len(docs), "documents,", len(chunks), "chunks")
