"""
src/parser.py : PDF (CV ou offre) -> texte propre -> JSON structuré à 4 sections.

Sections : experience (pro + projets), education, skills, languages (+ other)

Dépendances : pip install pymupdf
Optionnel (OCR) : pip install pytesseract pillow  (+ binaire tesseract, langues fra+eng)

Usage :
    python src/parser.py cv.pdf --out cv.json
    python src/parser.py offre.pdf --kind offer --out offre.json
    (un .txt est aussi accepté, utile pour les offers copiées/collées)
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF (nom récent)
except ImportError:
    import fitz  # ancien nom

SECTIONS = ["experience", "education", "skills", "languages"]


# ----------------------------------------------------------------------------
# Utilitaires
# ----------------------------------------------------------------------------
def _norm(s: str) -> str:
    """minuscules, sans accents ni ponctuation (pour comparer des titres)."""
    s = s.replace("&", " and ")
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ----------------------------------------------------------------------------
# 1. EXTRACTION (PyMuPDF, gestion basique des colonnes, fallback OCR)
# ----------------------------------------------------------------------------
def _find_column_split(narrow_blocks, width):
    """Cherche un x vertical que (presque) aucun bloc ne traverse => 2 colonnes."""
    for s in range(int(0.2 * width), int(0.8 * width), 5):
        crossing = sum(1 for b in narrow_blocks if b[0] < s < b[2])
        left = sum(1 for b in narrow_blocks if b[2] <= s)
        right = sum(1 for b in narrow_blocks if b[0] >= s)
        if crossing == 0 and left >= 3 and right >= 3:
            return s
    return None


def _page_text(page) -> str:
    W = page.rect.width
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    if not blocks:
        return ""
    narrow = [b for b in blocks if (b[2] - b[0]) < 0.7 * W]
    full = [b for b in blocks if (b[2] - b[0]) >= 0.7 * W]
    split = _find_column_split(narrow, W)

    if split is None:  # une colonne : ordre de lecture classique
        ordered = sorted(blocks, key=lambda b: (round(b[1]), b[0]))
    else:  # deux colonnes : en-têtes pleine largeur, colonne gauche, colonne droite
        left = sorted([b for b in narrow if b[2] <= split], key=lambda b: b[1])
        right = sorted([b for b in narrow if b[0] >= split], key=lambda b: b[1])
        col_top = min(b[1] for b in left + right)
        top = sorted([b for b in full if b[1] < col_top], key=lambda b: b[1])
        bottom = sorted([b for b in full if b[1] >= col_top], key=lambda b: b[1])
        ordered = top + left + right + bottom
    return "\n".join(b[4].strip() for b in ordered)


def _ocr_page(page) -> str:
    try:
        import pytesseract
        from PIL import Image

        pix = page.get_pixmap(dpi=300)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return pytesseract.image_to_string(img, lang="fra+eng")
    except Exception:
        return ""


def extract_pages(pdf_path: str):
    """Retourne (liste de textes par page, méta)."""
    doc = fitz.open(pdf_path)
    pages = [_page_text(p) for p in doc]
    ocr_used = False
    if sum(len(t.strip()) for t in pages) < 100:  # PDF scanné probable
        pages = [_ocr_page(p) for p in doc]
        ocr_used = True
    return pages, {"n_pages": len(doc), "ocr_used": ocr_used}


# ----------------------------------------------------------------------------
# 2. NETTOYAGE
# ----------------------------------------------------------------------------
_BULLETS = r"^[\s]*[•▪●◦■□►▶➢✓✔·‣⁃*]+\s*"
_PAGE_NUM = re.compile(r"^\s*(page\s*)?\d+(\s*(/|sur|of)\s*\d+)?\s*$", re.I)


def clean_pages(pages: list[str]) -> str:
    pages = [unicodedata.normalize("NFKC", p).replace("\u00ad", "") for p in pages]
    split = [[l.strip() for l in p.split("\n")] for p in pages]

    # lignes courtes répétées sur toutes les pages = en-têtes/pieds de page
    repeated = set()
    if len(split) >= 2:
        cnt = Counter(l for p in split for l in set(p) if l and len(l) < 60)
        repeated = {l for l, c in cnt.items() if c == len(split)}

    out = []
    for lines in split:
        keep = [l for l in lines if l not in repeated and not _PAGE_NUM.match(l)]
        out.append("\n".join(keep))
    text = "\n".join(out)

    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # mots coupés
    text = re.sub(_BULLETS, "- ", text, flags=re.M)        # puces -> "- "
    text = re.sub(r"\n\s*\|\s*\n", " | ", text)  # "|" isolé -> inline
    text = re.sub(r"[ \t\u00a0]+", " ", text)              # espaces
    text = "\n".join(l.strip() for l in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ----------------------------------------------------------------------------
# 3. DÉTECTION DES SECTIONS
# ----------------------------------------------------------------------------
_COMMON = {
    "experience": [
        "experience", "experiences", "experience professionnelle",
        "experiences professionnelles", "parcours professionnel", "work experience",
        "professional experience", "work history", "employment history", "stages",
        "internships", "projets", "projects", "projets personnels",
        "personal projects", "academic projects", "projets academiques",
        "realisations", "projets realises", "selected projects",
    ],
    "education": [
        "formation", "formations", "education", "diplomes", "etudes",
        "parcours academique", "parcours scolaire", "academic background",
        "cursus", "formation academique", "education and training",
        "formation et diplomes",
    ],
    "skills": [
        "competences", "competences techniques", "skills", "technical skills",
        "hard skills", "soft skills", "competences cles", "key skills", "outils",
        "technologies", "tech stack", "stack technique", "savoir faire",
        "expertise", "outils et technologies", "competences informatiques",
        "ce que je sais faire",
    ],
    "languages": [
        "langues", "languages", "competences linguistiques", "langues parlees",
    ],
    "other": [
        "centres d interet", "interets", "hobbies", "loisirs", "interests",
        "benevolat", "volunteering", "certifications", "certificats",
        "publications", "references", "awards", "distinctions", "vie associative",
        "resume", "profil", "profile", "summary", "about me", "a propos",
        "objectif", "objective", "contact", "informations personnelles",
        "coordonnees",
    ],
}

_OFFER_EXTRA = {
    "experience": [
        "missions", "vos missions", "mission", "responsabilites",
        "vos responsabilites", "responsibilities", "key responsibilities",
        "description du poste", "job description",
        "what you will do", "your role", "taches", "vos taches", "activites", "vos activites", "principales activites",
        "missions principales",
        "experience requise", "experience demandee",
    ],
    "profile": [  # profil recherché : sera redistribué ligne par ligne
        "profil recherche", "profil", "votre profil", "profil du candidat",
        "requirements", "qualifications", "required qualifications",
        "prerequis", "requis", "ce que nous recherchons", "vous etes",
        "what we are looking for", "who you are", "your profile",
        "competences requises", "competences recherchees",
        "preferred qualifications", "nice to have", "un plus", "atouts",
    ],
    "other": [
        "a propos de nous", "about us", "l entreprise", "notre entreprise",
        "avantages", "benefits", "what we offer", "ce que nous offrons",
        "processus de recrutement", "remuneration",
        "l organisation", "organisation", "la structure", "presentation",
        "contexte", "le contexte", "notre equipe", "l equipe", "le poste",
        "conditions", "conditions de travail", "conditions d emploi",
        "nous offrons", "package", "type de contrat",
    ],
}


def _build_lookup(kind: str) -> dict[str, str]:
    table = {k: list(v) for k, v in _COMMON.items()}
    if kind == "offer":
        for w in ("profil", "profile", "summary", "resume", "objectif", "objective"):
            table["other"].remove(w)
        for k, v in _OFFER_EXTRA.items():
            table.setdefault(k, []).extend(v)
    return {phrase: sec for sec, phrases in table.items() for phrase in phrases}


_HEAD_KEYWORDS = {
    "projects": "experience", "projets": "experience", "experience": "experience",
    "experiences": "experience", "education": "education", "formation": "education",
    "skills": "skills", "competences": "skills", "languages": "languages",
    "langues": "languages",
}


def _heading_key(line: str, lookup: dict[str, str]):
    if len(line) > 60 or line.startswith("- "):
        return None
    n = _norm(line)
    if not n or len(n.split()) > 6:
        return None
    if n in lookup:
        return lookup[n]
    # titres composés en MAJUSCULES : "SKILLS & AWARDS", "STRATEGY & INNOVATION PROJECTS"
    if line.isupper() and not re.search(r"\d", line):
        for part in re.split(r"\band\b|\bet\b|,", n):
            if part.strip() in lookup:
                return lookup[part.strip()]
        for w in n.split():
            if w in _HEAD_KEYWORDS:
                return _HEAD_KEYWORDS[w]
    return None


# Classement ligne par ligne du "profil recherché" d'une offre
_LANGS = {
    "francais": "fr", "french": "fr", "anglais": "en", "english": "en",
    "arabe": "ar", "arabic": "ar", "espagnol": "es", "spanish": "es",
    "allemand": "de", "german": "de", "italien": "it", "italian": "it",
    "portugais": "pt", "portuguese": "pt", "chinois": "zh", "chinese": "zh",
    "mandarin": "zh", "russe": "ru", "russian": "ru", "neerlandais": "nl",
    "dutch": "nl", "japonais": "ja", "japanese": "ja", "turc": "tr",
    "turkish": "tr", "amazigh": "ber", "berbere": "ber",
}
_EDU_RE = re.compile(
    r"bac\s*\+?\s*\d|master|licence|bachelor|ing[eé]nieur|dipl[oô]me|degree|"
    r"phd|doctorat|msc|\bbts\b|\bdut\b|\bcap\b|\bbep\b|\bbac\b|baccalaur|"
    r"titre professionnel|\bcqp\b",
    re.I,
)
_EXP_RE = re.compile(r"\d+\s*(?:\+\s*)?(?:ans?|years?|yrs?)\b|exp[eé]rience", re.I)


def _route_profile_line(line: str) -> str:
    if _EDU_RE.search(line):
        return "education"
    if any(w in _LANGS for w in _norm(line).split()):
        return "languages"
    if _EXP_RE.search(line):
        return "experience"
    return "skills"


_INLINE_LANG = re.compile(r"^(languages?|langues?)\s*:", re.I)
_INLINE_OTHER = re.compile(
    r"^(awards?|distinctions?|certifications?|interests?|hobbies|loisirs)\s*:", re.I)
_LABEL = re.compile(r"^[\w &/+.\-]{2,30}\s*:")


def split_sections(text: str, kind: str = "cv") -> dict[str, str]:
    lookup = _build_lookup(kind)
    buckets: dict[str, list[str]] = {
        k: [] for k in SECTIONS + ["other", "header", "profile"]
    }
    current, inline = "header", None
    for line in text.split("\n"):
        st = line.strip()
        key = _heading_key(st, lookup)
        if key:
            current, inline = key, None
            continue
        if _INLINE_LANG.match(st):
            inline = "languages"
        elif _INLINE_OTHER.match(st):
            inline = "other"
        elif inline and _LABEL.match(st):
            inline = None
        buckets[inline or current].append(line)

    for line in buckets.pop("profile"):  # offers uniquement
        if line.strip():
            buckets[_route_profile_line(line)].append(line)

    return {k: "\n".join(v).strip() for k, v in buckets.items()}


# ----------------------------------------------------------------------------
# 4. PARSING LÉGER DES SECTIONS
# ----------------------------------------------------------------------------
_MONTH = (
    r"(?:jan|janv|f[eé]v|feb|mar|mars|avr|apr|mai|may|juin|jun|juil|jul|"
    r"ao[uû]|aug|sep|sept|oct|nov|d[eé]c|dec)[a-zéû\.]*"
)
_DATE = rf"(?:{_MONTH}\s+|\d{{1,2}}[/.]\s*)?(?<!\d)(?:19|20)\d{{2}}(?!\d)"
_PRESENT = r"pr[eé]sent|aujourd'hui|actuel|current|now|ce jour|en cours"
DATE_RANGE = re.compile(
    rf"(?P<s>{_DATE})(?:\s*[-–—]\s*|\s+(?:to|à|au|until|jusqu'à)\s+)"
    rf"(?P<e>{_DATE}|{_PRESENT})",
    re.I,
)
_MONTHS = {
    "jan": 1, "fev": 2, "feb": 2, "mar": 3, "avr": 4, "apr": 4, "mai": 5,
    "may": 5, "juin": 6, "jun": 6, "juil": 7, "jul": 7, "aou": 8, "aug": 8,
    "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _to_ym(token: str):
    n = _norm(token)
    if re.search(_PRESENT.replace("é", "e"), n):
        t = date.today()
        return t.year, t.month
    y = re.search(r"(?:19|20)\d{2}", n)
    if not y:
        return None
    month = None
    for w in n.replace(y.group(), "").split():
        if w[:4] in _MONTHS:
            month = _MONTHS[w[:4]]
        elif w[:3] in _MONTHS:
            month = _MONTHS[w[:3]]
        elif w.isdigit() and 1 <= int(w) <= 12:
            month = int(w)
    return int(y.group()), month


def _fmt(ym) -> str | None:
    if not ym:
        return None
    return f"{ym[0]}-{ym[1]:02d}" if ym[1] else str(ym[0])


_MONTH_SPAN = re.compile(
    rf"(?P<m1>{_MONTH})\s*[-–—]\s*(?P<m2>{_MONTH})\s+(?P<y>(?:19|20)\d{{2}})", re.I)


def _line_dates(line: str):
    """(start, end) en (année, mois). end=None pour une date seule. None si aucune date."""
    m = _MONTH_SPAN.search(line)  # "July–August 2026"
    if m:
        return (_to_ym(f"{m.group('m1')} {m.group('y')}"),
                _to_ym(f"{m.group('m2')} {m.group('y')}"))
    m = DATE_RANGE.search(line)
    if m:
        return _to_ym(m.group("s")), _to_ym(m.group("e"))
    m = re.search(_DATE, line, re.I)
    if m:
        return _to_ym(m.group()), None
    return None


def _is_date_line(l: str) -> bool:
    return not l.startswith("- ") and len(l) < 100 and _line_dates(l) is not None


def split_entries(text: str) -> list[dict]:
    """Découpe une section en entrées (postes, projets, diplômes)."""
    entries, cur = [], []
    for l in (l for l in text.split("\n") if l.strip()):
        prev = cur[-1] if cur else ""
        # règle B : un titre court sans point après un bloc de puces = nouvelle entrée
        if (cur and prev.endswith(".") and not l.startswith("- ") and len(l) < 80
                and not l.endswith(".") and any(x.startswith("- ") for x in cur)):
            entries.append(cur)
            cur = []
        # règle A : 2e ligne de date => nouvelle entrée (le titre précède souvent la date)
        elif _is_date_line(l) and any(_is_date_line(x) for x in cur):
            carry = []
            while (len(cur) > 1 and len(carry) < 2 and not cur[-1].startswith("- ")
                   and len(cur[-1]) < 80 and not cur[-1].endswith(".")
                   and not _is_date_line(cur[-1])):
                carry.insert(0, cur.pop())
            entries.append(cur)
            cur = carry
        cur.append(l)
    if cur:
        entries.append(cur)

    result = []
    for lines in entries:
        d = next((_line_dates(x) for x in lines if _is_date_line(x)), None)
        start, end = d if d else (None, None)
        result.append({"text": "\n".join(lines), "start": _fmt(start),
                       "end": _fmt(end), "_s": start, "_e": end})
    return result


def estimate_months_experience(entries: list[dict]) -> int:
    """Durée cumulée (chevauchements fusionnés). Inclut les projets : approximatif."""
    iv = []
    for e in entries:
        if e["_s"] and e["_e"]:
            s = e["_s"][0] * 12 + (e["_s"][1] or 1)
            f = e["_e"][0] * 12 + (e["_e"][1] or 12)
            if f >= s:
                iv.append((s, f))
    iv.sort()
    total, cur_s, cur_e = 0, None, None
    for s, f in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s + 1
            cur_s, cur_e = s, f
        else:
            cur_e = max(cur_e, f)
    if cur_e is not None:
        total += cur_e - cur_s + 1
    return total


def parse_skills(text: str) -> list[str]:
    items, seen = [], set()
    for line in text.split("\n"):
        line = line.removeprefix("- ").strip()
        if ":" in line and len(line.split(":", 1)[0].split()) <= 4:
            line = line.split(":", 1)[1]  # "Langages : Python, SQL" -> "Python, SQL"
        for p in re.split(r"[,;|•·]", line):
            p = p.strip(" .-")
            if 1 < len(p) <= 40 and p.lower() not in seen:
                seen.add(p.lower())
                items.append(p)
    return items


_LEVEL = re.compile(
    r"\b(native|natif|maternelle|bilingue|bilingual|courant|fluent|professionnel|"
    r"professional|avance|advanced|intermediaire|intermediate|notions|basic|"
    r"debutant|beginner|scolaire|[abc][12])\b"
)


def parse_languages(text: str) -> list[dict]:
    out, seen = [], set()
    for chunk in re.split(r"[\n,;|/]", text):
        n = _norm(chunk)
        lvl = _LEVEL.search(n)
        for w in n.split():
            if w in _LANGS and _LANGS[w] not in seen:
                seen.add(_LANGS[w])
                out.append({"lang": _LANGS[w], "level": lvl.group(1) if lvl else None})
    return out


# ----------------------------------------------------------------------------
# 5. ASSEMBLAGE
# ----------------------------------------------------------------------------
_TITLE = re.compile(
    r"^(?:intitul[eé](?: du poste)?|poste|titre|job title|title)\s*:\s*(.+)$",
    re.I | re.M)
_YEARS = re.compile(r"(\d+)\s*\+?\s*(?:ans?|years?|yrs?)\b", re.I)


def _offer_title(header: str):
    m = _TITLE.search(header)
    if m:
        return m.group(1).strip()
    return next((l.strip() for l in header.split("\n") if l.strip()), None)


def _min_years(text: str):
    vals = [int(m.group(1)) for m in _YEARS.finditer(text) if int(m.group(1)) <= 30]
    return min(vals) if vals else None


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?:\+|00)?\d[\d .\-()]{7,}\d")


def build_document(text: str, kind: str = "cv", meta: dict | None = None) -> dict:
    sections = split_sections(text, kind)
    header = sections.pop("header")

    exp_entries = split_entries(sections["experience"])
    edu_entries = split_entries(sections["education"])
    months = estimate_months_experience(exp_entries)
    for e in exp_entries + edu_entries:
        e.pop("_s"), e.pop("_e")

    found = [k for k in SECTIONS if sections[k]]
    expected = SECTIONS if kind == "cv" else ["experience", "skills"]
    confidence = 0.0 if len(text) < 200 else (
        sum(1 for k in expected if sections[k]) / len(expected))

    doc = {
        "kind": kind,
        "raw_text": text,
        # texte par section : c'est ce que tu donnes à TF-IDF / aux embeddings
        "sections": {k: sections[k] for k in SECTIONS},
        "parsed": {
            "experience": exp_entries,
            "education": edu_entries,
            "skills": parse_skills(sections["skills"]),
            "languages": parse_languages(sections["languages"]),
        },
        "other": sections["other"],
        "meta": {
            **(meta or {}),
            "sections_found": found,
            "parse_confidence": round(confidence, 2),
            "experience_months_estimate": months,
        },
    }
    doc["header"] = header  # nom, titre, résumé éventuel
    if kind == "cv":  # identité : extraite mais à EXCLURE du scoring
        em, ph = _EMAIL.search(header), _PHONE.search(header)
        doc["contact"] = {"email": em.group() if em else None,
                          "phone": ph.group().strip() if ph else None}
    else:  # offre : titre du poste + exigences "dures" repérables par règle
        doc["title"] = _offer_title(header)
        req_text = "\n".join(sections[k] for k in ("experience", "education", "skills"))
        doc["meta"]["min_years_experience"] = _min_years(req_text)
    return doc


def process(path: str, kind: str = "cv") -> dict:
    p = Path(path)
    if p.suffix.lower() == ".txt":
        text, meta = p.read_text(encoding="utf-8"), {"n_pages": 1, "ocr_used": False}
        text = clean_pages([text])
    else:
        pages, meta = extract_pages(path)
        text = clean_pages(pages)
    return build_document(text, kind, meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--kind", choices=["cv", "offer"], default="cv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    result = process(args.path, args.kind)
    dump = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(dump, encoding="utf-8")
        print(f"OK -> {args.out} | sections: {result['meta']['sections_found']} "
              f"| confidence: {result['meta']['parse_confidence']}")
    else:
        print(dump)