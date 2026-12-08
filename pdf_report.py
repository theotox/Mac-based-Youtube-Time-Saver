"""
pdf_report.py
=============
Generate a PDF evaluation report for a finished session (GET /report/<id>.pdf).

Renders the video title, source URL, processing time, the clickbait verdict
(with value rating), the extensive summary, and the full follow-up chat
history. Uses ReportLab with a Unicode-capable TTF (DejaVu / Liberation / Noto /
Arial Unicode) so Greek and other non-Latin replies render correctly; falls
back to Helvetica when no TTF is found — in that case ``FONT`` stays
``"Helvetica"``, which app.py surfaces as a startup warning.
"""
import glob
import io
import os
import re
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
)
from xml.sax.saxutils import escape

# ---------------------------------------------------------------------------
# Font selection.
# ---------------------------------------------------------------------------
_FONT_DIRS = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"),
    # macOS system font locations (Apple Silicon).
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
    "/Library/Fonts",
    "/Library/Frameworks",
    # Linux / Homebrew locations.
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "/opt/homebrew/share/fonts",
    os.path.expanduser("~/.fonts"),
    os.path.expanduser("~/.local/share/fonts"),
]

# (family_name, regular_file, bold_file) — tried in order.
_TTF_FAMILIES = [
    ("DejaVuSans", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"),
    ("LiberationSans", "LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"),
    ("NotoSans", "NotoSans-Regular.ttf", "NotoSans-Bold.ttf"),
    ("Arial Unicode", "Arial Unicode.ttf", "Arial Unicode.ttf"),
]

FONT = "Helvetica"
FONT_BOLD = "Helvetica-Bold"


def _find_font(filename):
    env_dir = os.environ.get("PDF_FONT_DIR")
    dirs = ([env_dir] if env_dir else []) + _FONT_DIRS
    for base in dirs:
        if not base:
            continue
        for path in glob.glob(os.path.join(base, "**", filename), recursive=True):
            return path
    return None


def _setup_fonts():
    """Register a Unicode TTF if one is available, else keep Helvetica."""
    global FONT, FONT_BOLD

    # Explicit overrides (useful for CI or when fonts live somewhere unusual).
    env_regular = os.environ.get("PDF_FONT_REGULAR")
    env_bold = os.environ.get("PDF_FONT_BOLD")
    if env_regular and os.path.isfile(env_regular):
        pdfmetrics.registerFont(TTFont("ReportFont", env_regular))
        bold_path = env_bold if env_bold and os.path.isfile(env_bold) else env_regular
        pdfmetrics.registerFont(TTFont("ReportFont-Bold", bold_path))
        registerFontFamily(
            "ReportFont", normal="ReportFont", bold="ReportFont-Bold",
            italic="ReportFont", boldItalic="ReportFont-Bold",
        )
        FONT, FONT_BOLD = "ReportFont", "ReportFont-Bold"
        return

    for family, regular_file, bold_file in _TTF_FAMILIES:
        regular = _find_font(regular_file)
        if not regular:
            continue
        bold = _find_font(bold_file) or regular
        try:
            pdfmetrics.registerFont(TTFont(family, regular))
            pdfmetrics.registerFont(TTFont(family + "-Bold", bold))
            registerFontFamily(
                family, normal=family, bold=family + "-Bold",
                italic=family, boldItalic=family + "-Bold",
            )
        except Exception:
            continue
        FONT, FONT_BOLD = family, family + "-Bold"
        return


_setup_fonts()


def _styles():
    base = ParagraphStyle(
        "body", fontName=FONT, fontSize=10.5, leading=15,
        textColor=colors.HexColor("#202124"),
    )
    return {
        "title": ParagraphStyle(
            "title", parent=base, fontName=FONT_BOLD, fontSize=20, leading=25,
            spaceAfter=6,
        ),
        "meta": ParagraphStyle(
            "meta", parent=base, fontSize=9.5, leading=14,
            textColor=colors.HexColor("#5f6368"), wordWrap="CJK",
        ),
        "h2": ParagraphStyle(
            "h2", parent=base, fontName=FONT_BOLD, fontSize=13, leading=17,
            spaceBefore=14, spaceAfter=6,
        ),
        "body": base,
        "role": ParagraphStyle(
            "role", parent=base, fontName=FONT_BOLD, fontSize=10.5,
            spaceBefore=8, spaceAfter=2,
        ),
        "empty": ParagraphStyle(
            "empty", parent=base, textColor=colors.HexColor("#5f6368"),
        ),
    }


def _inline(text):
    """Escape and convert a small markdown subset to ReportLab markup."""
    text = escape(text)
    text = text.replace("```", "")
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__([^_]+)__", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
    return text


def _block_paragraphs(text, style, bullet_char="\u2022"):
    out = []
    for block in re.split(r"\n\s*\n", (text or "").strip()):
        block = block.strip()
        if not block:
            continue
        lines = []
        for line in block.splitlines():
            line = _inline(line.strip())
            line = re.sub(r"^[-*]\s+", bullet_char + " ", line)
            lines.append(line)
        out.append(Paragraph("<br/>".join(lines), style))
        out.append(Spacer(1, 4))
    return out


def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(FONT, 8)
    canvas.setFillColor(colors.HexColor("#888888"))
    canvas.drawString(18 * mm, 10 * mm, "YouTube Evaluator & Summarizer")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def build_report_pdf(session):
    """Build the report for a session dict and return the PDF as bytes."""
    styles = _styles()
    buf = io.BytesIO()

    title = str(session.get("title") or "Untitled video")
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=title,
        author="YouTube Evaluator & Summarizer",
        subject="Video evaluation report",
    )

    story = [Paragraph(escape(title), styles["title"])]

    url = str(session.get("url") or "")
    if url:
        story.append(Paragraph(
            f'Source: <link href="{escape(url, {chr(34): "&quot;"})}" color="#1a73e8">'
            f"{escape(url)}</link>",
            styles["meta"],
        ))

    language = session.get("language")
    if language:
        story.append(Paragraph(f"Language: {escape(str(language))}", styles["meta"]))

    total_time = session.get("total_time")
    meta_bits = []
    if isinstance(total_time, (int, float)) and total_time > 0:
        meta_bits.append(f"Processing time: {int(total_time)}s")
    else:
        meta_bits.append("Processing time: n/a")
    # On-demand detailed-summary duration, if the viewer generated one.
    deep_time = session.get("deep_time")
    if isinstance(deep_time, (int, float)) and deep_time > 0:
        meta_bits.append(f"Detailed summary: {int(deep_time)}s")
    meta_bits.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    story.append(Paragraph(" &nbsp;|&nbsp; ".join(meta_bits), styles["meta"]))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#dadce0")))

    story.append(Paragraph("Clickbait Verdict", styles["h2"]))
    rating = session.get("rating")
    rating_text = (
        f"Value rating: <b>{escape(str(rating))}/10</b>"
        if rating not in (None, "") else "Value rating: n/a"
    )
    story.append(Paragraph(rating_text, styles["body"]))
    story.append(Spacer(1, 4))
    story.extend(_block_paragraphs(session.get("judgment") or "", styles["body"]))

    story.append(Paragraph("Summary", styles["h2"]))
    summary_flow = _block_paragraphs(session.get("summary") or "", styles["body"])
    story.extend(summary_flow or [Paragraph("No summary available.", styles["empty"])])

    # On-demand long-form "detailed summary": only present if the viewer generated
    # one (the /extend endpoint stores session["deep_summary"]).
    deep_summary_text = session.get("deep_summary")
    if deep_summary_text:
        story.append(Paragraph("Detailed Summary", styles["h2"]))
        story.extend(_block_paragraphs(deep_summary_text, styles["body"]))

    story.append(Paragraph("Chat", styles["h2"]))
    messages = session.get("messages") or []
    if not messages:
        story.append(Paragraph("No chat messages for this video.", styles["empty"]))
    else:
        for msg in messages:
            role = "You" if msg.get("role") == "user" else "Assistant"
            story.append(Paragraph(role, styles["role"]))
            story.extend(_block_paragraphs(msg.get("content") or "", styles["body"]))

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()
