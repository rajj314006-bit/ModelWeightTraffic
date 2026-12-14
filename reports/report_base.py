"""Small typesetting helpers for the research paper."""

import re
from html import escape
from pathlib import Path

from refs import refs
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "build"
W, H = A4
L = 43
R = W - L
U = R - L
FONT = Path("/usr/share/fonts/truetype")
for face, path in {
    "Body": "open-sans/OpenSans-Regular.ttf",
    "Strong": "open-sans/OpenSans-Semibold.ttf",
    "Bold": "open-sans/OpenSans-Bold.ttf",
    "It": "open-sans/OpenSans-Italic.ttf",
    "StrongIt": "open-sans/OpenSans-SemiboldItalic.ttf",
    "Display": "noto/NotoSerif-Regular.ttf",
    "Demi": "noto/NotoSerif-Bold.ttf",
    "Code": "dejavu/DejaVuSansMono.ttf",
    "Math": "dejavu/DejaVuSans.ttf",
    "CodeB": "dejavu/DejaVuSansMono-Bold.ttf",
}.items():
    fm.registerFont(TTFont(face, str(FONT / path)))
fm.registerFontFamily("Body", normal="Body", bold="Bold", italic="It", boldItalic="StrongIt")
fm.registerFontFamily(
    "Strong", normal="Strong", bold="Bold", italic="StrongIt", boldItalic="StrongIt"
)
ink = "#112D35"
body = "#213D43"
sub = "#435F66"
mute = "#536B70"
line = "#CDDBD8"
fog = "#F2F6F5"
teal = "#00685D"
mid = "#098D7C"
light = "#E6F4F0"
rust = "#A13E16"
warm = "#FBEEE2"
blue = "#42578E"
white = "#FFFFFF"
dark = "#10383B"
paper = "#FFFFFF"
slate = "#DCE8E6"


def fwidth(t, font="Body", size=10):
    return fm.stringWidth(str(t), font, size)


def alpha(a, b, r):
    aa = HexColor(a)
    bb = HexColor(b)
    return "#" + "".join(
        "%02X" % round(255 * (x * (1 - r) + y * r)) for x, y in zip(aa.rgb(), bb.rgb(), strict=True)
    )


def pct(p, d=1):
    return f"{100 * p:.{d}f}%"


def cos(z):
    return f"{z:.3f}".replace("-0.000", "0.000")


def linktext(k):
    ref = refs[int(k) - 1]
    return f'<a href="{escape(ref.url)}" color="{teal}"><b>[{int(k)}]</b></a>'


class Paper:
    def __init__(self, path, planned_pages):
        self.path = path
        self.c = canvas.Canvas(str(path), pagesize=A4, pageCompression=1, invariant=1)
        self.c.setTitle("What network traffic reveals about model weights")
        self.c.setAuthor("Traffic Weight Lab")
        self.c.setSubject(
            "Evidence for identity, reconstruction and behavior with Theta-3B and SmolLM3-3B"
        )
        self.c.setCreator("Traffic Weight Lab · ChatGPT and ReportLab")
        self.n = 0
        self.total = planned_pages
        self.warn = []
        self.links = 0

    def start(self, section, title, deck=None, size=25):
        self.n += 1
        self.c.bookmarkPage(f"p{self.n}")
        self.c.addOutlineEntry(title or "Summary", f"p{self.n}", 0, False)
        self.rect(0, 0, W, H, paper)
        self.mark(L, 22)
        self.txt(L + 24, 34, "WEIGHTS  /  TRAFFIC", 8.4, "Bold", teal)
        self.txt(R, 34, section.upper(), 8.2, "Strong", sub, "right")
        self.rule(L, 47, R, 47, line, 0.7)
        if title:
            if fwidth(title, "Display", size) > U:
                size = min(size, U / fwidth(title, "Display", 1))
                if size < 21:
                    self.warn.append(("title", self.n, round(size, 1)))
            self.txt(L, 86, title, size, "Display", ink)
        y = 102
        if deck:
            y = self.p(y, deck, sz=11.3, lead=16.5, col=sub)
        return y + 16

    def end(self, y=None):
        self.rule(L, H - 46, R, H - 46, line, 0.7)
        if self.n > 1:
            self.txt(L, H - 27, "Contents", 8.3, "Strong", teal)
            self.anchor(L, H - 39, 50, 17, 2)
            self.txt(L + 53, H - 27, "Sources", 8.3, "Strong", teal)
            self.anchor(L + 53, H - 39, 48, 17, self.total - 3)
        else:
            self.txt(L, H - 27, "DECEMBER 2026     /     LOCAL RESEARCH STUDY", 8.0, "Strong", sub)
        self.txt(R, H - 27, f"{self.n:02d}    /    {self.total:02d}", 8.7, "Code", sub, "right")
        if y is not None and y > H - 57:
            self.warn.append(("height", self.n, round(y, 1), round(y - H + 57, 1)))
        print(
            "page", self.n, "end", round(y or 0, 1), "gap", round(H - 57 - (y or 0), 1), flush=True
        )
        self.c.showPage()

    def save(self):
        if self.n != self.total:
            raise ValueError("page count")
        self.c.save()
        print("Wrote", self.path, "links", self.links, "warnings", len(self.warn))
        if self.warn:
            print(*self.warn, sep="\n")

    def mark(self, x, y):
        self.rect(x, y + 2, 4, 10, teal)
        self.rect(x + 6, y, 4, 14, mid)
        self.rect(x + 12, y + 4, 4, 6, rust)

    def rect(self, x, t, w, h, color):
        c = self.c
        c.setFillColor(HexColor(color))
        c.rect(x, H - t - h, w, h, fill=1, stroke=0)

    def rule(self, x, t, x2, t2, color=line, width=0.65, dash=None):
        c = self.c
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        if dash:
            c.setDash(dash)
        c.line(x, H - t, x2, H - t2)
        if dash:
            c.setDash([])

    def dot(self, x, y, r=2.6, fill=teal):
        self.c.setFillColor(HexColor(fill))
        self.c.circle(x, H - y, r, stroke=0, fill=1)

    def arrow(self, x, y, x2, y2, col=teal, width=1.15):
        import math

        a = math.atan2(y2 - y, x2 - x)
        self.rule(x, y, x2, y2, col, width)
        for d in [-0.50, 0.50]:
            self.rule(x2, y2, x2 - 5 * math.cos(a + d), y2 - 5 * math.sin(a + d), col, width)

    def txt(self, x, y, s, sz=10, font="Body", col=body, align="left", limit=None):
        s = str(s)
        w = fwidth(s, font, sz)
        start = x - ({"left": 0, "right": 1, "center": 0.5}[align]) * w
        if start < 7 or start + w > W - 7 or (limit and w > limit + 0.05):
            self.warn.append(
                ("width", self.n, round(y, 1), s[:45], round(w, 1), round(limit or 0, 1))
            )
        self.c.setFont(font, sz)
        self.c.setFillColor(HexColor(col))
        self.c.drawString(start, H - y, s)
        return start + w

    def anchor(self, x, t, w, h, page):
        self.c.linkRect("", f"p{page}", (x, H - t - h, x + w, H - t), relative=0, thickness=0)

    def url(self, x, t, w, h, u):
        self.c.linkURL(u, (x, H - t - h, x + w, H - t), relative=0, thickness=0)
        self.links += 1

    def para(self, text, wd, sz=10.3, lead=15.4, col=body, font="Body", alignment=TA_LEFT):
        text = re.sub(r"\[(\d+)\]", lambda match: linktext(match.group(1)), text)
        style = ParagraphStyle(
            "Text",
            fontName=font,
            fontSize=sz,
            leading=lead,
            textColor=HexColor(col),
            spaceBefore=0,
            spaceAfter=0,
            alignment=alignment,
            splitLongWords=True,
            allowWidows=1,
            allowOrphans=1,
        )
        para = Paragraph(text, style)
        _, h = para.wrap(wd, 1000)
        return para, h

    def p(self, t, text, x=L, wd=U, sz=10.3, lead=15.4, col=body, font="Body"):
        p, h = self.para(text, wd, sz, lead, col, font)
        p.drawOn(self.c, x, H - t - h)
        return t + h

    def sec(self, t, s, num=None):
        x = L
        if num:
            self.txt(L, t + 12, str(num), 9.8, "CodeB", teal)
            x += 26
        self.txt(x, t + 12, s, 13, "Bold", ink, limit=R - x)
        return t + 20

    def label(self, t, s, x=L, col=teal):
        self.txt(x, t + 9, s.upper(), 8.4, "Bold", col)
        return t + 15

    def caption(self, t, s, wd=U, x=L):
        return self.p(t, s, x, wd, sz=8.85, lead=12.7, col=sub)

    def call(self, t, title, s, warning=False, sz=10, lead=14.6):
        col = rust if warning else teal
        block, h = self.para(s, U - 28, sz, lead, body)
        self.rect(L, t, U, h + 39, warm if warning else light)
        self.rect(L, t, 2.7, h + 39, col)
        self.txt(L + 13, t + 18, title, 10.3, "Bold", col, limit=U - 26)
        block.drawOn(self.c, L + 13, H - t - 26 - h)
        return t + h + 39

    def row(self, t, title, s, wd=141, sz=10, lead=14.7):
        self.rule(L, t, R, t)
        pl, hl = self.para(title, wd - 14, sz + 0.05, lead, teal, "Strong")
        pr, hr = self.para(s, U - wd, sz, lead, body)
        pl.drawOn(self.c, L, H - t - hl - 8)
        pr.drawOn(self.c, L + wd, H - t - hr - 8)
        return t + max(hr, hl) + 16

    def table(
        self,
        t,
        labels,
        values,
        widths,
        *,
        left=(0,),
        sz=9.3,
        lh=13.4,
        gap=5.2,
        accent=(),
        em=(),
        hs=8.5,
    ):
        widths = [v / sum(widths) * U for v in widths]
        for i, arr in enumerate([labels] + list(values)):
            x = L
            cells = []
            most = 0
            head = i == 0
            idx = i - 1
            for j, (a, w) in enumerate(zip(arr, widths, strict=True)):
                f = "Bold" if head else ("Strong" if j == 0 or idx in em else "Body")
                col = white if head else (teal if idx in accent else ink if j == 0 else body)
                if isinstance(a, tuple):
                    a, col = a
                align = TA_LEFT if j in left else TA_RIGHT
                part, h = self.para(
                    str(a), w - 13.5, hs if head else sz, (hs + 3 if head else lh), col, f, align
                )
                cells.append((part, h, x))
                most = max(h, most)
                x += w
                if not head and h > lh * 1.1 and j not in left:
                    self.warn.append(("cell", self.n, str(a)[:36], round(w, 1)))
            height = most + gap * 2
            self.rect(
                L,
                t,
                U,
                height,
                dark if head else light if idx in accent else fog if i % 2 == 0 else paper,
            )
            for para, h, x in cells:
                para.drawOn(self.c, x + 6.75, H - t - height * 0.5 - h * 0.5 + 0.45)
            t += height
        self.rule(L, t, R, t, line, 0.65)
        return t

    def block(self, t, lines, sz=9.6, math=False):
        font = "Math" if math else "Code"
        lead = sz + 6
        self.rect(L, t, U, len(lines) * lead + 16, fog)
        for i, s in enumerate(lines):
            self.txt(L + 11, t + 8 + sz + i * lead, s, sz, font, ink, limit=U - 21)
        return t + len(lines) * lead + 16

    def two(self, t, a, b, gap=23, sz=9.9, lead=14.7):
        wd = (U - gap) / 2
        ends = []
        for i, (title, desc) in enumerate([a, b]):
            x = L + i * (wd + gap)
            self.txt(x, t + 11, title, 11.2, "Bold", ink, limit=wd)
            ends.append(self.p(t + 18, desc, x, wd, sz, lead))
        return max(ends)
