"""Builds portfolio/resume.docx — one-page ATS-friendly resume for Mohamed Benbrahim."""
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.opc.constants import RELATIONSHIP_TYPE as RT

OUT = r"C:\Users\medbe\Stock-agent\portfolio\resume.docx"
CONTENT_WIDTH = Inches(7.4)
LINK_COLOR = "1F4E79"  # dark blue, professional


def add_hyperlink(paragraph, text, url, size=9.5, bold=False):
    part = paragraph.part
    r_id = part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), "Arial")
    rFonts.set(qn("w:hAnsi"), "Arial")
    rPr.append(rFonts)
    if bold:
        b = OxmlElement("w:b")
        rPr.append(b)
    color = OxmlElement("w:color")
    color.set(qn("w:val"), LINK_COLOR)
    rPr.append(color)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    rPr.append(sz)
    run.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def add_bottom_border(paragraph):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), "404040")
    pBdr.append(bottom)
    # insert in schema-valid position within pPr
    pPr.insert_element_before(
        pBdr, "w:shd", "w:tabs", "w:spacing", "w:ind", "w:jc", "w:rPr"
    )


doc = Document()

# python-docx's default template ships w:zoom without the required percent attr
zoom = doc.settings.element.find(qn("w:zoom"))
if zoom is not None and zoom.get(qn("w:percent")) is None:
    zoom.set(qn("w:percent"), "100")

# Normal style: Arial 10, compact
normal = doc.styles["Normal"]
normal.font.name = "Arial"
normal.font.size = Pt(10)
normal.paragraph_format.space_before = Pt(0)
normal.paragraph_format.space_after = Pt(0)
normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE

# US Letter, tight margins
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.top_margin = Inches(0.45)
section.bottom_margin = Inches(0.4)
section.left_margin = Inches(0.55)
section.right_margin = Inches(0.55)


def para(space_after=2, space_before=0, align=None):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(space_before)
    if align:
        p.alignment = align
    return p


def run(p, text, bold=False, italic=False, size=10):
    r = p.add_run(text)
    r.font.name = "Arial"
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    return r


def sep(p, size=9.5):
    r = run(p, "  |  ", size=size)
    r.font.color.rgb = RGBColor(0x80, 0x80, 0x80)


def section_header(text):
    p = para(space_after=1.5, space_before=5)
    run(p, text.upper(), bold=True, size=10.5)
    add_bottom_border(p)
    return p


def title_line(left_bold, left_rest=None, right=None, right_bold=True, space_before=3):
    p = para(space_after=1, space_before=space_before)
    run(p, left_bold, bold=True, size=10)
    if left_rest:
        run(p, left_rest, size=10)
    if right is not None:
        p.paragraph_format.tab_stops.add_tab_stop(CONTENT_WIDTH, WD_TAB_ALIGNMENT.RIGHT)
        run(p, "\t", size=10)
        run(p, right, bold=right_bold, size=10)
    return p


def bullet(text, space_after=0.5):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.first_line_indent = Inches(-0.15)
    run(p, text, size=10)
    return p


def label_line(label, items, space_after=1):
    p = para(space_after=space_after)
    run(p, label + ": ", bold=True, size=10)
    run(p, items, size=10)
    return p


# ---------------- Header ----------------
p = para(space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
run(p, "MOHAMED BENBRAHIM", bold=True, size=17)

p = para(space_after=1, align=WD_ALIGN_PARAGRAPH.CENTER)
run(p, "Moline, IL", size=9.5)
sep(p)
add_hyperlink(p, "medbenbrahim2006@gmail.com", "mailto:medbenbrahim2006@gmail.com")
sep(p)
add_hyperlink(p, "mohamedbenbrahim23.github.io", "https://mohamedbenbrahim23.github.io")

p = para(space_after=0, align=WD_ALIGN_PARAGRAPH.CENTER)
add_hyperlink(p, "linkedin.com/in/mohamed-benbrahim-36194b329", "https://www.linkedin.com/in/mohamed-benbrahim-36194b329/")
sep(p)
add_hyperlink(p, "github.com/MohamedBenbrahim23", "https://github.com/MohamedBenbrahim23")

# ---------------- Education ----------------
section_header("Education")
title_line("Augustana College", " — Rock Island, IL", right="Expected May 2027", space_before=0)
p = para(space_after=1)
run(p, "Bachelor of Arts in Finance and Data Science", size=10)
run(p, "  |  GPA: 3.67", size=10)
p = para(space_after=0)
run(p, "Relevant Coursework: ", bold=True, size=10)
run(p, "Machine Learning/Data Mining, Regression Analysis, Database Systems, Business Statistics, Financial Management, Business Communication, Organizational Behavior", size=10)

# ---------------- Technical Skills ----------------
section_header("Technical Skills")
label_line("Programming", "Python, SQL, R, Java")
label_line("AI/Data", "OpenAI API, RAG, tool calling, embeddings, pandas, NumPy, scikit-learn, data cleaning, feature engineering")
label_line("Visualization & Apps", "Streamlit, Plotly, Tableau, Matplotlib, Git, GitHub")
label_line("Finance & Analytics", "Financial analysis, equity research, regression modeling, market research, business analytics, risk analysis", space_after=0)

# ---------------- Projects ----------------
section_header("Projects")

p = title_line("FinSight AI — Equity Research Copilot", space_before=0)
p.paragraph_format.tab_stops.add_tab_stop(CONTENT_WIDTH, WD_TAB_ALIGNMENT.RIGHT)
run(p, "\t", size=10)
add_hyperlink(p, "Live: finsight-ai-equity-research-copilot-2.streamlit.app", "https://finsight-ai-equity-research-copilot-2.streamlit.app/", size=9)
p = para(space_after=1)
run(p, "Python, Streamlit, OpenAI API, RAG, SEC filings, yfinance, NewsAPI, Plotly", italic=True, size=9.5)
bullet("Built and publicly deployed an AI equity research copilot that generates analyst-style research briefs from live market data, financial metrics, and recent news for U.S.-listed stocks.")
bullet("Engineered a RAG pipeline over SEC 10-K filings with targeted Item 1A risk-factor retrieval, producing source-grounded risk analysis with cited filing snippets and reliability checks.")
bullet("Implemented OpenAI tool calling to orchestrate market data, financial indicators, analyst sentiment, and news retrieval into structured research reports.")
bullet("Designed an interactive dashboard with price charts, metric cards, bull/bear cases, and report export.")

p = title_line("AI Networking CRM")
run(p, "  |  ", size=10)
run(p, "Python, Streamlit, SQLite, OpenAI API, pandas", italic=True, size=9.5)
bullet("Developed a CRM for students and early-career professionals to track networking contacts, outreach history, and follow-ups — built around a real student recruiting pain point.")
bullet("Integrated AI-generated personalized outreach messages with automated message quality scoring.")
bullet("Built a SQLite data layer for contacts, message history, follow-up reminders, and CSV import/export.")

p = title_line("VIN Vehicle Lookup App", " — Sanlam Maroc internship project")
run(p, "  |  ", size=10)
run(p, "Python, Streamlit, pandas, fuzzy matching", italic=True, size=9.5)
bullet("Built a Streamlit vehicle identification tool for insurance workflows supporting lookup by VIN, brand, model, and year, with manual search, batch CSV upload, and missing-data logging.")
bullet("Implemented fuzzy matching with fallback logic to identify vehicles lacking exact matches.")

p = title_line("Airbnb Price Prediction")
run(p, "  |  ", size=10)
run(p, "Python, pandas, scikit-learn", italic=True, size=9.5)
bullet("Engineered pricing features from property type, neighborhood, downtown distance, and amenities.")
bullet("Compared linear regression and random forest models using R-squared; communicated pricing drivers, model limitations, and business insights.")

# ---------------- Experience ----------------
section_header("Experience")
title_line("Sanlam Maroc", " — Casablanca, Morocco", right="Summer 2025", space_before=0)
p = para(space_after=1)
run(p, "Data & Business Analytics Intern", italic=True, size=10)
bullet("Developed a VIN-based vehicle lookup application to support insurance workflows for vehicle identification and data matching.")
bullet("Cleaned and standardized vehicle reference data, resolving missing values and inconsistent labels.")
bullet("Built matching logic across brand, model, year, and VIN patterns and presented the working application.")

# ---------------- Leadership & Activities ----------------
section_header("Leadership & Activities")
title_line("Track & Field Team Captain", " — Augustana College", space_before=0)
bullet("Selected as team captain after demonstrating discipline, consistency, and leadership as a varsity sprinter; balance athletics with a Finance and Data Science double major.")
title_line("Data Analytics Club", " — Augustana College", space_before=3)
bullet("Collaborate on hands-on analytics projects applying data tools to practical business problems.")

# ---------------- Additional Information ----------------
section_header("Additional Information")
label_line("Languages", "Arabic, French, English")
label_line("Work Authorization", "STEM OPT eligible — 3 years of U.S. work authorization (Data Science degree)")
label_line("Interests", "AI engineering, financial technology, equity research, data analytics, business automation", space_after=0)

doc.save(OUT)
print("Saved:", OUT)
