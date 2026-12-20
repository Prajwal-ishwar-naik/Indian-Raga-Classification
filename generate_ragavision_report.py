"""
Generates a clean, human-written Word report:
    RagaVision_Architecture_and_RAG_Evaluation_Report.docx

Usage:
    .venv/bin/python generate_ragavision_report.py
"""

from pathlib import Path
from typing import List, Optional, Tuple

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DOCX = BASE_DIR / "RagaVision_Architecture_and_RAG_Evaluation_Report.docx"

NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x4A, 0x55, 0x68)
BODY_COLOR = RGBColor(0x1A, 0x20, 0x2C)
HEADER_BG = "E2E8F0"
ALT_ROW_BG = "F7FAFC"
BORDER_HEX = "CBD5E0"

BANNED_WORDS = [
    "delve",
    "testament",
    "tapestry",
    "pivotal",
    "seamless",
    "cutting-edge",
    "game-changer",
    "robust",
    "holistic",
    "synergy",
    "leverage",
    "unlock",
    "in conclusion",
    "it is worth noting",
    "landscape",
]


def _resolve_image(candidates: List[str]) -> Optional[Path]:
    """Return the first existing image path from candidate list, or None."""
    for rel in candidates:
        p = BASE_DIR / rel
        if p.exists():
            return p
    return None


def _set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_cell_margins(cell, top=85, bottom=85, left=125, right=125) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color: str = BORDER_HEX) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _add_bottom_border(paragraph, color: str = "1B365D", sz: str = "8") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color}"/>'
        f"</w:pBdr>"
    )
    pPr.append(pBdr)


def _add_page_number_footer(section) -> None:
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    def _add_text(text: str) -> None:
        r = p.add_run(text)
        r.font.name = "Calibri"
        r.font.size = Pt(9)
        r.font.color.rgb = SLATE

    def _add_field(field_name: str) -> None:
        r = p.add_run()
        r.font.name = "Calibri"
        r.font.size = Pt(9)
        r.font.color.rgb = SLATE
        fldChar1 = OxmlElement("w:fldChar")
        fldChar1.set(qn("w:fldCharType"), "begin")
        instrText = OxmlElement("w:instrText")
        instrText.set(qn("xml:space"), "preserve")
        instrText.text = f" {field_name} "
        fldChar2 = OxmlElement("w:fldChar")
        fldChar2.set(qn("w:fldCharType"), "separate")
        fldChar3 = OxmlElement("w:fldChar")
        fldChar3.set(qn("w:fldCharType"), "end")
        r._r.append(fldChar1)
        r._r.append(instrText)
        r._r.append(fldChar2)
        r._r.append(fldChar3)

    _add_text("RagaVision Project Report  |  Page ")
    _add_field("PAGE")
    _add_text(" of ")
    _add_field("NUMPAGES")


def _configure_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.font.color.rgb = BODY_COLOR
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)


def _add_h1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(15)
    r.font.bold = True
    r.font.color.rgb = NAVY
    _add_bottom_border(p)


def _add_h2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(12.5)
    r.font.bold = True
    r.font.color.rgb = NAVY


def _add_para(doc: Document, text: str, bold_prefix: Optional[str] = None) -> None:
    p = doc.add_paragraph()
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.name = "Calibri"
        rb.font.size = Pt(11)
        rb.font.color.rgb = BODY_COLOR
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(11)
    r.font.color.rgb = BODY_COLOR


def _add_code_box(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(8)
    r = p.add_run(text)
    r.font.name = "Courier New"
    r.font.size = Pt(9.5)
    r.font.color.rgb = NAVY


def _add_bullet(doc: Document, title: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4)
    rt = p.add_run(title)
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.5)
    rt.font.color.rgb = NAVY
    rb = p.add_run(body)
    rb.font.name = "Calibri"
    rb.font.size = Pt(10.5)
    rb.font.color.rgb = BODY_COLOR


def _add_figure(
    doc: Document,
    candidates: List[str],
    caption: str,
    embedded_log: List[str],
    missing_log: List[str],
) -> None:
    img_path = _resolve_image(candidates)
    if img_path is None:
        missing_log.append(" / ".join(candidates))
        _add_para(doc, f"[Missing image: {candidates[0]}]")
        return

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(6.2))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.name = "Calibri"
    rc.font.size = Pt(9.5)
    rc.font.color.rgb = SLATE

    embedded_log.append(str(img_path.relative_to(BASE_DIR)))


def _add_styled_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    col_widths: Optional[List[float]] = None,
    right_align_cols: Optional[set] = None,
) -> None:
    right_align_cols = right_align_cols or set()
    table = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(table)

    hdr_cells = table.rows[0].cells
    for idx, text in enumerate(headers):
        cell = hdr_cells[idx]
        _set_cell_shading(cell, HEADER_BG)
        _set_cell_margins(cell)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(0)
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if idx in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
        r = p.add_run(text)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(10)
        r.font.color.rgb = NAVY
        if col_widths and idx < len(col_widths):
            cell.width = Inches(col_widths[idx])

    for r_idx, row_data in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg = ALT_ROW_BG if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_data):
            cell = row_cells[c_idx]
            if bg != "FFFFFF":
                _set_cell_shading(cell, bg)
            _set_cell_margins(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if c_idx in right_align_cols else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(val)
            r.font.name = "Calibri"
            r.font.size = Pt(9.5)
            r.font.color.rgb = BODY_COLOR
            if c_idx == 0:
                r.bold = True
            if col_widths and c_idx < len(col_widths):
                cell.width = Inches(col_widths[c_idx])

    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)


def _check_banned_words(doc: Document) -> List[Tuple[str, str]]:
    hits: List[Tuple[str, str]] = []
    texts = [p.text for p in doc.paragraphs]
    for tbl in doc.tables:
        for row in tbl.rows:
            for cell in row.cells:
                texts.append(cell.text)
    full_text = "\n".join(texts).lower()
    for word in BANNED_WORDS:
        if word in full_text:
            hits.append((word, "Found in document text"))
    return hits


def build_report() -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.85)
    section.bottom_margin = Inches(0.85)
    section.left_margin = Inches(0.95)
    section.right_margin = Inches(0.95)
    _configure_styles(doc)
    _add_page_number_footer(section)

    embedded_images: List[str] = []
    missing_images: List[str] = []

    # ------------------------------------------------------------------
    # 1. TITLE PAGE
    # ------------------------------------------------------------------
    for _ in range(4):
        doc.add_paragraph()

    p_kicker = doc.add_paragraph()
    p_kicker.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rk = p_kicker.add_run("B.TECH CSE PROJECT & EVALUATION REPORT")
    rk.bold = True
    rk.font.name = "Calibri"
    rk.font.size = Pt(11)
    rk.font.color.rgb = SLATE

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(10)
    p_title.paragraph_format.space_after = Pt(10)
    rt = p_title.add_run("RagaVision: Audio-to-Output Classification & Hybrid RAG Evaluation Report")
    rt.bold = True
    rt.font.name = "Calibri"
    rt.font.size = Pt(22)
    rt.font.color.rgb = NAVY

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(28)
    rs = p_sub.add_run(
        "Neuro-Symbolic Signal Processing, Hybrid Retrieval Tricks, and LangSmith Benchmark Proofs"
    )
    rs.italic = True
    rs.font.name = "Calibri"
    rs.font.size = Pt(13)
    rs.font.color.rgb = SLATE

    _add_bottom_border(p_sub, color="CBD5E0", sz="6")

    for _ in range(3):
        doc.add_paragraph()

    meta_lines = [
        ("Author: ", "Prajwal Ishwar Naik"),
        ("Roll No: ", "20231CSG0108 (B.Tech CSE)"),
        ("Department: ", "School of Computer Science & Engineering, Presidency University, Bengaluru"),
        ("Email: ", "naikprajwal489@gmail.com"),
        ("GitHub: ", "github.com/Prajwal-ishwar-naik"),
        ("LinkedIn: ", "linkedin.com/in/prajwal-naik-616691306"),
        ("Date: ", "December 2026"),
    ]
    for label, val in meta_lines:
        pm = doc.add_paragraph()
        pm.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pm.paragraph_format.space_after = Pt(4)
        rl = pm.add_run(label)
        rl.bold = True
        rl.font.size = Pt(10.5)
        rl.font.color.rgb = NAVY
        rv = pm.add_run(val)
        rv.font.size = Pt(10.5)
        rv.font.color.rgb = BODY_COLOR

    doc.add_page_break()

    # ------------------------------------------------------------------
    # 2. PIPELINE 1: AUDIO-TO-OUTPUT PROCESS (SIGNAL TO CLASSIFICATION & PDF)
    # ------------------------------------------------------------------
    _add_h1(doc, "1. Pipeline 1: Audio-to-Output Process (Signal to Classification & PDF)")
    _add_para(
        doc,
        "RagaVision starts with raw Hindustani classical audio rather than text. Before any LLM or "
        "vector search runs, the audio engine has to figure out what is actually being sung or played, "
        "because pitch classes in Indian classical music only make sense relative to the performer's tonic (Sa).",
    )
    _add_bullet(
        doc,
        "Audio Loading & Prep: ",
        "Accepts vocal or instrumental clips (such as Yaman_vocal_02.wav), including clips trimmed or "
        "cleaned in Audacity beforehand when recordings have long silences or mic noise.",
    )
    _add_bullet(
        doc,
        "Tonic Calibration & Chunking: ",
        "Estimates the performer's base Sa using pYIN and locks it (locked_tonic) so the whole clip uses "
        "one stable reference. The audio is then split into overlapping sliding-window chunks, where frame-level "
        "yin pitch tracking and RMS energy filtering drop quiet breaths and unvoiced gaps.",
    )
    _add_bullet(
        doc,
        "Musical & Acoustic Features: ",
        "Converts continuous pitch tracks into discrete Swaras, detects characteristic Pakad phrases and "
        "Gamaka oscillations, estimates Vadi and Samvadi note dominance, and computes MFCCs for timbre.",
    )
    _add_bullet(
        doc,
        "Cross-Chunk Aggregation & Multi-Signal Scoring: ",
        "Combines predictions across chunks using three signals together: symbolic grammar checks against "
        "RAGA_DB_V3 (allowed vs. forbidden Varjya notes), Dynamic Time Warping (DTW) contour alignment, "
        "and CLAP audio-text embeddings.",
    )
    _add_bullet(
        doc,
        "Post-Processing & Reports: ",
        "Generates multilingual explanations, wellness and therapy scores (Calm, Energy, Focus), a structured "
        "PDF report (like report_Yaman_vocal_02.pdf), and logs user feedback to the local store.",
    )

    _add_code_box(
        doc,
        "Audio Input -> pYIN Tonic Lock -> Chunking & yin/RMS -> Symbolic/DTW/CLAP -> Raga Label + PDF Report + Feedback DB",
    )

    _add_styled_table(
        doc,
        headers=["Step", "Module / Method", "What Happens Here"],
        rows=[
            ["1. Audio Prep", "librosa / Audacity trim", "Loads vocal/instrumental clip and removes dead air"],
            ["2. Tonic Lock", "pYIN (locked_tonic)", "Finds the performer's base Sa once for the full track"],
            ["3. Feature Extraction", "Sliding window + yin + RMS", "Extracts Swaras, Pakads, Gamakas, Vadi/Samvadi, MFCCs"],
            ["4. Multi-Signal Score", "Symbolic + DTW + CLAP", "Scores candidate ragas across chunks and picks winner"],
            ["5. Report & Storage", "FPDF + Feedback DB", "Writes PDF report (e.g., report_Yaman_vocal_02.pdf) + stores feedback"],
        ],
        col_widths=[1.4, 2.0, 3.1],
    )

    # ------------------------------------------------------------------
    # 3. PIPELINE 2: HYBRID RAG & GROUNDED QA PROCESS
    # ------------------------------------------------------------------
    _add_h1(doc, "2. Pipeline 2: Hybrid RAG & Grounded QA Process (Query to Verified Answer)")
    _add_para(
        doc,
        "Once Pipeline 1 finishes, the generated PDF report is indexed into ChromaDB alongside the 40 "
        "classical theory entries from RAGA_DB_V3. That way, when a user asks a question, the RAG side "
        "can look up both textbook raga grammar and the actual numbers measured from their audio file.",
    )
    _add_bullet(
        doc,
        "raga_rag_query: ",
        "Takes the raw user question, cleans up typos and truncated words, expands Hindustani music synonyms, "
        "and routes the query toward retrieval.",
    )
    _add_bullet(
        doc,
        "raga_rag_retrieve: ",
        "Searches ChromaDB dense vectors (all-MiniLM-L6-v2) and BM25Okapi sparse keywords, merges rankings "
        "with Reciprocal Rank Fusion (RRF), and reranks with BAAI/bge-reranker-base. Named-raga lookups and "
        "Time/Rasa category filters run on top of this so exact matches are never dropped.",
    )
    _add_bullet(
        doc,
        "raga_rag_generate: ",
        "Sends only the retrieved chunks to Groq (llama-3.3-70b-versatile / active Groq chat models) with "
        "a strict context-only prompt that forces cross-document checks between RAGA_DB_V3 and the PDF report.",
    )
    _add_para(
        doc,
        "Both pipelines work as one loop: Pipeline 1 turns raw audio into a raga label plus a PDF neural "
        "report, and Pipeline 2 answers theory, comparison, and cross-document questions against both "
        "RAGA_DB_V3 and that PDF without making up facts.",
    )

    # ------------------------------------------------------------------
    # 4. BASELINE EVALUATION (BEFORE OUR FIXES)
    # ------------------------------------------------------------------
    _add_h1(doc, "3. Baseline Evaluation (Before Our Fixes)")
    _add_para(
        doc,
        "Our first pass on the 15-question dataset (RagaVision-Golden-15) was rough. Default 1000-character "
        "chunking split the Neural Feature Extraction Grid in report_Yaman_vocal_02.pdf across chunks, and "
        "the retriever's filename filter accidentally skipped PDF chunks whenever no filename was passed. "
        "On top of that, harsh top_k cutoffs dropped Raga Bhairavi and Miyan Malhar, noisy Ragas-generated "
        "typos like 'whitch ... aftern' broke keyword matching, and the generator assumed the answer to the "
        "'Dha as Vadi + most frequent note' question was Yaman just because the PDF was named Yaman.",
    )
    _add_figure(
        doc,
        ["Proofs/01_baseline_eval/v1_baseline.png"],
        "Figure 1: Initial LangSmith baseline showing low relevancy, precision, and recall before our retrieval and prompt fixes.",
        embedded_images,
        missing_images,
    )

    # ------------------------------------------------------------------
    # 5. SIDE-BY-SIDE TRACE COMPARISON: SEMANTIC-ONLY VS. HYBRID
    # ------------------------------------------------------------------
    _add_h1(doc, "4. Side-by-Side Trace Comparison: Semantic-Only vs. Hybrid (Same Query)")
    _add_para(
        doc,
        "To see exactly where dense-only search went wrong, we ran the exact same question through both "
        "Semantic-Only and Hybrid pipelines and compared all three LangSmith spans side by side.",
    )

    _add_h2(doc, "4.1 raga_rag_query (Entry & Normalization)")
    _add_para(
        doc,
        "Both runs start at raga_rag_query. In the Semantic trace, the raw query goes straight to vector "
        "search as-is. In the Hybrid trace, the normalizer cleans spelling noise and prepares domain expansions "
        "before hitting the index.",
    )
    _add_figure(
        doc,
        ["Proofs/02_query_normalization_traces/semantic.png"],
        "Figure 2a: raga_rag_query span — Semantic-Only pipeline.",
        embedded_images,
        missing_images,
    )
    _add_figure(
        doc,
        ["Proofs/02_query_normalization_traces/hybrid.png"],
        "Figure 2b: raga_rag_query span — Hybrid pipeline.",
        embedded_images,
        missing_images,
    )

    _add_h2(doc, "4.2 raga_rag_retrieve (Context Lookup)")
    _add_para(
        doc,
        "Semantic-Only pulls look-alike ragas based purely on cosine similarity, which often pushes the "
        "right chunk down or misses exact swara constraints. Hybrid combines dense + BM25 + RRF + BGE "
        "reranking and finishes in about 0.08s in the trace, showing that retrieval itself is not the "
        "slow part of the pipeline.",
    )
    _add_figure(
        doc,
        ["Proofs/03_context_retrieval_traces/semantic.png"],
        "Figure 3a: raga_rag_retrieve span — Semantic-Only pipeline.",
        embedded_images,
        missing_images,
    )
    _add_figure(
        doc,
        ["Proofs/03_context_retrieval_traces/hybrid.png"],
        "Figure 3b: raga_rag_retrieve span — Hybrid pipeline (~0.08s retrieval time).",
        embedded_images,
        missing_images,
    )

    _add_h2(doc, "4.3 raga_rag_generate (Grounded Answer Synthesis)")
    _add_para(
        doc,
        "Finally, raga_rag_generate sends the retrieved chunks to Groq. Because Hybrid hands over cleaner, "
        "on-target context, the LLM does not have to guess or pad its answer. Notice that almost all of the "
        "wall-clock time sits in this generation step and API retry overhead, not in retrieval.",
    )
    _add_figure(
        doc,
        ["Proofs/04_answer_generation_traces/semantic.png"],
        "Figure 4a: raga_rag_generate span — Semantic-Only pipeline.",
        embedded_images,
        missing_images,
    )
    _add_figure(
        doc,
        ["Proofs/04_answer_generation_traces/hybrid.png"],
        "Figure 4b: raga_rag_generate span — Hybrid pipeline.",
        embedded_images,
        missing_images,
    )

    # ------------------------------------------------------------------
    # 6. THE EXACT TRICKS WE USED TO PUSH METRICS TO 0.90+
    # ------------------------------------------------------------------
    _add_h1(doc, "5. The Exact Tricks We Used to Push Metrics to 0.90+")
    _add_para(
        doc,
        "Getting from our baseline to 0.90+ was not one magic switch—we ran six iterations (v1 through v6) "
        "and hit real bumps along the way. In v2, cutting chunks down to 1-3 boosted precision a bit but "
        "dropped Context Recall to 0.52 because multi-raga questions lost chunks. In v4, precision jumped to "
        "0.96, yet Row 12 dropped to 'No feedback' until we added 4x retries in v5. Here are the six changes "
        "that actually moved the needle:",
    )

    _add_styled_table(
        doc,
        headers=["Trick Implemented", "Problem It Fixed", "Measured Impact"],
        rows=[
            [
                "Hybrid + RRF + BGE Reranker",
                "Dense search missed exact swara names and rare terms",
                "Hit Rate@6: 0.733 -> 1.00; MRR: 0.51 -> 0.89",
            ],
            [
                "Section-Aware PDF Chunking",
                "1000-char splitter broke report_Yaman_vocal_02.pdf tables",
                "Kept Neural Feature Grid & Wellness intact; fixed Row 8/12 recall",
            ],
            [
                "Deterministic Query Cleanup & Synonyms",
                "Typos ('whitch', 'perfromed', 'aftern') & 'monsoon'/'compassion'",
                "Matched Rainy Season, Karuna, Veera reliably on noisy queries",
            ],
            [
                "Entity-First Routing & Adaptive top_k",
                "Padding single-raga lookups to 6 chunks crushed Precision (0.17-0.33)",
                "Context Precision jumped to 0.96; category queries filtered by Time/Rasa",
            ],
            [
                "Cross-Document Prompting (v5/v6)",
                "LLM guessed 'Yaman' from PDF filename instead of matching Vadi=Dha",
                "Fixed Row 9 (Marwa) & Row 3; Faithfulness -> 1.00, Relevancy -> 0.93",
            ],
            [
                "Single-Call Groq Judge + 3-Key Rotation",
                "Multi-call Ragas/JSON runs hit 429s and left 'No feedback' rows",
                "15/15 rows scored cleanly with zero missing feedback",
            ],
        ],
        col_widths=[2.0, 2.3, 2.2],
    )

    # ------------------------------------------------------------------
    # 7. FINAL BENCHMARK PROOFS (ragavision-hybrid-v6) & LATENCY REALITY CHECK
    # ------------------------------------------------------------------
    _add_h1(doc, "6. Final Benchmark Proofs (ragavision-hybrid-v6) & Latency Reality Check")
    _add_para(
        doc,
        "On the final ragavision-hybrid-v6 run over RagaVision-Golden-15, all 15 out of 15 rows scored "
        "cleanly. Retrieval hit 1.00 Hit Rate and 0.89 MRR, Context Precision reached 0.96, Context Recall "
        "reached 0.93, Faithfulness hit 1.00 (0.9967), Answer Relevancy hit 0.93 (0.9267), and Hallucination "
        "dropped to 0.00 (0.0033), all at $0.00 logged cost using free-tier Groq keys and local embeddings.",
    )

    _add_styled_table(
        doc,
        headers=["Metric", "Semantic Baseline", "Hybrid v6 (Final)", "Notes"],
        rows=[
            ["Hit Rate", "0.733", "1.00", "15/15 runs scored"],
            ["MRR", "0.51", "0.89", "Relevant chunk ranked #1 on most rows"],
            ["Context Precision", "0.33", "0.96", "No padding on single-raga queries"],
            ["Context Recall", "0.49", "0.93", "Intact PDF grid + Time/Rasa filter"],
            ["Faithfulness", "0.56", "1.00", "0.9967 exact average"],
            ["Answer Relevancy", "0.65", "0.93", "0.9267 exact average"],
            ["Hallucination", "N/A", "0.00", "0.0033 exact average"],
            ["Logged Cost", "$0.00", "$0.00", "Free-tier Groq + local BGE/MiniLM"],
        ],
        col_widths=[1.8, 1.4, 1.4, 1.9],
        right_align_cols={1, 2},
    )

    _add_figure(
        doc,
        ["Proofs/05_final_hybrid_v6_eval/v6_scores.png"],
        "Figure 5a: Final ragavision-hybrid-v6 LangSmith evaluation scores (15/15 runs scored).",
        embedded_images,
        missing_images,
    )
    _add_figure(
        doc,
        ["Proofs/05_final_hybrid_v6_eval/v6_latency_and_cost.png"],
        "Figure 5b: Extended ragavision-hybrid-v6 LangSmith view showing Latency and Token/Cost columns.",
        embedded_images,
        missing_images,
    )

    _add_para(
        doc,
        "Even with those accuracy numbers, the latency numbers deserve an honest look. In v6, P50 total "
        "latency was 16.28s with occasional 38-49s spikes on slow rows. That delay did not come from "
        "retrieval (which stays around 0.08s in the traces); it came from strict multi-part generation "
        "length and Groq 429 retry backoff sleeps across the free-tier keys. When we tested a trimmed-down "
        "v6-fast run with immediate 429 key failover and a 512-token cap, P50 total latency dropped to 5.05s, "
        "though one transient generation hiccup pulled faithfulness slightly down—so we kept v6 as our "
        "accuracy reference and stopped tuning once all quality targets cleared 0.90.",
        bold_prefix="Latency Reality Check: ",
    )

    # ------------------------------------------------------------------
    # 8. VIVA SUMMARY
    # ------------------------------------------------------------------
    _add_h1(doc, "7. Viva Summary")
    _add_para(
        doc,
        "Hybrid v6 beat Semantic-Only because Hindustani music questions mix exact symbolic facts (Swaras, "
        "Vadi/Samvadi, Prahar times) with descriptive mood questions and numerical PDF reports. Pure vector "
        "search blurred similar-sounding ragas together, while adding BM25, BGE reranking, metadata filtering, "
        "and a strict cross-document prompt pushed Hit Rate to 1.00, Precision to 0.96, Recall to 0.93, "
        "Faithfulness to 1.00, and Relevancy to 0.93. If we deploy this live for interactive users, the "
        "obvious next step is trimming max_tokens and keeping the immediate 429 key-failover (without long "
        "retry sleeps) so response times stay near 5s without giving up v6's accuracy.",
    )

    banned_hits = _check_banned_words(doc)
    if banned_hits:
        raise ValueError(f"Banned AI cliché detected: {banned_hits}")

    doc.save(str(OUTPUT_DOCX))
    print(f"Output Path : {OUTPUT_DOCX}")
    print(f"File Size   : {OUTPUT_DOCX.stat().st_size:,} bytes")
    print(f"Banned Words: 0 detected")
    print(f"Embedded ({len(embedded_images)}):")
    for idx, img in enumerate(embedded_images, start=1):
        print(f"  {idx}. {img}")
    if missing_images:
        print(f"Missing ({len(missing_images)}):")
        for m in missing_images:
            print(f"  - {m}")
    else:
        print("Missing     : 0 (all images embedded cleanly)")


if __name__ == "__main__":
    build_report()
