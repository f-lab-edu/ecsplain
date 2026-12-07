from datetime import datetime
from io import BytesIO
import os
from typing import List, Optional 

import glob 
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle 
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY


def _find_korean_newspaper_font(
    extra_paths: Optional[List[str]] = None,
) -> Optional[str]:
    """
    신문 느낌: (가능하면) 명조/세리프 계열 → 없으면 Noto Sans KR/Nanum Gothic
    서버 환경에 따라 폰트가 없을 수 있어, 여러 경로에서 탐색합니다.
    """
    search_roots = [
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        "/app/fonts",          # 컨테이너에 두는 경우
        "/mnt/data",
    ]
    if extra_paths:
        search_roots = extra_paths + search_roots

    # 우선순위: 명조/세리프 → 산세리프
    patterns = [
        "*NanumMyeongjo*.ttf",
        "*NanumMyeongjo*.otf",
        "*NotoSerif*KR*.ttf",
        "*NotoSerif*KR*.otf",
        "*NotoSerifCJK*.ttf",
        "*NotoSerifCJK*.otf",
        "*NotoSans*KR*.ttf",
        "*NotoSans*KR*.otf",
        "*NanumBarunGothic*.ttf",
        "*NanumGothic*.ttf",
    ]

    candidates: List[str] = []
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for pat in patterns:
            candidates += glob.glob(os.path.join(root, "**", pat), recursive=True)

    candidates = [p for p in candidates if os.path.isfile(p)]
    return candidates[0] if candidates else None

def _register_font_or_fallback() -> str:
    """
    폰트가 있으면 등록해서 그 이름을 반환, 없으면 Helvetica로 폴백.
    """
    font_path = _find_korean_newspaper_font()
    if font_path:
        font_name = "KoreanNews"
        # 이미 등록돼 있으면 재등록 예외가 날 수 있어 방어
        try:
            pdfmetrics.registerFont(TTFont(font_name, font_path))
        except Exception:
            pass
        return font_name
    return "Helvetica"

def render_newspaper_pdf_1col(
    *,
    title: str,
    subtitle: str = "",
    byline: str = "ECSPLAINER AI Desk",
    body_text: str,
    issued_at: Optional[datetime] = None,
) -> bytes:
    """
    1-column 경제신문 느낌 PDF 바이트 생성
    """
    issued_at = issued_at or datetime.now()
    font_name = _register_font_or_fallback()

    buf = BytesIO()

    # 여백/페이지 설정 (신문/리포트 느낌: 좌우 여백 조금 넉넉)
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="ECSPLAINER",
        author="ECSPLAINER",
    )

    styles = getSampleStyleSheet()

    # 헤더(상단 라인 위 텍스트)
    header_style = ParagraphStyle(
        "header",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9.5,
        leading=12,
        textColor=colors.HexColor("#111827"),
        alignment=TA_CENTER,
        spaceAfter=2,
    )

    date_style = ParagraphStyle(
        "date",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=9,
        leading=12,
        textColor=colors.HexColor("#6B7280"),
        alignment=TA_CENTER,
        spaceAfter=10,
    )

    title_style = ParagraphStyle(
        "news_title",
        parent=styles["Title"],
        fontName=font_name,
        fontSize=22,
        leading=28,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#111827"),
        spaceAfter=8,
    )

    subtitle_style = ParagraphStyle(
        "news_subtitle",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=12,
        leading=16,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#374151"),
        spaceAfter=10,
    )

    byline_style = ParagraphStyle(
        "byline",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=10,
        leading=13,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#6B7280"),
        spaceAfter=14,
    )

    body_style = ParagraphStyle(
        "news_body",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=11,
        leading=17,
        alignment=TA_JUSTIFY,  # 신문 느낌 핵심
        textColor=colors.HexColor("#111827"),
        spaceAfter=8,
    )

    lead_style = ParagraphStyle(
        "news_lead",
        parent=body_style,
        fontSize=12,
        leading=18,
        spaceAfter=12,
    )

    # --- 빌드
    story = []

    # 상단 헤더 + 날짜 + 라인
    story.append(Paragraph("ECSPLAINER · 경제분석", header_style))
    story.append(Paragraph(issued_at.strftime("%Y.%m.%d %H:%M"), date_style))
    story.append(HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#9CA3AF")))
    story.append(Spacer(1, 10))

    # 제목/부제/바이라인
    story.append(Paragraph(title, title_style))
    if subtitle.strip():
        story.append(Paragraph(subtitle, subtitle_style))
    story.append(Paragraph(byline, byline_style))

    # 본문: 빈 줄 기준으로 문단 분리
    paragraphs = [p.strip() for p in body_text.split("\n\n") if p.strip()]
    if paragraphs:
        # 리드 문단(첫 문단 강조)
        story.append(Paragraph(paragraphs[0], lead_style))
        for p in paragraphs[1:]:
            story.append(Paragraph(p, body_style))
    else:
        story.append(Paragraph(body_text, body_style))

    doc.build(story)

    return buf.getvalue()


def convert_text_to_pdf(text) -> bytes:
    
    title = "Explanation for the Given Article"
    subtitle = ""
    byline = "ECSPLAINER AI Desk"

    pdf_bytes = render_newspaper_pdf_1col(
        title=title,
        subtitle=subtitle,
        byline=byline,
        body_text=text,
    )

    return pdf_bytes
