"""Сборка REPORT.pdf из report/REPORT.md: Markdown -> HTML с версткой в духе LaTeX -> PDF через Chrome.

Запуск из корня репозитория:
    uv run --no-project --with markdown python report/build_pdf.py
Путь к Chrome можно задать переменной CHROME.
"""

import os
import re
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "report" / "REPORT.md"
HTML = ROOT / "report" / "REPORT.html"
PDF = ROOT / "REPORT.pdf"
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

SUBTITLE = "Итоговый проект по курсу «ИИ-мышление: наука и технологии», ИТМО"
DATE = "30 ноября 2026 г."

CSS = """
@page {
  size: A4;
  margin: 24mm 24mm 22mm 24mm;
  @bottom-center { content: counter(page); font-family: "PT Serif"; font-size: 10pt; color: #222; }
}
html { font-family: "PT Serif", Georgia, serif; font-size: 10.8pt; color: #111; }
body { margin: 0; line-height: 1.38; text-align: justify; hyphens: auto; -webkit-hyphens: auto; }
header.title { text-align: center; margin: 0 0 9mm; }
header.title h1 { font-size: 18pt; font-weight: 700; line-height: 1.2; margin: 0 0 3mm;
                  hyphens: manual; text-wrap: balance; }
header.title .subtitle { font-size: 11.5pt; font-style: italic; margin: 0 0 4mm; }
header.title .author { font-size: 12pt; margin: 0 0 1mm; }
header.title .line { font-size: 10.5pt; margin: 0; }
header.title .date { font-size: 10.5pt; margin: 2mm 0 0; }
h2 { font-size: 13.5pt; font-weight: 700; margin: 7mm 0 2.5mm; text-align: left; break-after: avoid; }
h3 { font-size: 11pt; font-weight: 700; margin: 4.5mm 0 1.5mm; text-align: left; break-after: avoid; }
p { margin: 0; text-indent: 1.5em; orphans: 3; widows: 3; }
p.lead { text-indent: 0; font-size: 10pt; margin: 0 0 2mm; }
li > p { text-indent: 0; }
ul, ol { margin: 1.2mm 0 1.8mm; padding-left: 6mm; }
li { margin: 0.6mm 0; }
li > ul { margin: 1mm 0; }
code { font-family: "PT Mono", Menlo, monospace; font-size: 0.86em; hyphens: none; white-space: nowrap; }
pre { font-family: "PT Mono", Menlo, monospace; font-size: 7.9pt; line-height: 1.32; margin: 2.5mm 0 3mm 0;
      text-align: left; white-space: pre-wrap; break-inside: avoid; }
pre code { font-size: inherit; white-space: inherit; }
table { width: 100%; border-collapse: collapse; margin: 3mm 0 4mm; font-size: 9.6pt; line-height: 1.25;
        break-inside: avoid; border-top: 1.3px solid #000; border-bottom: 1.3px solid #000;
        text-align: left; hyphens: manual; }
thead th { border-bottom: 0.7px solid #000; font-weight: 700; vertical-align: bottom; }
th, td { padding: 1.4mm 2.6mm; }
td:not(:first-child), th:not(:first-child) { text-align: center; }
td:first-child, th:first-child { white-space: nowrap; }
a { color: #1a3d8f; text-decoration: none; }
strong { font-weight: 700; }
"""


def build_html() -> str:
    body = markdown.markdown(SOURCE.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "sane_lists"])
    # Шапка Markdown (заголовок и абзац «Репозиторий / Команда / Модель») превращается в титульный блок.
    head = re.match(r"\s*<h1>(.*?)</h1>\s*<p>(.*?)</p>", body, re.S)
    if head:
        title, meta = head.groups()
        lines = [line.strip() for line in re.split(r"<br\s*/?>", meta)]
        repo, team, model = lines[0], lines[1], " ".join(lines[2:])
        team_text = re.sub(r"<strong>.*?</strong>\s*", "", team)
        author, _, rest = team_text.partition(" (один участник), ")
        block = (
            f'<header class="title"><h1>{title}</h1><p class="subtitle">{SUBTITLE}</p>'
            f'<p class="author">{author}</p><p class="line">{rest}</p>'
            f'<p class="line">{repo}</p><p class="date">{DATE}</p></header>'
            f'<p class="lead">{model}</p>'
        )
        body = block + body[head.end() :]
    return (
        '<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">'
        f"<title>Отчет</title><style>{CSS}</style></head><body>{body}</body></html>"
    )


def main() -> None:
    HTML.write_text(build_html(), encoding="utf-8")
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={PDF}", HTML.as_uri()],
        check=True,
        capture_output=True,
    )
    print(f"{PDF.relative_to(ROOT)}: {PDF.stat().st_size} байт")


if __name__ == "__main__":
    main()
