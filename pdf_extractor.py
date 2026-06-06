from __future__ import annotations

import hashlib
import io
from pathlib import Path

import fitz
import pytesseract
from PIL import Image

from .models import ExtractedPage, TextBlock
from .text_processing import detect_language, normalize_text, remove_repeated_marginal_lines


class PDFExtractor:
    def __init__(
        self,
        ocr_enabled: bool = True,
        ocr_language: str = "eng",
        min_native_chars: int = 80,
        render_dpi: int = 200,
    ) -> None:
        self.ocr_enabled = ocr_enabled
        self.ocr_language = ocr_language
        self.min_native_chars = min_native_chars
        self.render_dpi = render_dpi

    @staticmethod
    def pdf_id(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def extract(self, path: Path) -> list[ExtractedPage]:
        pdf_id = self.pdf_id(path)
        pages: list[ExtractedPage] = []
        with fitz.open(path) as document:
            for page_index, page in enumerate(document):
                blocks = self._native_blocks(page)
                native_text = " ".join(block.text for block in blocks)
                method = "native"
                if len(native_text.strip()) < self.min_native_chars and self.ocr_enabled:
                    ocr_blocks = self._ocr_page(page)
                    if sum(len(block.text) for block in ocr_blocks) > len(native_text):
                        blocks = ocr_blocks
                        method = "ocr"
                text = "\n".join(block.text for block in blocks)
                pages.append(
                    ExtractedPage(
                        pdf_id=pdf_id,
                        filename=path.name,
                        page_number=page_index + 1,
                        blocks=blocks,
                        extraction_method=method,
                        language=detect_language(text),
                    )
                )
        return remove_repeated_marginal_lines(pages)

    @staticmethod
    def _native_blocks(page: fitz.Page) -> list[TextBlock]:
        blocks: list[TextBlock] = []
        for raw in page.get_text("blocks", sort=True):
            text = normalize_text(str(raw[4]))
            if text:
                blocks.append(
                    TextBlock(
                        text=text,
                        page_number=page.number + 1,
                        bbox=(float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])),
                    )
                )
        return blocks

    def _ocr_page(self, page: fitz.Page) -> list[TextBlock]:
        scale = self.render_dpi / 72
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        data = pytesseract.image_to_data(
            image,
            lang=self.ocr_language,
            config="--oem 3 --psm 6",
            output_type=pytesseract.Output.DICT,
        )
        lines: dict[tuple[int, int, int], list[int]] = {}
        for index, raw_text in enumerate(data["text"]):
            if raw_text.strip() and int(data["conf"][index]) >= 20:
                key = (
                    int(data["block_num"][index]),
                    int(data["par_num"][index]),
                    int(data["line_num"][index]),
                )
                lines.setdefault(key, []).append(index)

        blocks: list[TextBlock] = []
        for indexes in lines.values():
            text = normalize_text(" ".join(data["text"][index] for index in indexes))
            if not text:
                continue
            left = min(int(data["left"][index]) for index in indexes) / scale
            top = min(int(data["top"][index]) for index in indexes) / scale
            right = max(
                int(data["left"][index]) + int(data["width"][index]) for index in indexes
            ) / scale
            bottom = max(
                int(data["top"][index]) + int(data["height"][index]) for index in indexes
            ) / scale
            blocks.append(
                TextBlock(
                    text=text,
                    page_number=page.number + 1,
                    bbox=(left, top, right, bottom),
                )
            )
        return blocks

