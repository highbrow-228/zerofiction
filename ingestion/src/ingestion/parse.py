# Standard library imports
import logging
import time
from pathlib import Path

# Third-party imports
from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.base_models import ConversionStatus, InputFormat
from docling.datamodel.pipeline_options import (
    HeadingHierarchyOptions,
    OcrMode,
    PdfPipelineOptions,
    RapidOcrOptions,
    TableFormerMode,
    TableStructureOptions,
)
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument

# Local imports
from common.device import DEVICE
from common.logs import setup_logging
from common.progress import Progress
from ingestion.config import PARSED_DIR, settings
from ingestion.download import DATA_DIR
from ingestion.markdown.writer import MarkdownWriter
from ingestion.models import ReportStatus


logger = logging.getLogger("ingestion.parse")


class ReportParser:
    """Turns every FinanceBench PDF into data/parsed/<doc>.md.

    For every report it
    1. parses the PDF with Docling, or loads the report parsed before
    2. writes the report as Markdown

    A report already in data/parsed as Markdown is skipped
    delete its .md to write it again, its .json to parse it again
    A report that fails is logged with its traceback and skipped
    the run then ends with exit code 1
    """

    def __init__(self) -> None:
        options = PdfFormatOption(pipeline_options=self.pipeline_options())
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: options},
        )

    def run(self) -> None:
        PARSED_DIR.mkdir(parents=True, exist_ok=True)
        pdfs = sorted((DATA_DIR / "pdfs").glob("*.pdf"))
        todo = [
            pdf for pdf in pdfs
            if not (PARSED_DIR / f"{pdf.stem}.md").exists()
        ]
        logger.info(
            f"Parsing {len(todo)} reports into {PARSED_DIR},"
            f" {len(pdfs) - len(todo)} were done before"
        )
        progress = Progress(len(todo))
        failed: list[str] = []

        for pdf in todo:
            try:
                self.write_markdown(pdf)
                status = ReportStatus.DONE
            except Exception:
                # One broken PDF should not stop a run of an hour
                logger.exception(
                    f"{pdf.stem}: {ReportStatus.FAILED}, going on"
                )
                failed.append(pdf.stem)
                status = ReportStatus.FAILED

            logger.info(f"{progress.step()} {pdf.stem} {status}")

        logger.info(f"Parsed {len(todo)} reports in {progress.elapsed()}")
        if failed:
            logger.error(f"{len(failed)} reports failed: {', '.join(failed)}")
            raise SystemExit(1)

    def write_markdown(self, pdf: Path) -> None:
        markdown = MarkdownWriter(self.parse(pdf)).write()
        path = PARSED_DIR / f"{pdf.stem}.md"
        path.write_text(markdown, encoding="utf-8")
        logger.debug(f"{pdf.stem}: wrote {path}")

    def parse(self, pdf: Path) -> DoclingDocument:
        # Parsing takes about a minute a report
        # so the result is kept and a rerun only loads it
        path = PARSED_DIR / f"{pdf.stem}.json"
        if path.exists():
            logger.debug(f"{pdf.stem}: loading the parse from {path}")
            return DoclingDocument.load_from_json(path)

        logger.info(f"{pdf.stem}: parsing the PDF with Docling")
        start = time.perf_counter()
        result = self.converter.convert(pdf)
        seconds = time.perf_counter() - start
        logger.debug(f"{pdf.stem}: parsed in {seconds:.0f} s")

        # A failure raises, a partial success only loses some pages
        if result.status != ConversionStatus.SUCCESS:
            errors = "; ".join(error.error_message for error in result.errors)
            logger.warning(f"{pdf.stem}: {result.status.value}, {errors}")

        # A run stopped halfway leaves only a .part file
        part = path.with_name(path.name + ".part")
        result.document.save_as_json(part)
        part.rename(path)
        return result.document

    @staticmethod
    def pipeline_options() -> PdfPipelineOptions:
        return PdfPipelineOptions(
            do_ocr=settings.ocr,
            ocr_options=ReportParser.ocr_options(),
            # Cell matching takes cell text from the PDF, not from the model
            table_structure_options=TableStructureOptions(
                mode=TableFormerMode(settings.table_mode),
                do_cell_matching=True,
            ),
            # Heading levels come from bookmarks, numbering and fonts
            heading_hierarchy_options=HeadingHierarchyOptions(enabled=True),
            accelerator_options=AcceleratorOptions(
                device=DEVICE,
                num_threads=settings.num_threads,
            ),
        )

    @staticmethod
    def ocr_options() -> RapidOcrOptions:
        # By default OCR reads only the regions without PDF text
        # the text layer is exact, OCR is not
        # RapidOCR beat EasyOCR and Tesseract on scanned 10-K pages
        full_page = settings.ocr_full_page
        return RapidOcrOptions(
            lang=settings.ocr_lang,
            text_score=settings.ocr_confidence,
            scale=settings.ocr_scale,
            model_size=settings.ocr_model_size,
            backend="onnxruntime",
            replace_broken_text_layer=settings.ocr_fix_broken_text,
            mode=OcrMode.FULL_PAGE if full_page else OcrMode.DEFAULT,
            # By default it writes into site-packages
            rapidocr_params={"Global.model_root_dir": settings.ocr_model_dir},
        )


if __name__ == "__main__":
    setup_logging("ingestion")
    ReportParser().run()
