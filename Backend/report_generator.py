"""
report_generator.py
-------------------
PDF report module for the Deepfake Image Detection System.

Main function:
    generate_report(prediction, confidence, image_path=None, model_name=None,
                    heatmap=None)

It builds a one-page PDF report and saves it in the `reports/` folder
(next to this file). It returns the path of the saved PDF.

Heatmap (optional): pass the explanation map from your model (e.g. Grad-CAM)
as `heatmap`. It can be a 2-D array (numpy / torch tensor) or the path of an
image file. The report then shows the uploaded image next to a colour overlay
of the heatmap, with a Low -> High legend.

Requires: reportlab, Pillow   (pip install -r requirements.txt)
          numpy is only needed when you pass the heatmap as an array.
"""

import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape  # makes text safe for ReportLab Paragraphs

from PIL import Image as PILImage
from PIL import ImageChops
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ----------------------------------------------------------------------
# Settings (change these if you want)
# ----------------------------------------------------------------------
# Always save next to this file, no matter where the program is started from.
REPORTS_DIR = Path(__file__).resolve().parent / "reports"

MAX_IMAGE_WIDTH = 8 * cm    # the image is shrunk to fit inside this box
MAX_IMAGE_HEIGHT = 8 * cm

# Used when the image and the heatmap are shown side by side.
PANEL_WIDTH = 7.6 * cm
PANEL_HEIGHT = 7.6 * cm
OVERLAY_STRENGTH = 0.65     # 0-1: how strongly "hot" areas cover the photo
PRECOLORED_BLEND = 0.45     # blend amount when the heatmap is already coloured

DISCLAIMER_TEXT = (
    "This report was produced by an automated machine-learning model. "
    "Predictions can be incorrect and should not be treated as proof that "
    "an image is real or manipulated. Please use this result only as a "
    "guide and verify important cases by other means."
)

DARK_BLUE = colors.HexColor("#1F3A5F")
GREEN = colors.HexColor("#1E8449")
RED = colors.HexColor("#C0392B")
LIGHT_GREY = colors.HexColor("#F2F4F7")
MID_GREY = colors.HexColor("#C8CDD3")


# ----------------------------------------------------------------------
# Small helper functions
# ----------------------------------------------------------------------
def _clean_prediction(prediction):
    """Return 'Real' or 'Fake'. Raise ValueError for anything else."""
    if not isinstance(prediction, str):
        raise ValueError("prediction must be the text 'Real' or 'Fake'.")

    label = prediction.strip().capitalize()
    if label not in ("Real", "Fake"):
        raise ValueError(f"prediction must be 'Real' or 'Fake', got '{prediction}'.")
    return label


def _clean_confidence(confidence):
    """Return confidence as a float between 0 and 1. Raise ValueError if not."""
    if isinstance(confidence, bool):  # True/False would silently become 1/0
        raise ValueError("confidence must be a number between 0 and 1.")

    try:
        # float() also accepts numpy numbers such as numpy.float32
        value = float(confidence)
    except (TypeError, ValueError):
        raise ValueError(f"confidence must be a number between 0 and 1, got '{confidence}'.")

    # This check also rejects NaN (nan is never between 0 and 1).
    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"confidence must be between 0 and 1 (e.g. 0.93 for 93%), got {value}."
        )
    return value


def _open_rgb(image_path):
    """
    Open an image file as an RGB Pillow image.

    Returns (pil_image, message). If the file cannot be used, pil_image is None
    and message explains why. This function never raises.
    """
    if image_path is None or str(image_path).strip() == "":
        return None, "No image was provided."

    try:
        path = Path(image_path)
    except TypeError:
        return None, "Image path is invalid."

    if not path.is_file():
        return None, "Image file was not found."

    try:
        # Convert to RGB so PNG, JPG, WEBP, BMP, ... (even images with
        # transparency) all work the same way.
        with PILImage.open(path) as img:
            return img.convert("RGB"), ""
    except Exception:
        # Corrupted file, not an image, too big, etc.
        return None, "The file could not be read as an image."


def _to_flowable(pil_img, max_width, max_height):
    """Turn a Pillow image into a ReportLab image that fits inside the box."""
    width, height = pil_img.size
    buffer = BytesIO()
    pil_img.convert("RGB").save(buffer, format="JPEG", quality=90)
    buffer.seek(0)

    # Shrink to fit the box, keeping the original proportions.
    scale = min(max_width / width, max_height / height, 1.0)
    return Image(buffer, width=width * scale, height=height * scale)


def _load_image(image_path):
    """
    Try to load the uploaded image for the PDF.

    Returns (image_flowable, message).
    If the image cannot be used, image_flowable is None and message explains why.
    This function never crashes the report.
    """
    pil_img, message = _open_rgb(image_path)
    if pil_img is None:
        return None, message
    return _to_flowable(pil_img, MAX_IMAGE_WIDTH, MAX_IMAGE_HEIGHT), ""


# ----------------------------------------------------------------------
# Heatmap helpers
# ----------------------------------------------------------------------
def _build_colormap():
    """Return three 256-value lookup tables (R, G, B) for a blue->red 'jet' colormap."""

    def channel(offset):
        values = []
        for v in range(256):
            x = v / 255.0
            values.append(int(round(255 * max(0.0, min(1.0, 1.5 - abs(4 * x - offset))))))
        return values

    return channel(3), channel(2), channel(1)


_RED_LUT, _GREEN_LUT, _BLUE_LUT = _build_colormap()


def _colorize(gray):
    """Apply the blue->red colormap to a grayscale ('L') image. Returns RGB."""
    return PILImage.merge("RGB", (
        gray.point(_RED_LUT),
        gray.point(_GREEN_LUT),
        gray.point(_BLUE_LUT),
    ))


def _is_grey(rgb):
    """True if an RGB image has identical R, G and B channels (a grayscale picture)."""
    r, g, b = rgb.split()
    return (ImageChops.difference(r, g).getbbox() is None
            and ImageChops.difference(g, b).getbbox() is None)


def _array_to_gray(array_like):
    """
    Turn a 2-D array (numpy array, torch tensor, nested list...) into an 'L' image.
    Values are rescaled so the smallest becomes 0 and the largest 255.
    Returns (gray_image, message).
    """
    try:
        import numpy as np
    except ImportError:
        return None, "numpy is needed to use an array as a heatmap (pip install numpy)."

    try:
        data = np.asarray(array_like, dtype=float).squeeze()
    except Exception:
        return None, "The heatmap could not be converted to numbers."

    if data.ndim != 2 or data.size == 0:
        return None, "The heatmap array must be 2-D (height x width)."

    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    low, high = float(data.min()), float(data.max())
    if high > low:
        data = (data - low) / (high - low)
    else:
        data = np.zeros_like(data)  # flat map: nothing stands out
    return PILImage.fromarray((data * 255).astype("uint8")), ""


def _prepare_heatmap(heatmap):
    """
    Load the heatmap given by the caller.

    Returns (kind, pil_image, message) where kind is
      "intensity" - a grayscale map; we colour it ourselves
      "colored"   - an already coloured picture (e.g. saved by Grad-CAM tools)
      None        - the heatmap cannot be used; message explains why
    This function never raises.
    """
    if heatmap is None:
        return None, None, "No heatmap was provided."

    try:
        # --- A: a file path ------------------------------------------------
        if isinstance(heatmap, (str, Path)):
            if str(heatmap).strip() == "":
                return None, None, "No heatmap was provided."
            path = Path(heatmap)
            if not path.is_file():
                return None, None, "Heatmap file was not found."
            try:
                with PILImage.open(path) as img:
                    img.load()
                    mode = img.mode
                    if mode == "L":
                        gray = img.copy()
                    elif mode in ("I", "I;16", "F"):
                        # 16-bit / float maps: let the array code rescale them
                        gray, message = _array_to_gray(_pixels_as_rows(img))
                        if gray is None:
                            return None, None, message
                        return "intensity", gray, ""
                    else:
                        rgb = img.convert("RGB")
                        if not _is_grey(rgb):
                            return "colored", rgb, ""
                        gray = rgb.convert("L")
            except Exception:
                return None, None, "The heatmap file could not be read as an image."
            # Stretch a (possibly faint) grayscale map to the full 0-255 range.
            lo, hi = gray.getextrema()
            if hi > lo:
                gray = gray.point([int(round((v - lo) * 255 / (hi - lo))) for v in range(256)])
            return "intensity", gray, ""

        # --- B: an array / tensor -------------------------------------------
        gray, message = _array_to_gray(heatmap)
        if gray is None:
            return None, None, message
        return "intensity", gray, ""

    except Exception:
        return None, None, "The heatmap could not be used."


def _pixels_as_rows(img):
    """Pixel values of a Pillow image as a list of rows (used for 16-bit / float maps)."""
    width, height = img.size
    data = list(img.getdata())
    return [data[row * width:(row + 1) * width] for row in range(height)]


def _make_heatmap_views(base_rgb, kind, heat):
    """
    Build the picture shown in the report.

    If the uploaded image is available, return the heatmap laid over it.
    Otherwise return the coloured heatmap on its own.
    """
    if kind == "intensity":
        if base_rgb is None:
            return _colorize(heat)
        gray = heat.resize(base_rgb.size, PILImage.Resampling.BILINEAR)
        mask = gray.point([int(v * OVERLAY_STRENGTH) for v in range(256)])
        return PILImage.composite(_colorize(gray), base_rgb, mask)

    # already coloured
    if base_rgb is None:
        return heat
    heat = heat.resize(base_rgb.size, PILImage.Resampling.BILINEAR)
    return PILImage.blend(base_rgb, heat, PRECOLORED_BLEND)


def _legend_flowables(width):
    """A small Low -> High colour bar to explain the heatmap colours."""
    steps = 256
    bar = PILImage.new("L", (steps, 1))
    bar.putdata(list(range(steps)))
    bar = _colorize(bar).resize((steps, 12))
    buffer = BytesIO()
    bar.save(buffer, format="PNG")
    buffer.seek(0)

    small = ParagraphStyle("LegendText", parent=getSampleStyleSheet()["Normal"],
                           fontSize=8, leading=10, textColor=colors.grey)
    small_right = ParagraphStyle("LegendRight", parent=small, alignment=2)
    labels = Table([[Paragraph("Low influence", small),
                     Paragraph("High influence", small_right)]],
                   colWidths=[width / 2, width / 2])
    labels.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return [Spacer(1, 4), Image(buffer, width=width, height=0.3 * cm), labels]


def _heatmap_section(image_path, heatmap, heading_style, note_style):
    """
    Build the 'Uploaded Image + Explanation Heatmap' part of the report.
    Returns a list of ReportLab flowables. Never raises.
    """
    base = getSampleStyleSheet()["Normal"]
    caption_style = ParagraphStyle("Caption", parent=base, fontSize=9, leading=12,
                                   textColor=colors.HexColor("#555555"), alignment=1,
                                   spaceBefore=4)
    explain_style = ParagraphStyle("Explain", parent=base, fontSize=9, leading=12,
                                   textColor=colors.grey, spaceBefore=6)

    base_rgb, image_message = _open_rgb(image_path)
    kind, heat, heat_message = _prepare_heatmap(heatmap)

    # Heatmap unusable -> fall back to the plain image section + a short note.
    if kind is None:
        out = [Paragraph("Uploaded Image", heading_style)]
        pdf_image, _ = _load_image(image_path)
        if pdf_image is not None:
            box = Table([[pdf_image]], hAlign="CENTER")
            box.setStyle(TableStyle([
                ("BOX", (0, 0), (-1, -1), 0.75, MID_GREY),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            out.append(box)
        else:
            out.append(Paragraph(f"Image not available: {escape(image_message)}", note_style))
        out.append(Spacer(1, 6))
        out.append(Paragraph(f"Heatmap not available: {escape(heat_message)}", note_style))
        return out

    shown = _make_heatmap_views(base_rgb, kind, heat)
    legend_width = PANEL_WIDTH * 0.8

    # Heatmap but no usable image -> show the heatmap on its own.
    if base_rgb is None:
        out = [Paragraph("Explanation Heatmap", heading_style)]
        panel = [_to_flowable(shown, MAX_IMAGE_WIDTH, MAX_IMAGE_HEIGHT),
                 Paragraph("Heatmap (uploaded image not available: "
                           f"{escape(image_message)})", caption_style)]
        if kind == "intensity":
            panel += _legend_flowables(legend_width)
        box = Table([[panel]], hAlign="CENTER")
        box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.75, MID_GREY),
                                 ("TOPPADDING", (0, 0), (-1, -1), 6),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                                 ("LEFTPADDING", (0, 0), (-1, -1), 10),
                                 ("RIGHTPADDING", (0, 0), (-1, -1), 10)]))
        return [*out, box]

    # Normal case: original image on the left, heatmap overlay on the right.
    left = [_to_flowable(base_rgb, PANEL_WIDTH, PANEL_HEIGHT),
            Paragraph("Uploaded image", caption_style)]
    right = [_to_flowable(shown, PANEL_WIDTH, PANEL_HEIGHT),
             Paragraph("Heatmap overlay", caption_style)]
    if kind == "intensity":
        right += _legend_flowables(legend_width)

    panels = Table([[left, right]], colWidths=[8.5 * cm, 8.5 * cm], hAlign="CENTER")
    panels.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BOX", (0, 0), (-1, -1), 0.75, MID_GREY),
        ("LINEAFTER", (0, 0), (0, -1), 0.5, MID_GREY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return [
        Paragraph("Uploaded Image and Explanation Heatmap", heading_style),
        panels,
        Paragraph("Warmer colours (red/yellow) mark the areas that influenced the model's "
                  "decision most. The heatmap shows where the model looked; it is not "
                  "proof that those areas were manipulated.", explain_style),
    ]


def _footer(report_id):
    """Return a function that draws the footer on each page."""

    def draw_footer(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(2 * cm, 1.2 * cm, f"Deepfake Image Detection System  |  {report_id}")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    return draw_footer


# ----------------------------------------------------------------------
# Main function
# ----------------------------------------------------------------------
def generate_report(prediction, confidence, image_path=None, model_name=None,
                    heatmap=None):
    """
    Create a PDF report and save it in the `reports/` folder.

    Parameters
    ----------
    prediction : str
        "Real" or "Fake" (not case-sensitive).
    confidence : float
        Model confidence as a number from 0 to 1 (0.93 means 93%).
    image_path : str or Path, optional
        Path to the uploaded image. If it is missing or invalid, the report
        is still created with a short note instead of the image.
    model_name : str, optional
        Name of the model that made the prediction.
    heatmap : 2-D array, torch tensor, str or Path, optional
        Explanation map (e.g. Grad-CAM) showing which areas of the image
        influenced the prediction. Either a 2-D array of values (any range -
        it is rescaled automatically) or the path of an image file (grayscale
        or already coloured). It is drawn over the uploaded image. If it is
        missing or unusable, the report is still created with a short note.

    Returns
    -------
    str
        Path of the saved PDF file.

    Raises
    ------
    ValueError
        If `prediction` or `confidence` is invalid.
    """
    # 1. Check the inputs (bad prediction/confidence -> ValueError)
    label = _clean_prediction(prediction)
    score = _clean_confidence(confidence)

    # 2. Report ID, date/time and file name
    now = datetime.now()
    report_id = f"DF-{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4].upper()}"
    date_text = now.strftime("%d %B %Y, %H:%M:%S")

    model_text = str(model_name).strip() if model_name else ""
    if not model_text:
        model_text = "Not specified"

    REPORTS_DIR.mkdir(exist_ok=True)
    output_path = REPORTS_DIR / f"report_{report_id}.pdf"

    # 3. Text styles
    base = getSampleStyleSheet()["Normal"]
    title_style = ParagraphStyle("Title", parent=base, fontName="Helvetica-Bold",
                                 fontSize=22, leading=28, textColor=DARK_BLUE, alignment=1, spaceAfter=4)
    subtitle_style = ParagraphStyle("Subtitle", parent=base, fontSize=11,
                                    leading=14, textColor=colors.grey, alignment=1)
    heading_style = ParagraphStyle("Heading", parent=base, fontName="Helvetica-Bold",
                                   fontSize=13, leading=16, textColor=DARK_BLUE, spaceBefore=14, spaceAfter=6)
    label_style = ParagraphStyle("Label", parent=base, fontName="Helvetica-Bold", fontSize=10)
    value_style = ParagraphStyle("Value", parent=base, fontSize=10)
    note_style = ParagraphStyle("Note", parent=base, fontSize=10,
                                textColor=colors.grey, alignment=1)
    disclaimer_style = ParagraphStyle("Disclaimer", parent=base, fontSize=9,
                                      textColor=colors.HexColor("#555555"), leading=13)

    result_color = GREEN if label == "Real" else RED
    result_style = ParagraphStyle("Result", parent=base, fontName="Helvetica-Bold",
                                  fontSize=18, leading=22, textColor=result_color)

    story = []

    # 4. Title
    story.append(Paragraph("Deepfake Image Detection Report", title_style))
    story.append(Paragraph("Automated analysis result", subtitle_style))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=DARK_BLUE))

    # 5. Report details table
    story.append(Paragraph("Report Details", heading_style))
    details = Table(
        [
            [Paragraph("Report ID", label_style), Paragraph(report_id, value_style)],
            [Paragraph("Date and Time", label_style), Paragraph(date_text, value_style)],
            [Paragraph("Model", label_style), Paragraph(escape(model_text), value_style)],
        ],
        colWidths=[4 * cm, 13 * cm],
    )
    details.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_GREY),
        ("GRID", (0, 0), (-1, -1), 0.5, MID_GREY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(details)

    # 6. Uploaded image (and the heatmap, if one was given)
    if heatmap is None:
        # --- no heatmap: same layout as before -----------------------------
        story.append(Paragraph("Uploaded Image", heading_style))
        pdf_image, image_message = _load_image(image_path)
        if pdf_image is not None:
            image_box = Table([[pdf_image]], hAlign="CENTER")
            image_box.setStyle(TableStyle([
                ("BOX", (0, 0), (-1, -1), 0.75, MID_GREY),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            story.append(image_box)
        else:
            story.append(Paragraph(f"Image not available: {escape(image_message)}", note_style))
    else:
        story.extend(_heatmap_section(image_path, heatmap, heading_style, note_style))

    # 7. Prediction and confidence
    story.append(Paragraph("Detection Result", heading_style))
    result = Table(
        [
            [Paragraph("Prediction", label_style), Paragraph(label.upper(), result_style)],
            [Paragraph("Confidence Score", label_style), Paragraph(f"{score * 100:.2f}%", result_style)],
        ],
        colWidths=[4 * cm, 13 * cm],
    )
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), LIGHT_GREY),
        ("GRID", (0, 0), (-1, -1), 0.5, MID_GREY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(result)

    # 8. Disclaimer
    story.append(Spacer(1, 16))
    disclaimer = Table(
        [[Paragraph(f"<b>Disclaimer:</b> {DISCLAIMER_TEXT}", disclaimer_style)]],
        colWidths=[17 * cm],
    )
    disclaimer.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_GREY),
        ("BOX", (0, 0), (-1, -1), 0.5, MID_GREY),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(disclaimer)

    # 9. Build the PDF file
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=2 * cm, bottomMargin=2 * cm,
        title="Deepfake Image Detection Report",
        author="Deepfake Image Detection System",
    )
    footer = _footer(report_id)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)

    return str(output_path)


# Quick manual test:  python report_generator.py
if __name__ == "__main__":
    path = generate_report("Fake", 0.9345, image_path=None, model_name="Demo Model")
    print("Report saved to:", path)
