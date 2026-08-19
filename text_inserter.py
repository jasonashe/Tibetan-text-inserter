import os
import sys
import platform
import subprocess
import shutil
import json
import fitz  # PyMuPDF
import cv2
import numpy as np

# ==============================================================================
# CONFIGURATION CONSTANTS
# ==============================================================================
TARGET_PDF = "to_scan.pdf"
OUTPUT_DIR = "extracted_lines"
OUTPUT_PDF = "output_searchable.pdf"
TRANSCRIPTIONS_FILE = "transcriptions.txt"
REVIEW_STATE_FILE = "review_progress.json"  # Saves outlier review progress

# Debugging & Validation Directories
DEBUG_DIR = "./debug_images"
MISMATCH_DIR = "./mismatches"

# Custom Font setup (CRITICAL for Tibetan script metrics)
CUSTOM_FONT_PATH = "TibetanFont.ttf"

# Extraction & Filtering Settings (Pass 1)
BLACK_THRESHOLD = 220
EDGE_MARGIN = 100
ARTIFACT_WIDTH_LIMIT = 10
MAX_CHAR_GAP = 100

# Ensure validation folders exist
for folder in [DEBUG_DIR, MISMATCH_DIR]:
    os.makedirs(folder, exist_ok=True)


# ==============================================================================
# HELPER FUNCTIONS & TEXT SEGMENTATION ALGORITHMS
# ==============================================================================

def load_transcriptions(txt_path: str):
    transcriptions = {}
    if not os.path.exists(txt_path):
        return transcriptions

    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('|', 1)
            if len(parts) == 2:
                transcriptions[parts[0].strip()] = parts[1].strip()
    return transcriptions


def is_tibetan_base_or_punct(char: str) -> bool:
    code = ord(char)
    if 0x0F40 <= code <= 0x0F6C: return True
    if 0x0F00 <= code <= 0x0F14: return True
    if 0x0F20 <= code <= 0x0F29: return True
    if 0x0F3A <= code <= 0x0F3F or code == 0x0F85: return True
    if code < 0x0F00 or code > 0x0FFF: return True
    return False


def group_tibetan_characters(text: str):
    clusters = []
    current_cluster = ""
    for char in text:
        if is_tibetan_base_or_punct(char):
            if current_cluster:
                clusters.append(current_cluster)
            current_cluster = char
        else:
            if current_cluster:
                current_cluster += char
            else:
                current_cluster = char
    if current_cluster:
        clusters.append(current_cluster)
    return [c for c in clusters if not c.isspace()]


def get_expected_peaks(cluster: str) -> int:
    if not cluster: return 1
    if cluster.startswith('རྫ') or cluster.startswith('རྩ'): return 2
    base_char = cluster[0]
    if base_char in ['པ', 'ཕ', 'ཝ', 'ལ', 'མ', 'ས']:
        return 2
    elif base_char in ['ཡ', 'ཨ']:
        return 3
    return 1


def get_best_rotation_angle(thresh_img, min_angle=-3.0, max_angle=3.0, step=0.2) -> float:
    best_angle = 0.0
    max_peak = 0
    h, w = thresh_img.shape
    center = (w // 2, h // 2)

    for angle in np.arange(min_angle, max_angle + step, step):
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(thresh_img, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sums = np.sum(rotated, axis=1)
        current_peak = np.max(row_sums)
        if current_peak > max_peak:
            max_peak = current_peak
            best_angle = angle
    return best_angle


def evaluate_alignment(transcription_text, ink_segments):
    """Evaluates text against detected visual segments."""
    clusters = group_tibetan_characters(transcription_text)
    segment_idx = 0
    mismatch = False
    char_positions = []

    for cluster in clusters:
        peaks = get_expected_peaks(cluster)
        if segment_idx + peaks > len(ink_segments):
            mismatch = True
            break
        assigned_segments = ink_segments[segment_idx: segment_idx + peaks]
        segment_idx += peaks
        char_start_x = assigned_segments[0][0]
        char_end_x = assigned_segments[-1][1]
        char_positions.append((cluster, char_start_x, char_end_x))

    if segment_idx != len(ink_segments):
        mismatch = True

    return mismatch, char_positions, clusters


def open_image_cross_platform(path):
    """Opens an image using the default OS viewer."""
    try:
        if platform.system() == "Windows":
            os.startfile(path)
        elif platform.system() == "Darwin":
            subprocess.call(["open", path])
        else:
            subprocess.call(["xdg-open", path])
    except Exception as e:
        print(f"    [!] Could not open image automatically: {e}")


# ==============================================================================
# SEARCH LAYER — continuous invisible text stream
# ==============================================================================
# Why this works better than soft hyphens
# ----------------------------------------
# Soft hyphens (\xad) are *optional* break hints, not word joiners.  PDF
# viewers strip them before tokenising the text index, so a phrase that
# crosses a line boundary is still stored as two independent tokens and a
# cross-line search still fails.
#
# The approach below inserts the *entire document's OCR text* as a single,
# unbroken invisible string anchored to a real, on-page rectangle.  Because
# there are no inter-line boundaries inside that string the full-text index
# built by every common viewer (Adobe, Preview, Chrome, Firefox, Edge, …)
# sees one contiguous run of characters.  A search for any phrase — even one
# that straddles a line break or a page break — therefore succeeds as long as
# the phrase appears anywhere inside that run.
#
# Placement strategy
# ------------------
# We place the search-layer text on **page 0** only, inside a tiny 1 × 1 pt
# rectangle in the top-left corner of the page (coordinates 1,1 – 2,2).
# That keeps it well inside the page's MediaBox so PDF viewers never clip or
# discard it, yet the rectangle is so small that:
#   • render_mode=3 (invisible fill + invisible stroke) makes it visually
#     transparent, and
#   • even if a viewer somehow rendered it, the one-point bounding box means
#     zero visible pixels bleed into the document.
#
# Font size and morphing
# ----------------------
# We render at fontsize=0.1 and then apply a horizontal scale of 0.01 via
# morph, so the *logical* glyph advance is ~0.001 pt per character.  The
# entire stream therefore fits physically inside that 1 × 1 pt box while
# remaining a single PDF text object (one BT…ET block).  Keeping it as one
# text object is essential: PDF search engines tokenise at text-object
# boundaries, so splitting the stream into multiple insert_text calls would
# reintroduce the cross-segment gap problem.
#
# Separation from the selection layer
# ------------------------------------
# The existing char-cluster / full-line insertions (Strategies A & B) are
# *not* touched.  They stay exactly where they are and serve text selection
# and copy-paste.  The search layer is *additive* — it only improves
# find-in-document without altering anything else.

def insert_continuous_search_layer(
        doc: fitz.Document,
        all_detected_lines: list,
        transcriptions: dict,
        review_state: dict,
        font_key: str,
        custom_font_path: str,
) -> None:
    """
    Inserts a single invisible text object on page 0 that contains the
    complete, space-joined OCR text of the entire document in reading order
    (page order, then line order within each page).

    Parameters
    ----------
    doc              : open fitz.Document (will be modified in-place)
    all_detected_lines: list of line dicts produced by Pass 1 / Pass 3
    transcriptions   : dict mapping base_name → transcribed text
    review_state     : dict of user-accepted edits from the outlier review
    font_key         : "F0" (custom Tibetan font) or "helv"
    custom_font_path : path to the .ttf file, or "" if not available
    """
    # ------------------------------------------------------------------
    # 1.  Build the complete text stream in reading order
    # ------------------------------------------------------------------
    # We join lines with a space so that the last word of line N and the
    # first word of line N+1 are separated by exactly one space — matching
    # how a reader would type a cross-line search phrase.  Tibetan tsheg
    # (་) already acts as the word separator inside lines, so a plain
    # ASCII space between lines is sufficient.  Page transitions are also
    # joined with a single space so cross-page phrases work identically.
    text_parts: list[str] = []

    for line in all_detected_lines:
        p_num = line["page_num"]
        l_num = line["line_num"]
        base_name = f"page_{p_num + 1}_line_{l_num}"

        if base_name not in transcriptions:
            continue

        # Honour any user edits recorded during the outlier review pass
        text = transcriptions[base_name]
        if base_name in review_state:
            rs = review_state[base_name]
            if rs.get("action") == "edit" and rs.get("new_text"):
                text = rs["new_text"]

        # Strip soft hyphens that the old logic may have baked in; they
        # are not needed here and can confuse some tokenisers.
        text = text.replace("\xad", "")

        if text:
            text_parts.append(text)

    if not text_parts:
        print("[search-layer] No transcriptions found — search layer skipped.")
        return

    continuous_text = " ".join(text_parts)  # single unbroken string

    # ------------------------------------------------------------------
    # 2.  Choose anchor page and establish font on that page
    # ------------------------------------------------------------------
    anchor_page = doc[0]

    # Register the font on the anchor page if needed (harmless if already
    # registered; PyMuPDF deduplicates font resources internally).
    if font_key == "F0" and custom_font_path and os.path.exists(custom_font_path):
        anchor_page.insert_font(fontname="F0", fontfile=custom_font_path)

    # ------------------------------------------------------------------
    # 3.  Insert the continuous stream as a single invisible text object
    # ------------------------------------------------------------------
    # Anchor rectangle: 1 × 1 pt box at the very top-left of the page,
    # safely inside the MediaBox.
    anchor_rect = fitz.Rect(1.0, 1.0, 2.0, 2.0)

    # morph squashes the text horizontally so it physically fits in that
    # tiny box.  The exact scale does not matter for searchability — what
    # matters is render_mode=3 (invisible) and that the string is one
    # contiguous PDF text object with no line-breaking markup inside it.
    morph_origin = fitz.Point(anchor_rect.x0, anchor_rect.y1)
    compress_matrix = fitz.Matrix(0.01, 1.0)  # 1/100 horizontal scale

    anchor_page.insert_text(
        fitz.Point(anchor_rect.x0, anchor_rect.y1),
        continuous_text,
        fontsize=0.1,
        fontname=font_key,
        render_mode=3,  # invisible: no fill, no stroke
        morph=(morph_origin, compress_matrix),
    )

    char_count = len(continuous_text)
    print(
        f"[search-layer] Inserted continuous stream: {char_count} characters "
        f"across {len(text_parts)} lines on page 0."
    )


# ==============================================================================
# MAIN PROCESSING CORE
# ==============================================================================

def process_pdf_layout(pdf_path: str):
    if not os.path.exists(pdf_path):
        print(f"Error: Target file '{pdf_path}' does not exist.")
        sys.exit(1)

    doc = fitz.open(pdf_path)
    all_detected_lines = []
    page_pixmaps = {}

    print(f"[*] Starting Pass 1: Scanning {len(doc)} pages...")

    # --------------------------------------------------------------------------
    # PASS 1: SCANNING AND GEOMETRIC REGISTRATION
    # --------------------------------------------------------------------------
    for page_num in range(len(doc)):
        page = doc[page_num]
        scale_factor = 2.0
        pix = page.get_pixmap(matrix=fitz.Matrix(scale_factor, scale_factor))
        page_pixmaps[page_num] = pix

        img_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, pix.n))
        if pix.n >= 3:
            gray = np.dot(img_arr[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        else:
            gray = img_arr[..., 0]

        h, w = gray.shape
        is_black = gray < BLACK_THRESHOLD
        active_mask = np.zeros((h, w), dtype=bool)
        if h > 2 * EDGE_MARGIN and w > 2 * EDGE_MARGIN:
            active_mask[EDGE_MARGIN:h - EDGE_MARGIN, EDGE_MARGIN:w - EDGE_MARGIN] = True

        is_black_active = is_black & active_mask
        row_has_black = np.any(is_black_active, axis=1)

        vertical_chunks = []
        in_line_chunk = False
        start_row = -1

        for r in range(EDGE_MARGIN, h - EDGE_MARGIN):
            if row_has_black[r]:
                if not in_line_chunk:
                    in_line_chunk = True
                    start_row = r
            else:
                if in_line_chunk:
                    vertical_chunks.append((start_row, r))
                    in_line_chunk = False
        if in_line_chunk:
            vertical_chunks.append((start_row, h - EDGE_MARGIN))

        page_lines = []
        active_width = w - 2 * EDGE_MARGIN

        for start_r, end_r in vertical_chunks:
            col_has_black = np.any(is_black_active[start_r:end_r, :], axis=0)
            black_indices = np.where(col_has_black)[0]
            if len(black_indices) == 0: continue

            c_first, c_last = black_indices[0], black_indices[-1]
            is_uninterrupted = np.all(col_has_black[c_first:c_last + 1])

            if is_uninterrupted and ((c_last - c_first) > max(200, 0.4 * active_width)):
                page_lines.clear()
                continue

            runs = []
            in_run = False
            start_run = -1
            for c in range(EDGE_MARGIN, w - EDGE_MARGIN):
                if col_has_black[c]:
                    if not in_run:
                        in_run = True
                        start_run = c
                else:
                    if in_run:
                        runs.append((start_run, c))
                        in_run = False
            if in_run: runs.append((start_run, w - EDGE_MARGIN))

            valid_runs = [r for r in runs if (r[1] - r[0]) > ARTIFACT_WIDTH_LIMIT]
            if not valid_runs: continue

            merged_runs = []
            curr_start, curr_end = valid_runs[0]
            for next_start, next_end in valid_runs[1:]:
                if (next_start - curr_end) <= MAX_CHAR_GAP:
                    curr_end = next_end
                else:
                    merged_runs.append((curr_start, curr_end))
                    curr_start, curr_end = next_start, next_end
            merged_runs.append((curr_start, curr_end))

            primary_line_run = max(merged_runs, key=lambda x: x[1] - x[0])
            left_pos, right_pos = primary_line_run

            page_lines.append({
                "start_row": start_r,
                "end_row": end_r,
                "left_pos": left_pos,
                "right_pos": right_pos,
                "height": end_r - start_r,
                "width": right_pos - left_pos
            })

        for line_idx, line in enumerate(page_lines):
            line_data = line.copy()
            line_data["page_num"] = page_num
            line_data["line_num"] = line_idx + 1
            all_detected_lines.append(line_data)

    if not all_detected_lines:
        print("[-] Complete. No valid text lines detected.")
        return

    # --------------------------------------------------------------------------
    # PASS 2: EXTRACTION & CROPPING (Generates Local Files)
    # --------------------------------------------------------------------------
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"\n[*] Starting Pass 2: Generating line-cuts...")
        for line in all_detected_lines:
            p_num = line["page_num"]
            l_num = line["line_num"]
            new_right_pos = line["right_pos"] + 25

            pix = page_pixmaps[p_num]
            crop_rect = fitz.IRect(line["left_pos"], line["start_row"], new_right_pos, line["end_row"])
            line_pix = fitz.Pixmap(pix.colorspace, crop_rect, pix.alpha)
            line_pix.copy(pix, crop_rect)
            final_path = os.path.join(OUTPUT_DIR, f"page_{p_num + 1}_line_{l_num}.png")
            line_pix.save(final_path)
        print(f"[+] Line images cached to: './{OUTPUT_DIR}/'")
    else:
        print(f"\n[*] Pass 2: Cache directory './{OUTPUT_DIR}/' exists. Resuming...")

    # --------------------------------------------------------------------------
    # PASS 3: ADVANCED TEXT SEGMENTATION & INVISIBLE STREAM INJECTION
    # --------------------------------------------------------------------------
    if not os.path.exists(TRANSCRIPTIONS_FILE):
        print(f"\n[-] Skipping Pass 3: Transcription file '{TRANSCRIPTIONS_FILE}' not found.")
        doc.save(OUTPUT_PDF)
        return

    print(f"\n[*] Starting Pass 3: Character segmentation & text injection...")
    transcriptions = load_transcriptions(TRANSCRIPTIONS_FILE)

    # Load Review State for Outliers
    if os.path.exists(REVIEW_STATE_FILE):
        with open(REVIEW_STATE_FILE, 'r', encoding='utf-8') as f:
            review_state = json.load(f)
    else:
        review_state = {}

    if not CUSTOM_FONT_PATH or not os.path.exists(CUSTOM_FONT_PATH):
        print("\n[!] CRITICAL WARNING: No valid CUSTOM_FONT_PATH provided.")
        base_font = fitz.Font(fontname="helv")
        font_key = "helv"
    else:
        base_font = fitz.Font(fontfile=CUSTOM_FONT_PATH)
        font_key = "F0"

    for line_idx, line in enumerate(all_detected_lines):
        p_num = line["page_num"]
        l_num = line["line_num"]
        base_name = f"page_{p_num + 1}_line_{l_num}"

        if base_name not in transcriptions:
            continue

        transcription_text = transcriptions[base_name]
        page = doc[p_num]

        if font_key == "F0":
            page.insert_font(fontname="F0", fontfile=CUSTOM_FONT_PATH)

        pdf_y0 = line["start_row"] / 2.0
        pdf_y1 = line["end_row"] / 2.0
        rect_h = pdf_y1 - pdf_y0

        total_font_h = base_font.ascender - base_font.descender
        if total_font_h != 0:
            baseline_offset = rect_h * (base_font.ascender / total_font_h)
        else:
            baseline_offset = rect_h * 0.8

        img_path = os.path.join(OUTPUT_DIR, f"{base_name}.png")
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        mismatch = False
        char_positions = []

        if img is not None:
            img_h, img_w = img.shape
            _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)

            best_angle = get_best_rotation_angle(thresh)
            if best_angle != 0.0:
                center = (img_w // 2, img_h // 2)
                M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
                img = cv2.warpAffine(img, M, (img_w, img_h), flags=cv2.INTER_LINEAR, borderValue=255)
                thresh = cv2.warpAffine(thresh, M, (img_w, img_h), flags=cv2.INTER_NEAREST, borderValue=0)

            row_sums = np.sum(thresh, axis=1)
            max_row = np.argmax(row_sums)
            window_half = 2
            strip = thresh[max_row - window_half: max_row + window_half + 1, :]
            col_sums = np.sum(strip, axis=0)

            is_ink = col_sums > 0
            ink_segments = []
            in_segment = False
            start_col = 0

            for col in range(img_w):
                if is_ink[col] and not in_segment:
                    start_col = col
                    in_segment = True
                elif not is_ink[col] and in_segment:
                    ink_segments.append((start_col, col - 1))
                    in_segment = False
            if in_segment:
                ink_segments.append((start_col, img_w - 1))

            # --- OUTLIER REVIEW LOGIC ---
            mismatch, char_positions, clusters = evaluate_alignment(transcription_text, ink_segments)

            if mismatch:
                if base_name in review_state:
                    decision = review_state[base_name]
                    if decision["action"] == "edit":
                        transcription_text = decision["new_text"]
                        mismatch, char_positions, clusters = evaluate_alignment(transcription_text, ink_segments)
                else:
                    # Interactive Outlier Review Session
                    mismatch_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    cv2.line(mismatch_img, (0, max_row), (img_w, max_row), (0, 255, 0), 1)
                    for s_start, s_end in ink_segments:
                        cv2.line(mismatch_img, (s_start, 0), (s_start, img_h), (0, 0, 255), 1)
                        cv2.line(mismatch_img, (s_end, 0), (s_end, img_h), (255, 0, 0), 1)

                    total_expected = sum(get_expected_peaks(c) for c in group_tibetan_characters(transcription_text))
                    padded_img = cv2.copyMakeBorder(mismatch_img, 0, 40, 0, 0, cv2.BORDER_CONSTANT,
                                                    value=(255, 255, 255))
                    info_text = f"Expected: {total_expected} peaks | Detected: {len(ink_segments)} segments"
                    cv2.putText(padded_img, info_text, (10, img_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                    diag_path = os.path.join(MISMATCH_DIR, f"{base_name}_review.png")
                    cv2.imwrite(diag_path, padded_img)

                    print(f"\n[!] Outlier Mismatch Detected: {base_name}")
                    print(f"    Current Text: {transcription_text}")
                    print(f"    {info_text}")

                    # Automatically display the mismatching image chunk for user review
                    open_image_cross_platform(diag_path)

                    while True:
                        choice = input("    Action -> [A]ccept Fallback, [E]dit Text, [S]ave & Quit: ").strip().lower()
                        if choice == 'a':
                            review_state[base_name] = {"action": "fallback"}
                            break
                        elif choice == 'e':
                            new_text = input("    Enter corrected text: ").strip()
                            review_state[base_name] = {"action": "edit", "new_text": new_text}
                            transcription_text = new_text
                            mismatch, char_positions, clusters = evaluate_alignment(transcription_text, ink_segments)
                            if mismatch:
                                print("    [!] Still mismatched after edit. Will fall back to Strategy B.")
                            else:
                                print("    [✓] Edit perfectly aligned! Reverting to Strategy A.")
                            break
                        elif choice == 's':
                            with open(REVIEW_STATE_FILE, 'w', encoding='utf-8') as f:
                                json.dump(review_state, f, ensure_ascii=False, indent=4)
                            print(f"    [i] State saved to '{REVIEW_STATE_FILE}'. Exiting script.")
                            sys.exit(0)
        else:
            mismatch = True

        # ----------------------------------------------------------------------
        # STRATEGY A: SUCCESS PATH (Character-Cluster Level Injection)
        # ----------------------------------------------------------------------
        if not mismatch:
            for i, (cluster, start_x, end_x) in enumerate(char_positions):
                global_pdf_x0 = (line["left_pos"] + start_x) / 2.0
                global_pdf_x1 = (line["left_pos"] + end_x) / 2.0
                segment_width_pts = global_pdf_x1 - global_pdf_x0

                insert_point = fitz.Point(global_pdf_x0, pdf_y0 + baseline_offset)
                natural_width = base_font.text_length(cluster, fontsize=rect_h)
                scale_x = (segment_width_pts / natural_width) if natural_width > 0 else 1.0

                # No soft-hyphen needed — cross-line search is handled by
                # the continuous search layer inserted after this loop.
                stretch_matrix = fitz.Matrix(scale_x, 1.0)
                page.insert_text(
                    insert_point,
                    cluster,
                    fontsize=rect_h,
                    fontname=font_key,
                    render_mode=3,
                    morph=(insert_point, stretch_matrix)
                )

        # ----------------------------------------------------------------------
        # STRATEGY B: FALLBACK PATH (Full Line Width Level Morph Injection)
        # ----------------------------------------------------------------------
        else:
            pdf_x0 = line["left_pos"] / 2.0
            pdf_x1 = (line["right_pos"] + 20) / 2.0
            line_width_pts = pdf_x1 - pdf_x0

            insert_point = fitz.Point(pdf_x0, pdf_y0 + baseline_offset)
            natural_width = base_font.text_length(transcription_text, fontsize=rect_h)
            scale_x = (line_width_pts / natural_width) if natural_width > 0 else 1.0

            # No soft-hyphen needed — cross-line search is handled by
            # the continuous search layer inserted after this loop.
            stretch_matrix = fitz.Matrix(scale_x, 1.0)
            page.insert_text(
                insert_point,
                transcription_text,
                fontsize=rect_h,
                fontname=font_key,
                render_mode=3,
                morph=(insert_point, stretch_matrix)
            )

    # --------------------------------------------------------------------------
    # PASS 3 — PHASE 2: INSERT CONTINUOUS SEARCH LAYER
    # Runs once, after all per-line insertions are complete.  This single call
    # embeds the entire document text as one unbroken invisible string so that
    # searches crossing line and page boundaries always succeed.
    # --------------------------------------------------------------------------
    insert_continuous_search_layer(
        doc=doc,
        all_detected_lines=all_detected_lines,
        transcriptions=transcriptions,
        review_state=review_state,
        font_key=font_key,
        custom_font_path=CUSTOM_FONT_PATH,
    )

    doc.save(OUTPUT_PDF)
    doc.close()

    # Optional cleanup if script finishes completely
    if os.path.exists(REVIEW_STATE_FILE):
        print(f"\n[i] Note: {REVIEW_STATE_FILE} kept to remember reviewed states.")

    print(f"\n[✓] Finished. Searchable document saved as '{OUTPUT_PDF}'.")


if __name__ == "__main__":
    process_pdf_layout(TARGET_PDF)
