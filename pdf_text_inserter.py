import os
import sys
import platform
import subprocess
import shutil
import re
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

# Debugging & Validation Directories
DEBUG_DIR = "./debug_images"
MISMATCH_DIR = "./mismatches"

# Custom Font setup (CRITICAL for Tibetan script metrics)
CUSTOM_FONT_PATH = "TibetanFont.ttf"

# Extraction & Filtering Settings (Pass 1)
BLACK_THRESHOLD = 220
EDGE_MARGIN = 250
ARTIFACT_WIDTH_LIMIT = 10
MAX_CHAR_GAP = 100

# Outlier & Anomaly Detection Settings (Intermediary Phase)
OUTLIER_MULTIPLIER = 2.0
MIN_FILE_SIZE_KB = 5.0  # Files smaller than this will be flagged as size outliers

# Ensure validation folders exist
for folder in [DEBUG_DIR, MISMATCH_DIR]:
    os.makedirs(folder, exist_ok=True)


# ==============================================================================
# HELPER FUNCTIONS & TEXT SEGMENTATION ALGORITHMS
# ==============================================================================

def load_transcriptions(txt_path: str):
    """Loads the text mapped to specific image filenames."""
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
    """Identifies characters that should START a new visual cluster."""
    code = ord(char)
    if 0x0F40 <= code <= 0x0F6C:  # Base Consonants (ཀ to ཨ)
        return True
    if 0x0F00 <= code <= 0x0F14:  # Punctuation (Tsek, Shad, etc.)
        return True
    if 0x0F20 <= code <= 0x0F29:  # Numbers
        return True
    if 0x0F3A <= code <= 0x0F3F or code == 0x0F85:  # Brackets & signs
        return True
    if code < 0x0F00 or code > 0x0FFF:  # Spaces or non-Tibetan characters
        return True
    return False


def group_tibetan_characters(text: str):
    """Groups Tibetan Unicode strings into horizontal glyph units."""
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
    """Calculates how many visual ink peaks a character cluster occupies."""
    if not cluster:
        return 1
    if cluster.startswith('རྫ') or cluster.startswith('རྩ'):
        return 2

    base_char = cluster[0]
    if base_char in ['པ', 'ཕ', 'ཝ', 'ལ', 'མ', 'ས']:
        return 2
    elif base_char in ['ཡ', 'ཨ']:
        return 3
    return 1


def get_best_rotation_angle(thresh_img, min_angle=-3.0, max_angle=3.0, step=0.2) -> float:
    """Finds optimal layout angle optimizing row ink projection peaks."""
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


def open_image_file(file_path: str):
    """Opens an image asset natively using the operating system's default viewer."""
    try:
        sys_platform = platform.system().lower()
        if "darwin" in sys_platform:
            subprocess.Popen(["open", file_path])
        elif "windows" in sys_platform:
            os.startfile(os.path.abspath(file_path))
        elif "linux" in sys_platform:
            subprocess.Popen(["xdg-open", file_path])
    except Exception as e:
        print(f"[Warning] Could not auto-open image file: {e}")


# ==============================================================================
# INTERMEDIARY PHASE: ANOMALY SCANNING & MUTATION CORE
# ==============================================================================

def check_and_resolve_outliers(all_detected_lines):
    """Scans saved line image segments for anomalies and handles user mutation actions."""
    if not all_detected_lines:
        return []

    print(f"\n[*] Scanning {len(all_detected_lines)} pre-extracted images for geometric, ratio, and size metrics...")
    all_lines_metrics = []

    for idx, line in enumerate(all_detected_lines):
        p_num = line["page_num"]
        l_num = line["line_num"]
        path = os.path.join(OUTPUT_DIR, f"page_{p_num + 1}_line_{l_num}.png")

        try:
            pix = fitz.Pixmap(path)
            file_size_kb = os.path.getsize(path) / 1024.0
        except Exception as e:
            print(f"[Warning] Could not open or read image {path}: {e}")
            continue

        img_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, pix.n))

        if pix.n >= 3:
            gray = np.dot(img_arr[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
        else:
            gray = img_arr[..., 0]

        is_black = gray < BLACK_THRESHOLD
        black_count = np.sum(is_black)
        white_count = is_black.size - black_count
        wb_ratio = white_count / max(1, black_count)

        all_lines_metrics.append({
            "index": idx,
            "line_data": line,
            "original_path": path,
            "height": pix.height,
            "width": pix.width,
            "wb_ratio": wb_ratio,
            "file_size_kb": file_size_kb
        })

    if not all_lines_metrics:
        print("[-] No processable images loaded successfully.")
        return all_detected_lines

    # Calculate global statistical benchmarks
    heights = [l["height"] for l in all_lines_metrics]
    ratios = [l["wb_ratio"] for l in all_lines_metrics]

    median_height = np.median(heights)
    median_ratio = np.median(ratios)
    std_ratio = np.std(ratios)

    print(f"[+] Global Median Line Height: {median_height:.1f} px")
    print(f"[+] Global Median White-to-Black Density Ratio: {median_ratio:.2f} (Std Dev: {std_ratio:.2f})")

    # Flag outliers based on standard variations, height thresholds, and minimum file size
    outliers_to_check = []
    for idx, item in enumerate(all_lines_metrics):
        is_height_outlier = item["height"] >= (1.7 * median_height)
        is_ratio_outlier = False
        if std_ratio > 0:
            is_ratio_outlier = abs(item["wb_ratio"] - median_ratio) > (OUTLIER_MULTIPLIER * std_ratio)

        is_size_outlier = item["file_size_kb"] < MIN_FILE_SIZE_KB

        if is_height_outlier or is_ratio_outlier or is_size_outlier:
            outliers_to_check.append((idx, item, is_height_outlier, is_ratio_outlier, is_size_outlier))

    total_outliers = len(outliers_to_check)
    actions = {}

    if total_outliers > 0:
        print(f"\n[*] Found {total_outliers} anomalies to inspect.")
        for k, (idx, item, is_h, is_r, is_s) in enumerate(outliers_to_check):
            line = item["line_data"]
            outliers_left = total_outliers - k
            print(f"\n--- [Outliers Remaining to Check: {outliers_left}] ---")
            print(f"-> File: page_{line['page_num'] + 1}_line_{line['line_num']}.png")

            if is_h:
                print(f"   [!] Height Flag: Height is {item['height']} px (Global normal: {median_height:.1f} px)")
            if is_r:
                print(
                    f"   [!] Density Variance Flag: White/Black Ratio is {item['wb_ratio']:.2f} (Global normal: {median_ratio:.2f})")
            if is_s:
                print(
                    f"   [!] Small File Size Flag: File is only {item['file_size_kb']:.2f} KB (Minimum configured threshold: {MIN_FILE_SIZE_KB:.1f} KB)")

            # Automatically display the image to your system's default viewer
            open_image_file(item["original_path"])

            while True:
                user_choice = input("Select Action -> [k]eep, [d]iscard, [s]plit [N] (e.g., 's 3'): ").strip().lower()
                parts = user_choice.split()
                if not parts:
                    continue

                cmd = parts[0]

                if cmd in ['k', 'keep']:
                    actions[idx] = {"action": "keep"}
                    break
                elif cmd in ['d', 'discard']:
                    actions[idx] = {"action": "discard"}
                    break
                elif cmd in ['s', 'split']:
                    num_splits = 2
                    if len(parts) > 1 and parts[1].isdigit():
                        num_splits = int(parts[1])
                        if num_splits < 2:
                            num_splits = 2
                    actions[idx] = {"action": "split", "parts": num_splits}
                    break
                else:
                    print(
                        "Invalid option. Please input 'k', 'd', or 's', optionally followed by a number (e.g., 's 3').")
    else:
        print("\n[+] No layout anomalies or ratio outliers detected.")

    # Mutate layout and re-crop structure according to instructions
    processed_lines = []
    for idx, item in enumerate(all_lines_metrics):
        action_data = actions.get(idx, {"action": "keep"})
        action = action_data["action"]
        line = item["line_data"]

        if action == "discard":
            continue

        elif action == "split":
            parts_count = action_data.get("parts", 2)
            pix = fitz.Pixmap(item["original_path"])
            img_arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape((pix.height, pix.width, pix.n))
            if pix.n >= 3:
                gray = np.dot(img_arr[..., :3], [0.2989, 0.5870, 0.1140]).astype(np.uint8)
            else:
                gray = img_arr[..., 0]
            is_black = gray < BLACK_THRESHOLD

            h, w = gray.shape
            row_black_counts = [np.sum(is_black[r, :]) for r in range(h)]

            split_points = [0]  # Top boundary
            search_radius = int(h / (parts_count * 2.5))

            for i in range(1, parts_count):
                expected_y = int(h * (i / parts_count))
                search_start = max(split_points[-1] + 5, expected_y - search_radius)
                search_end = min(h - 5, expected_y + search_radius)

                if search_end > search_start:
                    local_min_idx = np.argmin(row_black_counts[search_start:search_end])
                    split_row = search_start + local_min_idx
                else:
                    split_row = expected_y

                split_points.append(split_row)

            split_points.append(h)  # Bottom boundary

            # Slice image and generate geometric shifts for downstream PDF mapping synchronization
            for i in range(parts_count):
                y_start = split_points[i]
                y_end = split_points[i + 1]

                if y_end > y_start:
                    rect = fitz.IRect(0, y_start, w, y_end)
                    pix_slice = fitz.Pixmap(pix.colorspace, rect, pix.alpha)
                    pix_slice.copy(pix, rect)

                    # Recalculate layout context fields dynamically
                    new_line_data = line.copy()
                    new_line_data["start_row"] = line["start_row"] + y_start
                    new_line_data["end_row"] = line["start_row"] + y_end
                    new_line_data["height"] = y_end - y_start

                    processed_lines.append({
                        "page_num": line["page_num"],
                        "pixmap": pix_slice,
                        "line_data": new_line_data
                    })
        else:  # keep
            pix = fitz.Pixmap(item["original_path"])
            processed_lines.append({
                "page_num": line["page_num"],
                "pixmap": pix,
                "line_data": line.copy()
            })

    print("\n[*] Deleting older assets and updating cleanly sequential sequences...")
    for item in all_lines_metrics:
        if os.path.exists(item["original_path"]):
            try:
                os.remove(item["original_path"])
            except Exception as e:
                print(f"[Warning] Could not remove old file {item['original_path']}: {e}")

    # Re-apply strict consecutive line numbering indices per page context
    updated_detected_lines = []
    page_counters = {}
    for item in processed_lines:
        p = item["page_num"]
        if p not in page_counters:
            page_counters[p] = 1
        l = page_counters[p]
        page_counters[p] += 1

        final_line_data = item["line_data"]
        final_line_data["line_num"] = l
        updated_detected_lines.append(final_line_data)

        new_filename = f"page_{p + 1}_line_{l}.png"
        new_path = os.path.join(OUTPUT_DIR, new_filename)
        item["pixmap"].save(new_path)

    print(f"[+] Complete! Processed sequence elements rewritten cleanly inside './{OUTPUT_DIR}/'.")
    return updated_detected_lines


# ==============================================================================
# MAIN PROCESSING CORE
# ==============================================================================

def process_pdf_layout(pdf_path: str):
    """Performs extraction, structural filtering, outlier resolution, and text injection."""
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
        scale_factor = 2.0  # Extract high-res pixmaps for processing accuracy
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

            if len(black_indices) == 0:
                continue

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
            if in_run:
                runs.append((start_run, w - EDGE_MARGIN))

            valid_runs = [r for r in runs if (r[1] - r[0]) > ARTIFACT_WIDTH_LIMIT]
            if not valid_runs:
                continue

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

    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)

    # --------------------------------------------------------------------------
    # PASS 2: EXTRACTION & CROPPING (Generates Local Files)
    # --------------------------------------------------------------------------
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

    # --------------------------------------------------------------------------
    # INTERMEDIARY STEP: RUN ANOMALY VERIFICATION AND CORRECTION
    # --------------------------------------------------------------------------
    all_detected_lines = check_and_resolve_outliers(all_detected_lines)

    # --------------------------------------------------------------------------
    # PASS 3: ADVANCED TEXT SEGMENTATION & INVISIBLE STREAM INJECTION
    # --------------------------------------------------------------------------
    if not os.path.exists(TRANSCRIPTIONS_FILE):
        print(f"\n[-] Skipping Pass 3: Transcription file '{TRANSCRIPTIONS_FILE}' not found.")
        doc.save(OUTPUT_PDF)
        doc.close()
        return

    print(f"\n[*] Starting Pass 3: Character segmentation & text injection from '{TRANSCRIPTIONS_FILE}'...")
    transcriptions = load_transcriptions(TRANSCRIPTIONS_FILE)

    # Global font structure fallback initialization
    if not CUSTOM_FONT_PATH or not os.path.exists(CUSTOM_FONT_PATH):
        print("\n[!] CRITICAL WARNING: No valid CUSTOM_FONT_PATH provided.")
        print("    Script defaulting to Helvetica. Complex scripts will break copy/paste transformations!\n")
        base_font = fitz.Font(fontname="helv")
        font_key = "helv"
    else:
        base_font = fitz.Font(fontfile=CUSTOM_FONT_PATH)
        font_key = "F0"

    for line in all_detected_lines:
        p_num = line["page_num"]
        l_num = line["line_num"]
        base_name = f"page_{p_num + 1}_line_{l_num}"

        if base_name not in transcriptions:
            continue

        transcription_text = transcriptions[base_name]
        page = doc[p_num]

        # Load font metadata onto the page canvas context
        if font_key == "F0":
            page.insert_font(fontname="F0", fontfile=CUSTOM_FONT_PATH)

        # Convert 2x image pixels back to 1x PDF Points for baseline calculation
        pdf_y0 = line["start_row"] / 2.0
        pdf_y1 = line["end_row"] / 2.0
        rect_h = pdf_y1 - pdf_y0

        # Calculate exact font baseline offset metrics
        total_font_h = base_font.ascender - base_font.descender
        if total_font_h != 0:
            baseline_offset = rect_h * (base_font.ascender / total_font_h)
        else:
            baseline_offset = rect_h * 0.8

        # Re-fetch local generated image segment to perform computer vision validation
        img_path = os.path.join(OUTPUT_DIR, f"{base_name}.png")
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        mismatch = False
        char_positions = []

        if img is not None:
            img_h, img_w = img.shape
            _, thresh = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)

            # Apply Horizontal Alignment / Deskew correction
            best_angle = get_best_rotation_angle(thresh)
            if best_angle != 0.0:
                center = (img_w // 2, img_h // 2)
                M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
                img = cv2.warpAffine(img, M, (img_w, img_h), flags=cv2.INTER_LINEAR, borderValue=255)
                thresh = cv2.warpAffine(thresh, M, (img_w, img_h), flags=cv2.INTER_NEAREST, borderValue=0)

            # Detect visual layout anchor lines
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

            clusters = group_tibetan_characters(transcription_text)
            segment_idx = 0

            # Map structural textual units to visual graphic peak structures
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
        else:
            mismatch = True

        # ----------------------------------------------------------------------
        # STRATEGY A: SUCCESS PATH (Character-Cluster Level Injection)
        # ----------------------------------------------------------------------
        if not mismatch:
            debug_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            cv2.line(debug_img, (0, max_row), (img_w, max_row), (0, 255, 0), 1)
            for cluster, start_x, end_x in char_positions:
                cv2.line(debug_img, (start_x, 0), (start_x, img_h), (0, 0, 255), 1)
                cv2.line(debug_img, (end_x, 0), (end_x, img_h), (255, 0, 0), 1)
            cv2.imwrite(os.path.join(DEBUG_DIR, f"{base_name}_debug.png"), debug_img)

            for cluster, start_x, end_x in char_positions:
                global_pdf_x0 = (line["left_pos"] + start_x) / 2.0
                global_pdf_x1 = (line["left_pos"] + end_x) / 2.0
                segment_width_pts = global_pdf_x1 - global_pdf_x0

                insert_point = fitz.Point(global_pdf_x0, pdf_y0 + baseline_offset)
                natural_width = base_font.text_length(cluster, fontsize=rect_h)

                if natural_width > 0:
                    scale_x = segment_width_pts / natural_width
                else:
                    scale_x = 1.0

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
            print(f"[!] Alignment mismatch inside {base_name}. Falling back to full line width tracking.")

            if img is not None:
                mismatch_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                cv2.line(mismatch_img, (0, max_row), (img_w, max_row), (0, 255, 0), 1)
                for s_start, s_end in ink_segments:
                    cv2.line(mismatch_img, (s_start, 0), (s_start, img_h), (0, 0, 255), 1)
                    cv2.line(mismatch_img, (s_end, 0), (s_end, img_h), (255, 0, 0), 1)
                total_expected_peaks = sum(get_expected_peaks(c) for c in clusters) if 'clusters' in locals() else 0
                total_detected = len(ink_segments)
                padded_img = cv2.copyMakeBorder(mismatch_img, 0, 40, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                info_text = f"Fallback Applied! Expected: {total_expected_peaks} peaks | Detected: {total_detected} segments"
                cv2.putText(padded_img, info_text, (10, img_h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
                cv2.imwrite(os.path.join(MISMATCH_DIR, f"{base_name}_fallback_diagnostic.png"), padded_img)

            pdf_x0 = line["left_pos"] / 2.0
            pdf_x1 = (line["right_pos"] + 20) / 2.0
            line_width_pts = pdf_x1 - pdf_x0

            insert_point = fitz.Point(pdf_x0, pdf_y0 + baseline_offset)
            natural_width = base_font.text_length(transcription_text, fontsize=rect_h)

            if natural_width > 0:
                scale_x = line_width_pts / natural_width
            else:
                scale_x = 1.0

            stretch_matrix = fitz.Matrix(scale_x, 1.0)
            page.insert_text(
                insert_point,
                transcription_text,
                fontsize=rect_h,
                fontname=font_key,
                render_mode=3,  # Invisible text layer mask
                morph=(insert_point, stretch_matrix)
            )

    doc.save(OUTPUT_PDF)
    doc.close()
    print(f"\n[✓] Finished. Searchable document saved as '{OUTPUT_PDF}'.")


if __name__ == "__main__":
    process_pdf_layout(TARGET_PDF)
