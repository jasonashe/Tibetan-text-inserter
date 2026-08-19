import os
import re


def process_transcriptions(input_path):
    if not os.path.exists(input_path):
        print(f"Error: Input file '{input_path}' not found.")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        # Read and clean lines, removing completely empty lines
        lines = [line.strip() for line in f if line.strip()]

    pages = {}
    current_page_num = None
    current_content_lines = []

    i = 0
    while i < len(lines):
        line = lines[i]

        # 1. Detect when a new page starts via a line starting with a digit
        if line[0] in "1234567890":
            # Save the accumulated content of the previous page before moving on
            if current_page_num is not None and current_content_lines:
                pages[current_page_num] = current_content_lines
                current_content_lines = []

            # Dynamically extract the page number from the line
            match = re.search(r'\d+', line)
            if match:
                current_page_num = int(match.group())
            else:
                current_page_num = (current_page_num + 1) if current_page_num is not None else 1

            # Skip everything in this header zone until we pass the Tibetan heading
            i += 1
            while i < len(lines) and lines[i] != "སྡེ་བདུན་ཡིད་ཀྱི་མུན་སེལ།":
                i += 1  # This effectively discards "the text above the heading"

            i += 1  # Skip the heading line itself

            # Safety check: If the page number appears right AFTER the heading instead
            if i < len(lines) and lines[i][0].isdigit():
                match = re.search(r'\d+', lines[i])
                if match:
                    current_page_num = int(match.group())
                i += 1
            continue

        # 2. Fallback: If we hit the heading directly without a leading digit line
        if line == "སྡེ་བདུན་ཡིད་ཀྱི་མུན་སེལ།":
            if current_page_num is not None and current_content_lines:
                pages[current_page_num] = current_content_lines
                current_content_lines = []

            current_page_num = (current_page_num + 1) if current_page_num is not None else 1
            i += 1

            if i < len(lines) and lines[i][0].isdigit():
                match = re.search(r'\d+', lines[i])
                if match:
                    current_page_num = int(match.group())
                i += 1
            continue

        # 3. Collect legitimate content lines
        if current_page_num is not None:
            current_content_lines.append(line)

        i += 1

    # Save the very last page processed by the loop
    if current_page_num is not None and current_content_lines:
        pages[current_page_num] = current_content_lines

    # find the number of line_images that are in the folder extracted_lines
    try:
        extracted_line_list = os.listdir("/Users/tegchok/TextInserter/extracted_lines")

    except:
        pass

    # --- Line Adjustment Phase ---
    # Enforce the strict 19 lines per page requirement
    for page_num in sorted(pages.keys()):
        page_lines = pages[page_num]

        try:
            page_line_images_num = 0
            for line_image_name in extracted_line_list:
                if f"page_{page_num - 1}" in line_image_name:
                    page_line_images_num += 1

            max_lines = page_line_images_num
        except:
            max_lines = 19 + page_lines.count("༽")

        if len(page_lines) > max_lines:
            print(f"expected:{max_lines}, found {len(page_lines)}. {page_lines[0]}")
            print(f"Page {page_num} has overflow ({len(page_lines)} lines). Adjusting...")
            print("---")

        while len(page_lines) > max_lines:
            break
            # Find the shortest line that has a line above it (index >= 1)
            shortest_idx = 1
            min_len = len(page_lines[1])

            for idx in range(2, len(page_lines)):
                if len(page_lines[idx]) < min_len:
                    min_len = len(page_lines[idx])
                    shortest_idx = idx

            # Append the shortest line to the one directly above it
            page_lines[shortest_idx - 1] += page_lines[shortest_idx]
            # Remove the merged line from the pool
            page_lines.pop(shortest_idx)

    # --- Writing Output Phase ---
    # Save to the exact specified format "page_4_line_3:transcribed text"
    final_lines = ""
    for page_num in sorted(pages.keys()):
        for line_idx, line_text in enumerate(pages[page_num], start=1):
            final_lines += f"page_{page_num - 1}_line_{line_idx}|{line_text}\n"

    return final_lines


# Execute the processing function
if __name__ == "__main__":
    # Create output directory if it doesn't exist
    os.makedirs("gemini_output", exist_ok=True)

    final_transcriptions_file = ''

    file_list = []
    for file in os.listdir("gemini_output"):
        if file.endswith(".txt"):
            if not file[0].isdigit():
                continue

            if not file_list:
                file_list.append(file)

            for index in range(len(file_list)):
                if int(file_list[index].split("-")[0]) < int(file.split("-")[0]):
                    file_list.insert(index, file)
                    break
            else:
                if file not in file_list:
                    file_list.append(file)

    file_list.reverse()
    for file in file_list:
        if not file[0].isdigit():
            continue

        final_transcriptions_file += process_transcriptions("gemini_output/" + file)

    with open("final_transcriptions_file", "w", encoding="utf-8") as f:
        f.write(final_transcriptions_file)
