
import os
import re
import sys

import chromadb
import pymupdf

import config
import llm


# ==========================================
# 2. TEXT BLOCK UTILITIES
# ==========================================

def clean_block_text(text):
    """Clean text without joining words that were split across lines."""
    text = text or ""

    text = re.sub(r"-\s*\n\s*", "-", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


def _normalize_for_repeat(text):
    text = re.sub(r"\d+", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def _in_margin(block, page_height):
    return (
        block[3] < 0.12 * page_height
        or block[1] > 0.92 * page_height
    )


def find_repeated_margin_texts(document):
    """Detect headers and footers that repeat across several pages."""

    if len(document) < 4:
        return set()

    counts = {}

    for page in document:

        height = page.rect.height
        seen_on_page = set()

        for block in page.get_text("blocks"):

            if block[6] != 0 or not block[4].strip():
                continue

            if not _in_margin(block, height):
                continue

            key = _normalize_for_repeat(
                clean_block_text(block[4])
            )

            if key and key not in seen_on_page:
                seen_on_page.add(key)
                counts[key] = counts.get(key, 0) + 1

    minimum = max(3, int(0.4 * len(document)))

    return {
        key for key, count in counts.items()
        if count >= minimum
    }


# ==========================================
# 3. COLUMN DETECTION AND READING ORDER
# ==========================================

def is_two_column(items, page_width):
    """
    Detect two-column pages from the horizontal position of blocks
    and their vertical overlap.

    Older PyMuPDF versions return one block per paragraph, newer ones one
    block per line, so two rules are used: (1) a tall left block next to a
    tall right block, or (2) several text lines on both sides that sit
    next to each other.
    """

    mid = page_width / 2
    margin = 0.04 * page_width
    min_line_width = 0.2 * page_width

    left_blocks = []
    right_blocks = []
    left_lines = []
    right_lines = []

    for item in items:

        x0, y0, x1, y1 = item[:4]
        block_width = x1 - x0
        block_height = y1 - y0
        center_x = (x0 + x1) / 2

        # Ignore full-width blocks.
        if block_width > 0.68 * page_width:
            continue

        side = (
            "left" if center_x < mid - margin
            else "right" if center_x > mid + margin
            else None
        )

        if side is None:
            continue

        if block_width >= min_line_width:
            (left_lines if side == "left" else right_lines).append(item)

        # Rule 1 ignores blocks that are too short to be paragraphs.
        if block_height >= 15:
            (left_blocks if side == "left" else right_blocks).append(item)

    for left in left_blocks:

        for right in right_blocks:

            vertical_overlap = (
                min(left[3], right[3])
                - max(left[1], right[1])
            )

            if vertical_overlap >= 10:
                return True

    if len(left_lines) >= 4 and len(right_lines) >= 4:

        aligned = sum(
            1
            for left in left_lines
            if any(
                min(left[3], right[3]) - max(left[1], right[1]) >= 5
                for right in right_lines
            )
        )

        return aligned >= 3

    return False


def merge_lines(items):
    """
    Merge consecutive single-line blocks of the same column into paragraphs,
    so that the result does not depend on how PyMuPDF splits blocks.
    """

    items = sorted(items, key=lambda item: (item[1], item[0]))
    used = [False] * len(items)
    merged = []

    for index, first in enumerate(items):

        if used[index]:
            continue

        used[index] = True
        x0, y0, x1, y1, text = first
        line_height = max(y1 - y0, 8)

        while True:

            found = None

            for j in range(index + 1, len(items)):

                if used[j]:
                    continue

                cx0, cy0, cx1, cy1, ctext = items[j]
                gap = cy0 - y1

                # Items are sorted by y: nothing further down can be adjacent.
                if gap > 0.7 * line_height:
                    break

                if gap < -2:
                    continue

                overlap = min(x1, cx1) - max(x0, cx0)

                if overlap < 0.5 * (cx1 - cx0) or abs(cx0 - x0) > 25:
                    continue

                found = j
                break

            if found is None:
                break

            used[found] = True
            cx0, cy0, cx1, cy1, ctext = items[found]
            text = f"{text} {ctext}"
            x0, x1, y1 = min(x0, cx0), max(x1, cx1), max(y1, cy1)
            line_height = max(cy1 - cy0, 8)

        text = re.sub(r"(\w)-\s+(?=[a-z])", r"\1-", text)
        merged.append((x0, y0, x1, y1, text))

    return merged


def order_blocks(items, page_width):
    """
    Order text blocks for reading.

    One column:
        Top to bottom.

    Two columns:
        Full-width blocks first, acting as separators.
        Then the left column from top to bottom.
        Then the right column from top to bottom.
    """

    if not items:
        return []

    if not is_two_column(items, page_width):
        return sorted(
            items,
            key=lambda item: (round(item[1]), item[0])
        )

    mid = page_width / 2
    ordered = []

    left_blocks = []
    right_blocks = []

    def flush_columns():

        ordered.extend(
            sorted(left_blocks, key=lambda item: (item[1], item[0]))
        )

        ordered.extend(
            sorted(right_blocks, key=lambda item: (item[1], item[0]))
        )

        left_blocks.clear()
        right_blocks.clear()

    for item in sorted(items, key=lambda item: (item[1], item[0])):

        x0, y0, x1, y1 = item[:4]

        block_width = x1 - x0
        center_x = (x0 + x1) / 2

        # Blocks that span almost the whole page.
        is_full_width = block_width >= 0.68 * page_width

        # Titles centered on the page.
        is_center_heading = (
            0.35 * page_width <= block_width < 0.68 * page_width
            and abs(center_x - mid) <= 0.07 * page_width
        )

        if is_full_width or is_center_heading:

            flush_columns()
            ordered.append(item)

        elif center_x < mid:

            left_blocks.append(item)

        else:

            right_blocks.append(item)

    flush_columns()

    return ordered


# ==========================================
# 4. TABLE EXTRACTION
# ==========================================

def clean_cell(cell):

    if cell is None:
        return ""

    cell = re.sub(r"\s*\n\s*", " ", str(cell))
    cell = re.sub(
        r"(\w)-\s+(?=[a-z])",
        r"\1-",
        cell
    )

    return re.sub(r"\s+", " ", cell).strip()


def looks_like_table(rows):

    if len(rows) < 2:
        return False

    cells = [cell for row in rows for cell in row]
    filled = [cell for cell in cells if cell]

    if not filled:
        return False

    if len(filled) / max(1, len(cells)) < 0.6:
        return False

    if max(len(cell) for cell in filled) > 120:
        return False

    if sum(len(cell) for cell in filled) / len(filled) > 45:
        return False

    return any(
        re.search(r"\d", cell)
        for cell in filled
    )


def normalize_caption(caption):

    caption = re.sub(
        r"\s+",
        " ",
        caption or ""
    ).strip()

    return re.sub(
        r"^(Tabel|Table)\s+(\d+)\s*[.:]\s*",
        r"\1 \2 - ",
        caption,
        flags=re.IGNORECASE
    )


def table_to_text(rows, caption=""):

    rows = [
        [clean_cell(cell) for cell in row]
        for row in rows
    ]

    rows = [
        row for row in rows
        if any(row)
    ]

    if len(rows) < 2:
        return ""

    prefix = normalize_caption(caption) or "Table"

    header_idx = 0

    for index, row in enumerate(rows[:-1]):

        if all(row):
            header_idx = index
            break

    header = rows[header_idx]
    data = rows[header_idx + 1:]

    lines = []

    for row in data:

        label = row[0] if row else ""

        pairs = [
            f"{header_cell} {value}"
            for header_cell, value in zip(header[1:], row[1:])
            if header_cell and value
        ]

        if not label and not pairs:
            continue

        if pairs:

            key = (
                f"{header[0]} {label}".strip()
                if header[0]
                else label
            )

            lines.append(
                f"{prefix}: {key}: {'; '.join(pairs)}."
            )

        else:

            lines.append(
                f"{prefix}: {' | '.join(cell for cell in row if cell)}."
            )

    return "\n".join(lines)


def _is_caption_text(text):

    return bool(
        re.match(
            r"^(tabel|table)\s+\d+",
            text.strip(),
            re.IGNORECASE
        )
    )


def find_caption(bbox, text_blocks, exclude=()):

    x0, y0, x1, y1 = bbox
    best = None

    for block in text_blocks:

        text = clean_block_text(block[4])

        if not _is_caption_text(text) or text in exclude:
            continue

        above = y0 - block[3]
        below = block[1] - y1

        # Table captions normally sit above the table. A caption below it
        # may belong to the next table, so it only wins when nothing is above.
        if -5 <= above <= 70:
            distance = abs(above)

        elif -5 <= below <= 70:
            distance = abs(below) + 100

        else:
            continue

        if best is None or distance < best[0]:
            best = (distance, text)

    return best[1] if best else ""


def _overlap(a, b):

    return not (
        a[2] <= b[0]
        or b[2] <= a[0]
        or a[3] <= b[1]
        or b[3] <= a[1]
    )


def _inside(block, bbox, pad=2):

    center_x = (block[0] + block[2]) / 2
    center_y = (block[1] + block[3]) / 2

    return (
        bbox[0] - pad <= center_x <= bbox[2] + pad
        and bbox[1] - pad <= center_y <= bbox[3] + pad
    )


def _junk_row(row):
    """Rows made of placeholder cells (an artefact of ruled-table detection)."""
    cells = [cell for cell in row if cell]

    if not cells:
        return True

    return any(re.fullmatch(r"Col\d+", cell) for cell in cells)


def _clean_rows(rows):
    """Drop empty/placeholder rows and header rows repeated by the detector."""
    cleaned = []

    for row in rows:

        if _junk_row(row):
            continue

        first = row[0] if row else ""

        if (
            cleaned
            and first
            and first == cleaned[-1][0]
            and not re.search(r"\d", first)
        ):
            continue

        cleaned.append(row)

    return cleaned


def _data_row_count(rows):
    """
    Number of well-formed rows: at least two cells and 80% or more filled.
    Header fragments spread over several half-empty rows do not count.
    """
    count = 0

    for row in _clean_rows(rows):

        filled = sum(1 for cell in row if cell)

        if filled >= 2 and filled / max(1, len(row)) >= 0.8:
            count += 1

    return count


def _tables_from_strategy(page, text_blocks, strategy, used_captions):
    """Return table candidates found with one PyMuPDF strategy ('lines' or 'text')."""

    try:
        finder = page.find_tables(strategy=strategy)
    except Exception:
        return []

    candidates = []

    for table in getattr(finder, "tables", []):

        try:
            rows = [
                [clean_cell(cell) for cell in row]
                for row in table.extract()
            ]
            bbox = tuple(table.bbox)
        except Exception:
            continue

        if not looks_like_table(rows):
            continue

        caption = find_caption(bbox, text_blocks, exclude=used_captions)

        # Borderless detection ('text') is noisy, so it needs a caption.
        if strategy == "text" and not caption:
            continue

        candidates.append({
            "bbox": bbox,
            "rows": rows,
            "caption": caption,
            "strategy": strategy,
            "quality": _data_row_count(rows),
        })

    return candidates


def find_page_tables(page, text_blocks):
    """
    Extract tables with both PyMuPDF strategies and keep the better
    result for each table.

    'text' gives clean headers for borderless tables (common in journals);
    'lines' is more complete when the table has ruling lines or when the
    borderless detection merges rows. Ties go to 'text'.
    """

    if not hasattr(page, "find_tables"):
        return []

    used_captions = set()

    text_found = _tables_from_strategy(page, text_blocks, "text", used_captions)
    text_found.sort(key=lambda item: item["bbox"][1])

    # Reserve the captions already matched so that 'lines' candidates
    # cannot steal the caption of a neighbouring table.
    for item in text_found:
        used_captions.add(item["caption"])

    line_found = _tables_from_strategy(page, text_blocks, "lines", set())
    line_found.sort(key=lambda item: item["bbox"][1])

    chosen = []
    used_lines = set()

    for candidate in text_found:

        best = candidate

        for index, other in enumerate(line_found):

            if _overlap(candidate["bbox"], other["bbox"]):

                used_lines.add(index)

                if other["quality"] > candidate["quality"]:
                    best = other

        chosen.append(best)

    for index, other in enumerate(line_found):

        if index not in used_lines:
            chosen.append(other)

    found = []

    for candidate in chosen:

        text = table_to_text(
            _clean_rows(candidate["rows"]),
            candidate["caption"]
        )

        if not text:
            continue

        if any(
            _overlap(candidate["bbox"], existing["bbox"])
            for existing in found
        ):
            continue

        found.append({
            "bbox": candidate["bbox"],
            "text": text,
            "caption": candidate["caption"],
            "strategy": candidate["strategy"]
        })

    return found


# ==========================================
# 5. TEXT EXTRACTION PER PAGE
# ==========================================

def extract_page_text(page, repeated=frozenset()):

    height = page.rect.height
    width = page.rect.width

    blocks = [
        block
        for block in page.get_text("blocks")
        if block[6] == 0 and block[4].strip()
    ]

    tables = find_page_tables(
        page,
        blocks
    )

    items = []

    captions = {
        table["caption"]
        for table in tables
        if table["caption"]
    }

    # The band between a caption and its table holds caption continuation
    # lines such as "(%)"; they belong to the table, not to the body text.
    bands = []

    for table in tables:

        if not table["caption"]:
            continue

        for block in blocks:

            if clean_block_text(block[4]) == table["caption"]:

                x0, y0, x1, y1 = table["bbox"]

                bands.append((x0 - 5, block[3], x1 + 5, y0))
                break

    # Regular text.
    for block in blocks:

        if any(
            _inside(block, table["bbox"])
            for table in tables
        ):
            continue

        if any(_inside(block, band, pad=0) for band in bands):
            continue

        text = clean_block_text(block[4])

        if text in captions:
            continue

        if _in_margin(block, height):

            if re.fullmatch(r"\d+", text):
                continue

            if _normalize_for_repeat(text) in repeated:
                continue

        if text:

            items.append((
                block[0],
                block[1],
                block[2],
                block[3],
                text
            ))

    items = merge_lines(items)

    # Add tables as text blocks.
    for table in tables:

        x0, y0, x1, y1 = table["bbox"]

        items.append((
            x0,
            y0,
            x1,
            y1,
            table["text"]
        ))

    ordered = order_blocks(
        items,
        width
    )

    return "\n\n".join(
        item[4]
        for item in ordered
    )


def extract_text_from_pdf(pdf_path):

    if not os.path.exists(pdf_path):

        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    pages = []

    with pymupdf.open(pdf_path) as document:

        repeated = find_repeated_margin_texts(
            document
        )

        for page_number, page in enumerate(
            document,
            start=1
        ):

            text = extract_page_text(
                page,
                repeated
            )

            if text.strip():

                pages.append({
                    "page": page_number,
                    "text": text
                })

    return pages


# ==========================================
# 6. TEXT CHUNKING
# ==========================================

def chunk_text(text, chunk_size=1000, overlap=80):
    """
    Split text into sentence-based chunks.
    The overlap only uses whole sentences that fit within the overlap limit.
    """

    if not text or not text.strip():
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be >= 0 and smaller than chunk_size."
        )

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    units = []

    for paragraph in paragraphs:

        sentences = re.split(
            r"(?<=[.!?])\s+",
            paragraph
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            # Short sentences are kept whole.
            if len(sentence) <= chunk_size:

                units.append(sentence)
                continue

            # Long sentences are split by words.
            words = sentence.split()
            current = ""

            for word in words:

                candidate = (
                    f"{current} {word}".strip()
                )

                if len(candidate) <= chunk_size:

                    current = candidate

                else:

                    if current:
                        units.append(current)

                    current = word

            if current:
                units.append(current)

    chunks = []
    current_units = []
    current_length = 0

    for unit in units:

        separator = 1 if current_units else 0

        new_length = (
            current_length
            + separator
            + len(unit)
        )

        if new_length <= chunk_size:

            current_units.append(unit)
            current_length = new_length
            continue

        # Save the previous chunk.
        if current_units:

            chunks.append(
                "\n".join(current_units)
            )

        # Use whole sentences as the overlap.
        overlap_units = []
        overlap_length = 0

        if overlap > 0:

            for previous_unit in reversed(current_units):

                added_length = (
                    len(previous_unit)
                    + (1 if overlap_units else 0)
                )

                if overlap_length + added_length > overlap:
                    break

                overlap_units.insert(
                    0,
                    previous_unit
                )

                overlap_length += added_length

        current_units = overlap_units
        current_length = overlap_length

        separator = 1 if current_units else 0

        if (
            current_length
            + separator
            + len(unit)
            <= chunk_size
        ):

            current_units.append(unit)

            current_length += (
                separator + len(unit)
            )

        else:

            current_units = [unit]
            current_length = len(unit)

    if current_units:

        chunks.append(
            "\n".join(current_units)
        )

    return chunks


# ==========================================
# 7. CHUNKS, EMBEDDINGS AND STORAGE
# ==========================================

def build_chunks(pages):
    """Split extracted pages into chunks: [{page, chunk, text}, ...]."""

    chunks = []

    for page in pages:

        page_text = (page.get("text") or "").strip()

        if not page_text:
            continue

        for number, chunk in enumerate(chunk_text(page_text), start=1):

            if chunk.strip():
                chunks.append({
                    "page": page["page"],
                    "chunk": number,
                    "text": chunk.strip(),
                })

    return chunks


def store_chunks_in_chromadb(chunks, pdf_filename):
    """Embed the chunks with Gemini and store them in ChromaDB."""

    if not chunks:
        raise ValueError("There are no chunks to store.")

    texts = [item["text"] for item in chunks]

    # Embed first: if the API fails, the previous version of the
    # document stays untouched in the database.
    embeddings = llm.embed_texts(texts, task="RETRIEVAL_DOCUMENT")

    client = chromadb.PersistentClient(path=config.CHROMA_PATH)

    collection = client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Replace any earlier version of the same document.
    collection.delete(where={"source": pdf_filename})

    ids = [
        f"{pdf_filename}_{item['page']}_{item['chunk']}"
        for item in chunks
    ]

    metadatas = [
        {
            "source": pdf_filename,
            "page": int(item["page"]),
            "chunk": int(item["chunk"]),
        }
        for item in chunks
    ]

    try:
        collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

    except Exception:

        collection.delete(where={"source": pdf_filename})
        raise

    print(f"Stored {len(chunks)} chunks from {pdf_filename}")

    return collection


def ingest_pdf(pdf_path, name=None):
    """Extract, chunk, embed and store one PDF. Returns a short summary."""

    name = name or os.path.basename(pdf_path)

    pages = extract_text_from_pdf(pdf_path)
    chunks = build_chunks(pages)

    if not chunks:
        raise ValueError("No extractable text was found in the PDF.")

    store_chunks_in_chromadb(chunks, name)

    return {"pages": len(pages), "chunks": len(chunks), "source": name}


# ==========================================
# 8. COMMAND LINE
# ==========================================

if __name__ == "__main__":

    usage = (
        "Usage:\n"
        "  python document_processor.py FILE.pdf            index a PDF\n"
        "  python document_processor.py FILE.pdf --debug N  show page N and its chunks"
    )

    if len(sys.argv) < 2:
        print(usage)
        sys.exit(1)

    pdf_path = sys.argv[1]

    if len(sys.argv) >= 4 and sys.argv[2] == "--debug":

        try:
            wanted = int(sys.argv[3])
        except ValueError:
            print("The page number must be an integer.")
            sys.exit(1)

        target = next(
            (page for page in extract_text_from_pdf(pdf_path) if page["page"] == wanted),
            None
        )

        if target is None:
            print(f"Page {wanted} was not found or has no text.")
            sys.exit(0)

        print(f"===== PAGE {wanted} TEXT =====\n")
        print(target["text"])
        print(f"\n===== PAGE {wanted} CHUNKS =====")

        for index, chunk in enumerate(chunk_text(target["text"]), start=1):
            print(f"\n--- chunk {index} ({len(chunk)} characters) ---")
            print(chunk)

        sys.exit(0)

    print(ingest_pdf(pdf_path))
