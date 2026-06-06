import fitz
import pdfplumber
import requests
import base64
import json
import os
from dotenv import load_dotenv

load_dotenv()

print("Starting Phase 5 — Combining all content...")
print("=" * 40)

# This is our master dictionary
# Key = page number, Value = all content from that page
all_content = {}


# PART 1 — Extract text from digital pages

print("\n📄 PART 1: Extracting text from digital pages...")

doc = fitz.open("manual.pdf")
text_count = 0

for page_num in range(len(doc)):
    page = doc[page_num]
    try:
        text = page.get_text()
        if text.strip():
            all_content[page_num + 1] = {
                "page": page_num + 1,
                "type": "text",
                "content": text.strip()
            }
            text_count += 1
    except:
        pass

doc.close()
print(f"✅ Extracted text from {text_count} pages")


# PART 2 — Extract tables and add to pages

print("\n📊 PART 2: Extracting tables...")

pdf = pdfplumber.open("manual.pdf")
table_count = 0

for page_num, page in enumerate(pdf.pages):
    tables = page.extract_tables()
    if tables:
        # Convert tables to readable text format
        table_text = ""
        for table in tables:
            for row in table:
                cleaned_row = [
                    cell if cell is not None else ""
                    for cell in row
                ]
                # Only add rows that have actual content
                if any(cell.strip() for cell in cleaned_row):
                    table_text += " | ".join(cleaned_row) + "\n"

        # Add table to existing page content or create new entry
        if table_text.strip():
            table_count += 1
            if page_num + 1 in all_content:
                all_content[page_num + 1]["content"] += "\n\nTABLE DATA:\n" + table_text
                all_content[page_num + 1]["has_table"] = True
            else:
                all_content[page_num + 1] = {
                    "page": page_num + 1,
                    "type": "table",
                    "content": "TABLE DATA:\n" + table_text,
                    "has_table": True
                }

pdf.close()
print(f"✅ Extracted tables from {table_count} pages")


# PART 3 — Add vision descriptions

print("\n🔍 PART 3: Generating vision descriptions for diagram pages...")

doc = fitz.open("manual.pdf")
vision_count = 0

for page_num in range(len(doc)):
    page = doc[page_num]

    # Only process pages without text
    try:
        existing_text = page.get_text()
    except:
        existing_text = ""

    if not existing_text.strip():
        print(f"  Processing page {page_num + 1} with Ollama...")
        try:
            # Convert page to image
            try:
                matrix = fitz.Matrix(2, 2)
                pix = page.get_pixmap(matrix=matrix)
                img_bytes = pix.tobytes("png")
                img_base64 = base64.b64encode(img_bytes).decode("utf-8")
            except Exception as img_error:
                print(f"  ❌ Page {page_num + 1} — image error: {img_error}")
                continue

            # Send to Ollama
            prompt = """You are analyzing a page from a forklift
maintenance manual. Please examine this image and provide:
1. What type of diagram or content is shown
2. All text labels, numbers and measurements visible
3. What components or parts are shown
4. How they connect or relate to each other
5. Any important values, specifications or warnings
Be as detailed and technical as possible."""

            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "llava",
                    "prompt": prompt,
                    "images": [img_base64],
                    "stream": False
                }
            )

            result = response.json()

            if result.get("response"):
                all_content[page_num + 1] = {
                    "page": page_num + 1,
                    "type": "vision",
                    "content": result["response"]
                }
                vision_count += 1
                print(f"  ✅ Page {page_num + 1} — vision description added")

        except Exception as e:
            print(f"  ❌ Page {page_num + 1} — Error: {e}")

doc.close()
print(f"✅ Generated vision descriptions for {vision_count} pages")


# PART 4 — Save everything to disk

print("\n💾 PART 4: Saving combined content to disk...")

with open("combined_content.json", "w") as f:
    json.dump(all_content, f, indent=2)

# Final summary
print("\n" + "=" * 40)
print("SUMMARY")
print("=" * 40)
print(f"📄 Text pages          : {text_count}")
print(f"📊 Pages with tables   : {table_count}")
print(f"🔍 Vision pages        : {vision_count}")
print(f"📚 Total pages covered : {len(all_content)}")
print(f"💾 Saved to            : combined_content.json")
print("\n✅ Phase 5 Complete!")