import fitz  # pymupdf
import pytesseract
from PIL import Image
import io

# Open the manual
doc = fitz.open("manual.pdf")

# Storage for OCR results
ocr_results = {}
ocr_success = 0
ocr_failed = 0

print("Starting OCR on scanned pages...")
print("=" * 40)

# Go through every page
for page_num in range(len(doc)):
    page = doc[page_num]

    # First check if page already has text
    try:
        existing_text = page.get_text()
    except:
        existing_text = ""

    # Only run OCR on pages WITHOUT text (the scanned ones)
    if not existing_text.strip():

        print(f"Running OCR on page {page_num + 1}...")

        try:
            # Step 1 — convert PDF page to an image
            # matrix controls resolution — 2,2 means 2x zoom = better quality
            matrix = fitz.Matrix(2, 2)
            pix = page.get_pixmap(matrix=matrix)

            # Step 2 — convert that image to PIL format (what pytesseract needs)
            img_bytes = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_bytes))

            # Step 3 — run OCR on the image
            text = pytesseract.image_to_string(img)

            # Step 4 — store result if we got meaningful text
            if text.strip():
                ocr_results[page_num + 1] = text
                ocr_success += 1
                print(f"  ✅ Page {page_num + 1} — OCR successful")
                print(f"  Preview: {text[:200]}")
                print()
            else:
                ocr_failed += 1
                print(f"  ⚠️  Page {page_num + 1} — OCR found no text")

        except Exception as e:
            ocr_failed += 1
            print(f"  ❌ Page {page_num + 1} — OCR error: {e}")

doc.close()

# Final summary
print("\n" + "=" * 40)
print("SUMMARY")
print("=" * 40)
print(f"✅ Pages OCR'd successfully : {ocr_success}")
print(f"⚠️  Pages with no text found : {ocr_failed}")
print(f"📄 Total scanned pages processed: {ocr_success + ocr_failed}")
