import fitz
import pytesseract
from PIL import Image
import io

doc = fitz.open("manual.pdf")

# Get page 47 (index 46 because counting starts at 0)
page = doc[46]

print("Testing OCR on page 47...")
print("=" * 40)

# Try different resolutions
for zoom in [2, 3, 4]:
    print(f"\nTrying zoom level {zoom}x...")
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix)
    img_bytes = pix.tobytes("png")
    img = Image.open(io.BytesIO(img_bytes))

    # Try OCR
    text = pytesseract.image_to_string(img)

    if text.strip():
        print(f"✅ SUCCESS at {zoom}x zoom!")
        print(f"Text found: {text[:300]}")
        break
    else:
        print(f"❌ No text at {zoom}x zoom")

doc.close()