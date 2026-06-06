import fitz
import requests
import base64
from PIL import Image
import io
import os
from dotenv import load_dotenv

load_dotenv()

# Open the manual
doc = fitz.open("manual.pdf")

# Storage for vision results
vision_results = {}
vision_success = 0
vision_failed = 0

print("Starting Ollama Vision on diagram pages...")
print("=" * 40)

# Go through every page
for page_num in range(len(doc)):
    page = doc[page_num]

    # Check if page has text already
    try:
        existing_text = page.get_text()
    except:
        existing_text = ""

    # Only process pages WITHOUT text
    if not existing_text.strip():

        print(f"\nProcessing page {page_num + 1} with Ollama Vision...")

        try:
            # Step 1 — convert page to image safely
            try:
                matrix = fitz.Matrix(2, 2)
                pix = page.get_pixmap(matrix=matrix)
                img_bytes = pix.tobytes("png")
                img_base64 = base64.b64encode(img_bytes).decode("utf-8")
            except Exception as img_error:
                vision_failed += 1
                print(f"  ❌ Page {page_num + 1} — Could not convert to image: {img_error}")
                continue

            # Step 2 — send to Ollama LLaVA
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

            # Step 3 — store the description
            if result.get("response"):
                vision_results[page_num + 1] = result["response"]
                vision_success += 1
                print(f"  ✅ Page {page_num + 1} — Success")
                print(f"  Preview: {result['response'][:300]}")
            else:
                vision_failed += 1
                print(f"  ⚠️  Page {page_num + 1} — No description returned")

        except Exception as e:
            vision_failed += 1
            print(f"  ❌ Page {page_num + 1} — Error: {e}")

doc.close()

# Final summary
print("\n" + "=" * 40)
print("SUMMARY")
print("=" * 40)
print(f"✅ Pages described successfully : {vision_success}")
print(f"❌ Pages failed                 : {vision_failed}")
print(f"📄 Total diagram pages processed: {vision_success + vision_failed}")