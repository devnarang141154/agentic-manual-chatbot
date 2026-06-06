import fitz  # pymupdf

# Open the manual
doc = fitz.open("manual.pdf")

# Counters to track page types
text_pages = 0
scanned_pages = 0

print(f"Total pages: {len(doc)}")
print("=" * 40)

# Go through every page safely
for page_num in range(len(doc)):
    page = doc[page_num]
    
    try:
        text = page.get_text()
        
        if text.strip():
            text_pages += 1
            print(f"\n--- PAGE {page_num + 1} --- [TEXT]")
            print(text[:300])
            print("...")
        else:
            scanned_pages += 1
            print(f"\n--- PAGE {page_num + 1} --- [NO TEXT - scanned/image]")
            
    except Exception as e:
        scanned_pages += 1
        print(f"\n--- PAGE {page_num + 1} --- [ERROR - treating as scanned]")

doc.close()

# Final summary
print("\n" + "=" * 40)
print("SUMMARY")
print("=" * 40)
print(f" Pages with readable text : {text_pages}")
print(f" Scanned/image pages      : {scanned_pages}")
print(f" Total pages              : {text_pages + scanned_pages}")