import pdfplumber

# Open the manual
pdf = pdfplumber.open("manual.pdf")

# Counters
total_tables = 0
pages_with_tables = 0

print(f"Total pages: {len(pdf.pages)}")
print("=" * 40)

# Go through every page
for page_num, page in enumerate(pdf.pages):

    # Extract tables from this page
    tables = page.extract_tables()

    # Only process pages that actually have tables
    if tables:
        pages_with_tables += 1
        print(f"\n--- PAGE {page_num + 1} --- [{len(tables)} table(s) found]")

        # Go through each table on this page
        for table_num, table in enumerate(tables):
            total_tables += 1
            print(f"\n  TABLE {table_num + 1}:")
            print("  " + "-" * 30)

            # Print each row of the table
            for row in table:
                # Clean up None values that sometimes appear
                cleaned_row = [
                    cell if cell is not None else ""
                    for cell in row
                ]
                print(f"  {cleaned_row}")

pdf.close()

# Final summary
print("\n" + "=" * 40)
print("SUMMARY")
print("=" * 40)
print(f" Pages with tables : {pages_with_tables}")
print(f" Total tables found: {total_tables}")