import fitz
from backend import chunk_pages, index_chunks, search

doc = fitz.open("sample.pdf")
pages = [{"file": "sample.pdf", "page": i + 1, "text": p.get_text()}
         for i, p in enumerate(doc)]

chunks = chunk_pages(pages)
print("Pages:", len(pages), "| Chunks:", len(chunks))
print("First chunk:", chunks[0])

print("Stored:", index_chunks(chunks))

for r in search("What is an RDD?"):
    print(r["file"], "page", r["page"], "-", r["text"][:100])