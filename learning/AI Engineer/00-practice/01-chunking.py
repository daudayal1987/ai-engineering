##method 1
def chunk_text(text, chunk_size, overlap):
    words = text.split()
    chunks = []

    start = 0
    while start + chunk_size <= len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start = end - overlap

    return chunks


def chunk_text_optimized(text, chunk_size, overlap):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        if i + chunk_size <= len(words):
            chunks.append(" ".join(words[i:i + chunk_size]))
    return chunks

    #oneliner version for the above function
    #return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size - overlap) if i + chunk_size <= len(words)]

chunks = chunk_text(text = "AI is changing the world of software development", chunk_size = 4, overlap = 2)
print(chunks)

out = chunk_text_optimized(text = "AI is changing the world of software development", chunk_size = 4, overlap = 2)
print(out)