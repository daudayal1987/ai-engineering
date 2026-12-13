import tiktoken

# Load tokenizer
encoding = tiktoken.get_encoding("cl100k_base")

# Experiment 1: Basic tokenization
text = "I love programming."

token_ids = encoding.encode(text)

print("Original text:", text)
print("Token IDs:", token_ids)
print("Number of tokens:", len(token_ids))

# Experiment 2: Inspect individual token bytes
tokens = [
    encoding.decode_single_token_bytes(token_id)
    for token_id in token_ids
]

print("\nIndividual tokens:")

for token_id, token_bytes in zip(token_ids, tokens):
    print(f"ID: {token_id}, Bytes: {token_bytes}")

# Experiment 3: Decode back to original text
decoded_text = encoding.decode(token_ids)

print("\nDecoded text:", decoded_text)
print("Original and decoded match:", text == decoded_text)

# Experiment 4: Compare whitespace
text1 = "hello"
text2 = " hello"

print("\nWhitespace experiment:")
print("Text 1:", encoding.encode(text1))
print("Text 2:", encoding.encode(text2))

# Experiment 5: Explore a longer word
word = "unbelievable"

word_ids = encoding.encode(word)

print("\nWord:", word)
print("Token IDs:", word_ids)
print("Token bytes:", [encoding.decode_single_token_bytes(token_id) for token_id in word_ids])
print("Number of tokens:", len(word_ids))
