"""
A word does not necessarily equal one token.
A token does not necessarily equal one character.
Whitespace can be included inside tokens.
Punctuation can be represented by separate tokens.
Multilingual text may require more tokens than comparable English text.
Emoji can be represented by multiple tokens.
Token count and word count are different measurements.
Decoding the complete token sequence can reconstruct the original input even when individual token bytes are not independently readable.
"""

from typing import Any, Dict
import tiktoken

class Tokenizer:
    def __init__(self, model_name: str = "cl100k_base"):
        self.tokenizer = tiktoken.get_encoding(model_name)

    def experiment(self, text: str) -> None:
        text_analysis = self.analyze_text(text)
    
        print(f"Original text: {text}")
    
        # Print the token IDs
        print(f"Tokenized text: {text_analysis['tokenized_text']}")
    
        # Convert token IDs into token strings
        token_bytes = [self.tokenizer.decode_single_token_bytes(token) for token in text_analysis['tokenized_text']]
        print(f"Token bytes: {token_bytes}")
    
        # Count the number of tokens
        num_tokens = text_analysis['num_tokens']
        print(f"Number of tokens: {num_tokens}")
    
        # Decode the token IDs back into text
        decoded_text = self.tokenizer.decode(text_analysis['tokenized_text'])
        print(f"Decoded text: {decoded_text}")

        print(f"Is decoded text same as original? {decoded_text == text}")
    
        # Print the vocabulary size of the tokenizer
        print(f"Vocabulary size: {self.tokenizer.n_vocab}")

    def analyze_text(self, text: str) -> Dict[str, Any]:
        # Tokenize the text / Encode the text into token IDs
        tokens = self.tokenizer.encode(text)

        # Count the number of tokens
        num_tokens = len(tokens)

        return {
            "original_text": text,
            "tokenized_text": tokens,
            "num_tokens": num_tokens,
            "num_characters": len(text),
            "num_words": len(text.split()),
            "characters_per_token": len(text) / num_tokens if num_tokens > 0 else 0,
        }


if __name__ == "__main__":
    tokenizer = Tokenizer()

    tokenizer.experiment("Hello, I am learning Large Language Models!")
    tokenizer.experiment("Hello, world!")
    tokenizer.experiment("Artificial intelligence is changing the world.")
    tokenizer.experiment("""def hello():
            print("Hello World")""")
    tokenizer.experiment("AI Engineer 2026 @#$%^&*()")
    tokenizer.experiment("Hello नमस्ते 你好 Bonjour")
    tokenizer.experiment("I am learning AI.")
    tokenizer.experiment("I am learning artificial intelligence.")

    print(tokenizer.analyze_text("Hello, I am learning Large Language Models!"))
    print(tokenizer.analyze_text("Hello, world!"))
    print(tokenizer.analyze_text("Artificial intelligence is changing the world."))
    print(tokenizer.analyze_text("""def hello():
            print("Hello World")"""))
    print(tokenizer.analyze_text("AI Engineer 2026 @#$%^&*()"))
    print(tokenizer.analyze_text("Hello नमस्ते 你好 Bonjour"))
    print(tokenizer.analyze_text("I am learning AI."))
    print(tokenizer.analyze_text("I am learning artificial intelligence."))

    print(tokenizer.analyze_text(""))
    print(tokenizer.analyze_text("A"))
    print(tokenizer.analyze_text("hello hello hello"))
    print(tokenizer.analyze_text("supercalifragilisticexpialidocious"))
    print(tokenizer.analyze_text("😊"))
    print(tokenizer.analyze_text("Hello\nWorld"))
    print(tokenizer.analyze_text("Hello\tWorld"))