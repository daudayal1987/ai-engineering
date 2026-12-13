
"""
============================================================
MINIATURE BYTE PAIR ENCODING (BPE) TOKENIZER
============================================================

Lesson:
    Lesson 02 - Tokenization and Embeddings

Purpose:
    Implement a simplified character-level BPE tokenizer
    from scratch using Python.

    Understand how raw text is converted into:
        1. Tokens
        2. Token IDs
        3. Numerical representations (next project)

------------------------------------------------------------
1. WHAT IS TOKENIZATION?
------------------------------------------------------------

Tokenization converts raw text into smaller units called
tokens.

Example:

    Input:
        "lowest"

    Initial character tokens:
        ['l', 'o', 'w', 'e', 's', 't']

    After BPE merging:
        ['lowe', 's', 't']

------------------------------------------------------------
2. WHAT IS BYTE PAIR ENCODING (BPE)?
------------------------------------------------------------

BPE is a subword tokenization algorithm.

Core idea:

    Repeatedly identify the most frequent adjacent token
    pair and merge it into a new token.

Example:

    l + o       -> lo
    lo + w      -> low
    low + e     -> lowe
    lowe + r    -> lower

BPE reduces vocabulary explosion by allowing reusable
subword units instead of requiring every complete word
to have its own vocabulary entry.

IMPORTANT:
    This project implements simplified CHARACTER-LEVEL BPE.

    Real GPT-style tokenizers such as tiktoken use
    BYTE-LEVEL BPE with additional pre-tokenization rules.

------------------------------------------------------------
3. TRAINING CORPUS
------------------------------------------------------------

Our educational corpus:

    corpus = [
        ("low", 5),
        ("lower", 2),
        ("lowest", 1),
    ]

Each tuple contains:

    (word, frequency)

Frequency represents how many times a word occurs
in the training corpus.

We use weighted pair counting instead of physically
duplicating words.

------------------------------------------------------------
4. BPE MATHEMATICS
------------------------------------------------------------

Adjacent pair frequency:

    f(a, b) = sum over words:
              c(w) * n_w(a, b)

Where:

    c(w)    = frequency of word w
    n_w     = occurrences of pair (a, b) in word w

At each iteration, select:

    p_t = argmax_p f_t(p)

Then merge:

    C_(t+1) = Merge(C_t, p_t)

Where:

    C_t     = Current tokenized corpus
    p_t     = Selected adjacent pair
    f_t     = Current pair frequency

After every merge, pair frequencies must be
recalculated because the token sequences change.

------------------------------------------------------------
5. IMPLEMENTED COMPONENTS
------------------------------------------------------------

A. initialize_corpus()

    Converts words into character sequences.

    Example:
        "low" -> ['l', 'o', 'w']

B. count_adjacent_pairs()

    Counts frequency-weighted adjacent token pairs
    across the entire corpus.

C. merge_pair()

    Merges all non-overlapping occurrences of a
    selected adjacent pair.

D. train_bpe()

    Automates the BPE training process:

        1. Initialize corpus.
        2. Count adjacent pairs.
        3. Select most frequent pair.
        4. Merge selected pair.
        5. Record merge history.
        6. Repeat for the requested number of merges.

E. encode_word()

    Converts a new word into BPE tokens using
    the previously learned merge history.

F. decode_word()

    Reconstructs the original word by joining tokens.

G. build_vocabulary()

    Creates a vocabulary containing:
        - Initial characters
        - Newly learned merged tokens

    Creates two mappings:

        token_to_id
        id_to_token

H. encode_to_ids()

    Converts BPE tokens into numerical token IDs.

I. decode_from_ids()

    Converts token IDs back into tokens and
    reconstructs the original text.

------------------------------------------------------------
6. TOKENIZATION PIPELINE
------------------------------------------------------------

    Raw Text
        |
        v
    Character Initialization
        |
        v
    BPE Training and Merging
        |
        v
    Learned Merge History
        |
        v
    BPE Encoding
        |
        v
    Tokens
        |
        v
    Token-to-ID Mapping
        |
        v
    Token IDs
        |
        v
    Embedding Lookup (PROJECT 2)
        |
        v
    Embedding Vectors

------------------------------------------------------------
7. ROUND-TRIP VALIDATION
------------------------------------------------------------

We validate that encoding followed by decoding
reconstructs the original input.

Mathematically:

    decode(encode(x)) = x

Example:

    Original:
        "lowest"

    Encoded:
        ['lowe', 's', 't']

    Decoded:
        "lowest"

    Result:
        True

------------------------------------------------------------
8. IMPORTANT LIMITATIONS
------------------------------------------------------------

This is an educational miniature implementation.

It does NOT implement all production tokenizer features:

    - Byte-level BPE
    - GPT-style pre-tokenization
    - Special tokens
    - Full Unicode byte handling
    - Production vocabulary persistence
    - Unknown-token handling
    - Batch tokenization

These concepts can be explored separately.

------------------------------------------------------------
9. LEARNING OBJECTIVES
------------------------------------------------------------

By completing this project, we understand:

    1. Tokenization fundamentals.
    2. Subword tokenization.
    3. BPE pair frequency counting.
    4. BPE merging mechanics.
    5. Vocabulary construction.
    6. Token-to-ID mapping.
    7. Encoding and decoding.
    8. The relationship between token IDs
       and embedding lookup.

============================================================
END OF PROJECT DOCUMENTATION
============================================================
"""


from collections import Counter

# Our training corpus.
# Each tuple contains (word, frequency).

corpus = [
    ("low", 5),
    ("lower", 2),
    ("lowest", 1),
]


def initialize_corpus(corpus):
    """
    Convert every word into a sequence of characters.

    Example:
    low -> ['l', 'o', 'w']

    Preserve the frequency of each word.

    Input:
        [("low", 5), ("lower", 2)]

    Output:
        [
            (["l", "o", "w"], 5),
            (["l", "o", "w", "e", "r"], 2)
        ]
    """
    sequences = []
    for word, frequency in corpus:
        char_sequence = list(word)
        sequences.append((char_sequence, frequency))
    return sequences


def count_adjacent_pairs(sequences):
    """
    Count the frequency of every adjacent pair.

    Remember to multiply pair counts
    by the frequency of each word.

    Input:
        sequences = [
            (["l", "o", "w"], 5),
            (["l", "o", "w", "e", "r"], 2),
            (["l", "o", "w", "e", "s", "t"], 1),
        ]
    
    Remember that low appears five times and lower appears twice.
    Therefore, frequency-weighted counting matters.
    
    Mathematically:
        f(a,b) = ∑_{w ∈ C} c(w) · n_w(a,b)

        Where:
        • C = corpus.
        • c(w) = frequency of word w.
        • n_w(a,b) = number of occurrences of pair (a,b) in that word.

    Output:
        Counter({
            ('l', 'o'): 8,
            ('o', 'w'): 8,  
            ('w', 'e'): 3,
            ('e', 'r'): 2,
            ('w', 'e'): 1,
            ('e', 's'): 1,
            ('s', 't'): 1
        })

    
    Return a Counter.
    """
    pair_count = Counter()
    for char_sequence, frequency in sequences:
        for i in range(len(char_sequence) - 1):
            pair = (char_sequence[i], char_sequence[i + 1])
            pair_count[pair] += frequency
    return pair_count


def merge_pair(sequences, pair_to_merge):
    """
    Merge all occurrences of a given adjacent pair.

    Input:
        sequences = [
            (["l", "o", "w"], 5),
            (["l", "o", "w", "e", "r"], 2),
        ]

        pair_to_merge = ("l", "o")

    Expected output:
        [
            (["lo", "w"], 5),
            (["lo", "w", "e", "r"], 2),
        ]

    Return the updated sequences.
    """
    merged_sequences = []
    for char_sequence, frequency in sequences:
        merged_sequence = []
        i = 0
        while i < len(char_sequence):
            if i < len(char_sequence) - 1 and (char_sequence[i], char_sequence[i + 1]) == pair_to_merge:
                merged_sequence.append(''.join(pair_to_merge))  # Merge the pair
                i += 2  # Skip the next character since it's part of the merged pair
            else:
                merged_sequence.append(char_sequence[i])
                i += 1
        merged_sequences.append((merged_sequence, frequency))
    return merged_sequences


def train_bpe(corpus, num_merges):
    """
    Train a miniature BPE tokenizer.

    Parameters:
        corpus: Original word-frequency corpus.
        num_merges: Maximum number of merges.

    Returns:
        final_sequences: Updated token sequences.
        merge_history: List of selected pairs.

    Algorithm:
        1. Initialize corpus.
        2. Repeat num_merges times:
            a. Count adjacent pairs.
            b. Stop if there are no pairs.
            c. Find most frequent pair.
            d. Merge that pair.
            e. Record the merge.
        3. Return final sequences and merge history.

    Mathematically, each iteration performs:
        pₜ = argmax_p fₜ(p)

    Then:
        Cₜ₊₁ = Merge(Cₜ, pₜ)

    Where:
    • Cₜ = current tokenized corpus.
    • pₜ = selected pair.
    • fₜ = current pair frequency.
    • Cₜ₊₁ = updated corpus.
    """

    # Initialize corpus.
    sequences = initialize_corpus(corpus)

    # Create an empty merge_history list.
    merge_history = []

    # Loop num_merges times.
    for _ in range(num_merges):

        # Count adjacent pairs.
        pair_counts = count_adjacent_pairs(sequences)

        # Stop if no pairs exist.
        if not pair_counts:
            break

        # Find the most frequent pair.
        most_frequent_pair = pair_counts.most_common(1)[0][0]

        # Merge the selected pair.
        sequences = merge_pair(sequences, most_frequent_pair)

        # Record the selected pair.
        merge_history.append(most_frequent_pair)

    # Return final sequences and merge history.
    return sequences, merge_history


def encode_word(word, merge_history):
    """
    Encode a new word using previously learned BPE merges.

    Example:
        word = "lowest"

    Start with:
        ["l", "o", "w", "e", "s", "t"]

    Apply merges in their learned order.

    Return the final token sequence.
    """

    # 1: Convert word into characters.
    tokens = list(word)

    # 2: Iterate through merge_history & Apply each merge to the current sequence..
    for pair in merge_history:
        i = 0
        while i < len(tokens) - 1:
            if (tokens[i], tokens[i + 1]) == pair:
                tokens[i] = ''.join(pair)  # Merge the pair
                del tokens[i + 1]  # Remove the next token since it's part of the merged pair
            else:
                i += 1

    # 3: Return the resulting tokens.
    return tokens


def decode_word(tokens):
    """
    Convert a list of BPE tokens back into a word.

    Example:
        Input:
            ['lowe', 's', 't']

        Output:
            'lowest'
    """

    # Implement decoding.
    return ''.join(tokens)


def build_vocabulary(corpus, merge_history):
    """
    Build a vocabulary from initial characters
    and all learned BPE merge tokens.

    Return:
        token_to_id
        id_to_token
    """

    # Collect initial characters.
    unique_chars = sorted(set(''.join([word for word, _ in corpus])))
    token_to_id = {char: i for i, char in enumerate(unique_chars)}
    id_to_token = {i: char for char, i in token_to_id.items()}

    # Collect tokens created by merges.
    for pair in merge_history:
        token = ''.join(pair)
        if token not in token_to_id:
            token_to_id[token] = len(token_to_id)
            id_to_token[len(id_to_token)] = token

    return token_to_id, id_to_token


def encode_to_ids(word, merge_history, token_to_id):
    """
    Convert text into BPE token IDs.

    Example:
        "lowest"
        -> ['lowe', 's', 't']
        -> [9, 5, 6]
    """

    # Use encode_word().
    tokens = encode_word(word, merge_history)

    # Map each token to its ID.
    ids = [token_to_id[token] for token in tokens]
    return ids


def decode_from_ids(token_ids, id_to_token):
    """
    Convert token IDs back into text.

    Example:
        [9, 5, 6]
        -> ['lowe', 's', 't']
        -> 'lowest'
    """

    # Retrieve tokens using IDs.
    tokens = [id_to_token.get(id) for id in token_ids]

    # Use decode_word().
    return decode_word(tokens)



if __name__ == "__main__":
    
    final_sequences, merge_history = train_bpe(
        corpus,
        num_merges=4
    )

    print("\nFinal sequences:")
    print(final_sequences)

    print("\nMerge history:")
    print(merge_history)

    test_words = [
        "low",
        "lower",
        "lowest",
        "lowers",
    ]

    # building the vocabulary from the corpus and merge history
    token_to_id, id_to_token = build_vocabulary(corpus, merge_history)
    print(f"\nToken to ID mapping: {token_to_id}")
    print(f"\nID to Token mapping: {id_to_token}")

    for word in test_words:
        encoded_ids = encode_to_ids(word, merge_history, token_to_id)
        decoded_text = decode_from_ids(encoded_ids, id_to_token)

        print("Original:", word)
        print("Encoded IDs:", encoded_ids)
        print("Decoded Text:", decoded_text)
        print("Match:", word == decoded_text)
        print("-----")



    # for word in test_words:
    #     encoded = encode_word(word, merge_history)
    #     decoded = decode_word(encoded)

    #     print("Original:", word)
    #     print("Encoded:", encoded)
    #     print("Decoded:", decoded)
    #     print("Match:", word == decoded)
    #     print("-----")  


    # print("\nEncoded words:")
    # print(encode_word("low", merge_history))
    # print(encode_word("lower", merge_history))
    # print(encode_word("lowest", merge_history))
    # print(encode_word("lowers", merge_history))


    # We will run these after implementing the functions.

    # sequences = initialize_corpus(corpus)

    # print("Initial character sequences:")
    # print(sequences)

    # pair_counts = count_adjacent_pairs(sequences)

    # print("\nAdjacent pair frequencies:")
    # print(pair_counts)

    # most_frequent_pair = pair_counts.most_common(1)[0][0]
    # print("\nMost frequent pair to merge:")
    # print(most_frequent_pair)

    # print("\nCharacter sequences after merging the most frequent pair:")
    # merged_sequences = merge_pair(sequences, most_frequent_pair)
    # print(merged_sequences)


    # # Recalculate adjacent pair frequencies after merging.

    # updated_pair_counts = count_adjacent_pairs(merged_sequences)

    # print("\nUpdated adjacent pair frequencies:")
    # print(updated_pair_counts)

    # # Identify the next most frequent pair.

    # next_pair = updated_pair_counts.most_common(1)[0][0]

    # print("\nNext pair to merge:")
    # print(next_pair)



    # test_sequences = [
    #     (["a", "b", "a", "b", "a", "b"], 1)
    # ]

    # test_result = merge_pair(test_sequences, ("a", "b"))

    # print("\nRepeated pair test:")
    # print(test_result)