from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct"
)

text = input("Enter your text: ")

# Text to tokens
tokens = tokenizer.tokenize(text)
print("Tokens:", tokens)

#Tokens to IDs
ids = tokenizer.convert_tokens_to_ids(tokens)
print("Token IDs:", ids)

# Direct encoding
encoded = tokenizer.encode(
    text,
    add_special_tokens=False
)
print("Encoded:", encoded)

# Decoding
decoded = tokenizer.decode(encoded)
print("Decoded:", decoded)

# Count tokens
print("Token count:", len(encoded))

# Vocabulary size
print("Base vocabulary size:", tokenizer.vocab_size)

























# # Total tokenizer size including added tokens
# print("Total tokenizer size:", len(tokenizer))