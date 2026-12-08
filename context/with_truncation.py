from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct"
)

text = "I want to learn artificial intelligence and build applications"

encoded = tokenizer.encode(
    text,
    truncation=True,
    max_length=5
)

print("Token IDs:", encoded)
print("Token count:", len(encoded))

decoded = tokenizer.decode(encoded)

print("Truncated text:", decoded)