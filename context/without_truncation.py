from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-0.5B-Instruct"
)

text = "I want to learn artificial intelligence and build applications"

encoded = tokenizer.encode(
    text,
)

decoded = tokenizer.decode(encoded)

print("Token IDs:", encoded)
print("Token count:", len(encoded))
print(decoded)