from transformers import AutoTokenizer

# Step 1: Select the model
model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# Step 2: Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Step 3: Developer defines system instructions
system_prompt = "You are a helpful Python teacher."

# Step 4: Get input from the user
user_input = input("Enter your question: ")

# Step 5: Create message structure
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_input}
]

print("\n1. Structured Messages:")
print(messages)

# Step 6: Apply chat template
formatted_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print("\n2. Formatted Text:")
print(formatted_text)

# Step 7: Tokenization
tokens = tokenizer.tokenize(formatted_text)

print("\n3. Tokens:")
print(tokens)

# Step 8: Convert tokens into token IDs
token_ids = tokenizer.convert_tokens_to_ids(tokens)

print("\n4. Token IDs:")
print(token_ids)

# Step 9: Count tokens
print("\n5. Total Tokens:")
print(len(token_ids))

# Step 10: Prepare model inputs
inputs = tokenizer(
    formatted_text,
    return_tensors="pt"
)

print("\n6. Input Tensor:")
print(inputs["input_ids"])

print("\n7. Attention Mask:")
print(inputs["attention_mask"])

print("\n8. Tensor Shape:")
print(inputs["input_ids"].shape)

# Step 11: Decode token IDs back into text
decoded_text = tokenizer.decode(token_ids)

print("\n9. Decoded Text:")
print(decoded_text)