from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# Step 1: Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Step 2: Load actual LLM
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

# Step 3: Get user input
user_input = input("Enter your question: ")

# Step 4: Prepare messages
messages = [
    {
        "role": "system",
        "content": "You are a helpful Python teacher."
    },
    {
        "role": "user",
        "content": user_input
    }
]

# Step 5: Apply chat template
formatted_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

print("\nFormatted Text:")
print(formatted_text)

# Step 6: Prepare input tensors
inputs = tokenizer(
    formatted_text,
    add_special_tokens=False,
    return_tensors="pt"
)

print("\nInput IDs:")
print(inputs["input_ids"])

print("\nAttention Mask:")
print(inputs["attention_mask"])

# Step 7: Generate response
with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=False
    )

print("\nOutput Token IDs:")
print(outputs)

# Step 8: Extract only newly generated tokens
new_tokens = outputs[0]

# Step 9: Decode generated tokens
response = tokenizer.decode(
    new_tokens,
    skip_special_tokens=True
)

print("\nAI Response:")
print(response)