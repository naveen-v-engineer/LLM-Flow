
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

# Step 1: Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Step 2: Load actual LLM
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

# Step 3: Prepare two conversations
messages = [
    [
        {
            "role": "system",
            "content": "You are a helpful Python teacher."
        },
        {
            "role": "user",
            "content": "What is Python?"
        }
    ],
    [
        {
            "role": "system",
            "content": "You are a helpful Python teacher."
        },
        {
            "role": "user",
            "content": "What is a variable in Python?"
        }
    ]
]

# Step 4: Apply chat template
formatted_texts = [
    tokenizer.apply_chat_template(
        message,
        tokenize=False,
        add_generation_prompt=True
    )
    for message in messages
]

print("\nFormatted Text:")
print(formatted_texts)

# Step 5: Prepare input tensors
inputs = tokenizer(
    formatted_texts,
    padding=True,
    add_special_tokens=False,
    return_tensors="pt"
)

print("\nInput IDs:")
print(inputs["input_ids"])

print("\nAttention Mask:")
print(inputs["attention_mask"])

# Step 6: Generate responses
with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100
    )

print("\nOutput Token IDs:")
print(outputs)

# Step 7: Extract and decode responses
for i in range(len(outputs)):
    new_tokens = outputs[i][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    print(f"\nAI Response {i+1}:")
    print(response)
