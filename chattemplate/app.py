from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

# Initialize conversation history
messages = [
    {
        "role": "system",
        "content": "You are a helpful assistant."
    }
]

print("AI Chatbot Started!")
print("Type 'exit' to stop.")

while True:

    # Get user input
    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    # Store user message
    messages.append({
        "role": "user",
        "content": user_input
    })

    # Apply chat template
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Prepare model inputs
    inputs = tokenizer(
        text,
        add_special_tokens=False,
        return_tensors="pt"
    )

    # Generate response
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )

    # Extract generated tokens
    new_tokens = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    # Decode response
    response = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    # Store assistant response
    messages.append({
        "role": "assistant",
        "content": response
    })

    print("AI:", response)