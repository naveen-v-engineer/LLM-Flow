from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

print("Chatbot Without Conversation History")
print("Type 'exit' to stop.")

while True:

    user_input = input("\nYou: ")

    if user_input.lower() == "exit":
        break

    # Create a new message list for every request
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": user_input
        }
    ]

    # Apply chat template
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Prepare input tensors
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

    # Extract newly generated tokens
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    # Decode response
    response = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True
    )

    print("AI:", response)