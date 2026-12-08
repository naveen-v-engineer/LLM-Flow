from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model.eval()

user_input = input("Enter your prompt: ")

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": user_input}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    text,
    add_special_tokens=False,
    return_tensors="pt"
)

temperature = float(input("Enter temperature: "))
top_p = float(input("Enter top_p: "))
top_k = int(input("Enter top_k: "))
max_tokens = int(input("Enter maximum output tokens: "))

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_new_tokens=max_tokens,
        repetition_penalty=1.1
    )

new_tokens = outputs[0][inputs["input_ids"].shape[1]:]

response = tokenizer.decode(
    new_tokens,
    skip_special_tokens=True
)

print("\nAI Response:")
print(response)