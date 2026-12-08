from transformers import AutoTokenizer, AutoConfig

model_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
config = AutoConfig.from_pretrained(model_name)

tokenizer.model_max_length = 100000

print("Tokenizer limit:", tokenizer.model_max_length)
