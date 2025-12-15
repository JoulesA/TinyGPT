
# Load model from tiny_shakespeare.py and run a test
import torch
import torch.nn as nn   
import torch.nn.functional as F
from tiny_shakespeare import GPTModel, tokenizer, get_batch, causal_mask, device, data

model = GPTModel(tokenizer.vocab_size).to(device)
model.load_state_dict(torch.load("tiny_shakespeare_gpt.pth", map_location=device))

@torch.no_grad()
def generate(model, tokenizer, start, max_new_tokens=300, temperature=1.0):
    model.eval()
    ids = tokenizer.encode(start).unsqueeze(0).to(device)

    for _ in range(max_new_tokens):
        logits = model(ids)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)

    return tokenizer.decode(ids[0].tolist())

# Insert your own text prompt here
input_text = "To be, or not to be, that is the question:"
print(generate(model, tokenizer, input_text, 180))

input_text = input_text.strip()
print(generate(model, tokenizer, input_text, 200))