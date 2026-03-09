"""
inference.py
Interactive chat script for the Smart Home Assistant.
Loads the final SFT weights and allows real-time prompting.
"""
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import warnings

# Suppress warnings for cleaner terminal output
warnings.filterwarnings("ignore")

# Import the model architecture from your SFT script
from finetuning import TinyToolLM

def load_model_and_tokenizer():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading tokenizer and model onto {device.upper()}...")
    
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    # Initialize model with the correct vocab size
    model = TinyToolLM(vocab_size=50304).to(device)
    
    # Load the FSDP-saved weights
    state_dict = torch.load("/model/finetuned_model.pt", map_location=device, weights_only=True)
    
    # Strip the FSDP wrapper prefix so it loads cleanly onto a standard model
    clean_state_dict = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict, strict=False)
    
    model.eval()
    return model, tokenizer, device

def generate_response(model, tokenizer, user_prompt, device):
    """Generates the raw string response from the model token-by-token."""

    # Format the prompt exactly as it was during SFT
    full_prompt = f"<system>You are a smart home assistant with access to tools.</system>\n<user>{user_prompt}</user>\n<assistant>"
    input_ids = tokenizer(full_prompt, return_tensors="pt")['input_ids'].to(device)
    
    generated_tokens = []
    
    with torch.no_grad():
        # Generate up to 50 tokens max
        for _ in range(50):
            outputs = model(input_ids)

            # Scale logits by temperature to make output slightly more deterministic
            logits = outputs[0, -1, :] / 0.3 
            
            # Penalize previously seen tokens to reduce repetition
            for token_id in set(generated_tokens):
                if logits[token_id] < 0: 
                    logits[token_id] *= 1.2
                else: 
                    logits[token_id] /= 1.2

            # Keep only the top-10 most likely next tokens
            v, _ = torch.topk(logits, 10)
            logits[logits < v[-1]] = -float('Inf')
            
            probs = F.softmax(logits, dim=-1)
            next_token_id = torch.multinomial(probs, num_samples=1).unsqueeze(0)
            
            # Stop generating if the model outputs the EOS token
            if next_token_id.item() == 50256: 
                break
                
            generated_tokens.append(next_token_id.item())

            # Append new token to the running context window
            input_ids = torch.cat([input_ids, next_token_id], dim=-1)
            
    # Decode generated token IDs back into a human-readable string
    return tokenizer.decode(generated_tokens)

def chat():
    print("="*50)
    print("Smart Home Assistant")
    print("="*50)
    
    try:
        model, tokenizer, device = load_model_and_tokenizer()
    except FileNotFoundError:
        print("Error: Could not find /model/finetuned_model.pt")
        return

    print("\nModel loaded successfully! Type 'exit' or 'quit' to stop.")
    print("-" * 50)
    
    while True:
        try:
            user_input = input("\nYou: ")

            # Exit the loop if the user requests to quit
            if user_input.lower() in ['exit', 'quit']:
                print("Shutting down chat interface. Goodbye!")
                break
            
            # Skip processing if the user submits an empty prompt
            if not user_input.strip():
                continue
                
            response = generate_response(model, tokenizer, user_input, device)
            print(f"Assistant: {response}")
            
        except KeyboardInterrupt:
            print("\nShutting down chat interface. Goodbye!")
            break

if __name__ == "__main__":
    chat()