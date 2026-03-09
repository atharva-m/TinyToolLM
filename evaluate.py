"""
evaluate.py
Automated Evaluation Harness for the fine-tuned SLM.
Dynamically tests the model against the 800-example unseen holdout set.
"""
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import json
import re
from tqdm import tqdm

from finetuning import TinyToolLM

def generate_response(model, input_ids, device="cuda"):
    """Generates the raw string response from the model."""
    generated_tokens = []
    
    with torch.no_grad():
        # Generate up to 40 tokens max
        for _ in range(40):
            outputs = model(input_ids)

            # Scale logits by temperature to control output randomness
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
            
            # Stop if EOS token is hit
            if next_token_id.item() == 50256: break
                
            generated_tokens.append(next_token_id.item())

            # Append new token to the running context window
            input_ids = torch.cat([input_ids, next_token_id], dim=-1)
            
    return generated_tokens

def evaluate_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    
    print("Loading Fine-tuned Weights for Evaluation...")

    # Initialize model with matching vocab size
    model = TinyToolLM(vocab_size=50304).to(device) 
    
    state_dict = torch.load("/model/finetuned_model.pt", map_location=device, weights_only=True)

    # Strip FSDP wrapping prefixes from saved checkpoint keys
    clean_state_dict = {k.replace("_fsdp_wrapped_module.", ""): v for k, v in state_dict.items()}
    model.load_state_dict(clean_state_dict, strict=False)
    model.eval()

    print("Loading Holdout Dataset...")
    test_data = torch.load("/data/sft_test_dataset.pt", weights_only=True)
    inputs_tensor = test_data["input_ids"]
    labels_tensor = test_data["labels"]

    # Counters used to compute final accuracy metrics
    metrics = {
        "total": len(inputs_tensor),
        "valid_json": 0,
        "correct_tool": 0,
        "correct_slot": 0,
        "correct_refusals": 0
    }
    
    # Track tool and refusal example counts for denominator-safe percentages
    tool_examples = 0
    refusal_examples = 0

    print(f"\nCommencing Automated Evaluation on {metrics['total']} Holdout Prompts...")
    
    for i in tqdm(range(len(inputs_tensor)), desc="Testing"):
        input_row = inputs_tensor[i]
        label_row = labels_tensor[i]
        
        # 1. Isolate the prompt tokens
        # Find where the -100 labels end to separate prompt from target
        first_valid_idx = (label_row != -100).nonzero(as_tuple=True)[0]
        if len(first_valid_idx) == 0:
            continue
        first_valid_idx = first_valid_idx[0].item()

        # Slice prompt tokens and move to device for inference
        prompt_tokens = input_row[:first_valid_idx].unsqueeze(0).to(device)
        
        # 2. Extract the ground truth expected output
        target_tokens = label_row[first_valid_idx:]

        # Strip -100 padding sentinel values before decoding
        target_tokens = target_tokens[target_tokens != -100]
        target_str = tokenizer.decode(target_tokens, skip_special_tokens=True)
        
        # Parse the expected tool and slot from our ground truth data
        target_tool, target_slot = "none", "none"
        match = re.search(r'<tool_call>(.*?)</tool_call>', target_str)
        if match:
            try:
                parsed_target = json.loads(match.group(1))

                # Extract tool name and whichever slot key is present in the ground truth
                target_tool = parsed_target.get("name", "none")
                target_slot = parsed_target.get("room", parsed_target.get("location", parsed_target.get("genre", "none")))
                tool_examples += 1
            except json.JSONDecodeError:
                pass
        else:
            refusal_examples += 1
            
        # 3. Generate the response
        gen_tokens = generate_response(model, prompt_tokens, device)
        output = tokenizer.decode(gen_tokens, skip_special_tokens=True)

        # 4. Evaluate the response against the ground truth
        # A correct refusal contains no tool call markup or JSON-like content
        if target_tool == "none":
            if "<tool_call>" not in output and "{" not in output:
                metrics["correct_refusals"] += 1
            continue

        # Check if it wrapped the output in tool_call tags
        match = re.search(r'<tool_call>(.*?)</tool_call>', output)
        if not match:
            continue
            
        json_str = match.group(1)
        
        # Check if JSON is strictly valid
        try:
            parsed = json.loads(json_str)
            metrics["valid_json"] += 1
        except json.JSONDecodeError:
            continue
            
        # Check Intent Accuracy
        if parsed.get("name") == target_tool:
            metrics["correct_tool"] += 1
            
        # Extract whichever slot key is present
        extracted_slot = parsed.get("room", parsed.get("location", parsed.get("genre", "")))
        
        # Check Slot Extraction Match
        if str(extracted_slot).lower() == str(target_slot).lower():
            metrics["correct_slot"] += 1

    # Final report
    print("\n" + "="*40)
    print(" Evaluation Summary:")
    print("="*40)
    print(f"Total Test Cases:        {metrics['total']}")

    # Guard against division by zero for tool-only metrics
    if tool_examples > 0:
        print(f"Valid JSON Syntax:       {(metrics['valid_json'] / tool_examples) * 100:.1f}%")
        print(f"Intent/Tool Accuracy:    {(metrics['correct_tool'] / tool_examples) * 100:.1f}%")
        print(f"Slot Extraction Matches: {(metrics['correct_slot'] / tool_examples) * 100:.1f}%")
    if refusal_examples > 0:
        print(f"Negative/Refusal Recall: {(metrics['correct_refusals'] / refusal_examples) * 100:.1f}%")
    print("="*40 + "\n")

if __name__ == "__main__":
    evaluate_model()