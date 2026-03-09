"""
synthetic_data_distillation.py
Synthetic dataset distillation pipeline for smart-home tool use.
"""

import os
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
SAVE_DIR = "/data"
TRAIN_PER_CAT = 1000
TEST_PER_CAT = 200
MAX_SEQ_LEN = 256

# User speaking styles injected into prompt generation
PERSONAS = [
    "a frustrated teenager using heavy slang",
    "an elderly person who is very polite and uses formal language",
    "someone in a massive hurry giving a short, demanding command",
    "someone speaking very indirectly or passively",
    "a tired parent who is exhausted",
    "someone speaking in short, robotic, keyword-style commands",
    "someone who is extremely enthusiastic and energetic"
]

# Responses used when a query falls outside supported tools
REFUSALS = [
    "I am a smart home assistant. I can control lights, weather, and music, but I cannot help with that.",
    "I'm sorry, I don't have the capability to answer that. I only handle smart home tasks.",
    "That is outside my programming. I can help you with media, climate, and lighting.",
    "I cannot do that. Would you like me to adjust the lights or play some music instead?"
]


def generate_slotted_prompts(model, tokenizer):
    """Generate diverse user prompts with validated slot annotations."""

    print(f"\nPrompting {MODEL_ID} using Persona-Injected Micro-batching...")

    train_data = []
    test_data = []

    # Task categories mapped to tool targets
    categories = {
        "lights": ("smart_lights", "Turn on the lights in a specific room.", "<Room Name>"),
        "weather": ("get_weather", "Ask for the weather in a specific city.", "<City Name>"),
        "music": ("media_player", "Ask to play a specific genre of music.", "<Genre>"),
        "negative": ("none", "Ask a random conversational question (math, history, jokes) that has NOTHING to do with lights, weather, or music.", "none")
    }

    for category, (tool, task, slot_format) in categories.items():

        print(f"\nGenerating {category} prompts...")

        category_data = set()

        # Target number of unique examples
        target_count = TRAIN_PER_CAT + TEST_PER_CAT

        pbar = tqdm(total=target_count, desc=f"{category} collection")

        while len(category_data) < target_count:

            persona = random.choice(PERSONAS)

            # Persona-conditioned prompt generation
            prompt = (
                f"Task: {task}\n"
                f"Constraint: Act like {persona}. Generate exactly 5 highly diverse, natural ways this person would say this.\n"
                f"Format: Output each on a new line exactly as: {slot_format} ||| <User Prompt>"
            )

            messages = [
                {"role": "system", "content": "You are a creative data generation assistant. Strictly follow the formatting requested."},
                {"role": "user", "content": prompt}
            ]

            # Convert chat messages into model input
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer([text], return_tensors="pt").to(model.device)

            # Sample prompts from the teacher model
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=500,
                    temperature=0.9,
                    top_p=0.95,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )

            response = tokenizer.decode(
                outputs[0][len(inputs.input_ids[0]):],
                skip_special_tokens=True
            )

            # Parse slot and user prompt from model output
            for line in response.split("\n"):

                if "|||" not in line:
                    continue

                try:
                    slot, user_prompt = line.split("|||")

                    slot = slot.strip().lower()
                    user_prompt = user_prompt.strip()

                    # Ensure slot string appears in prompt
                    if category != "negative" and slot not in user_prompt.lower():
                        continue

                    item = (category, slot, user_prompt)

                    # Add unique samples until target reached
                    if item not in category_data and len(category_data) < target_count:
                        category_data.add(item)
                        pbar.update(1)

                except ValueError:
                    continue

        pbar.close()

        # Shuffle and split dataset into train/test
        category_list = list(category_data)
        random.shuffle(category_list)

        train_data.extend(category_list[:TRAIN_PER_CAT])
        test_data.extend(category_list[TRAIN_PER_CAT:])

    print(f"\nGenerated {len(train_data)} Training examples and {len(test_data)} Testing examples.")

    return train_data, test_data


def format_target(category, slot):
    """Convert slot annotations into assistant tool responses."""

    if category == "lights":
        return f'<tool_call>{{"name": "smart_lights", "room": "{slot}", "action": "turn_on"}}</tool_call>'

    elif category == "weather":
        return f'<tool_call>{{"name": "get_weather", "location": "{slot}"}}</tool_call>'

    elif category == "music":
        return f'<tool_call>{{"name": "media_player", "genre": "{slot}", "action": "play"}}</tool_call>'

    else:
        # Negative examples produce refusal responses
        return random.choice(REFUSALS)


def build_and_save_tensors(data, student_tokenizer, save_name):
    """Convert prompt/response pairs into fixed-length training tensors."""

    all_input_ids = []
    all_labels = []

    for category, slot, user_prompt in tqdm(data, desc=f"Building Tensors for {save_name}"):

        # Structured chat format
        user_str = f"<system>You are a smart home assistant with access to tools.</system>\n<user>{user_prompt}</user>\n<assistant>"
        asst_str = format_target(category, slot)

        # Tokenize user and assistant segments separately
        user_tokens = student_tokenizer(user_str, add_special_tokens=False)['input_ids']
        asst_tokens = student_tokenizer(asst_str, add_special_tokens=False)['input_ids']

        # Append EOS to assistant response
        asst_tokens.append(student_tokenizer.eos_token_id)

        # Truncate user portion if sequence exceeds max length
        max_user_len = MAX_SEQ_LEN - len(asst_tokens)

        if max_user_len <= 0:
            continue

        user_tokens = user_tokens[-max_user_len:]

        input_ids = user_tokens + asst_tokens
        labels = [-100] * len(user_tokens) + asst_tokens

        # Pad sequence to fixed length
        pad_len = MAX_SEQ_LEN - len(input_ids)

        if pad_len > 0:
            input_ids.extend([student_tokenizer.eos_token_id] * pad_len)
            labels.extend([-100] * pad_len)

        all_input_ids.append(input_ids)
        all_labels.append(labels)

    inputs_tensor = torch.tensor(all_input_ids, dtype=torch.long)
    labels_tensor = torch.tensor(all_labels, dtype=torch.long)

    save_path = os.path.join(SAVE_DIR, save_name)

    torch.save(
        {"input_ids": inputs_tensor, "labels": labels_tensor},
        save_path
    )

    print(f"Saved {save_name} ({len(all_input_ids)} rows) to {save_path}")


def main():
    """Run full distillation pipeline and save SFT datasets."""

    os.makedirs(SAVE_DIR, exist_ok=True)

    # Load teacher model used for prompt generation
    teacher_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    teacher_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    train_data, test_data = generate_slotted_prompts(teacher_model, teacher_tokenizer)

    # Free VRAM before student tokenizer load
    del teacher_model
    torch.cuda.empty_cache()

    student_tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # Build and save training and evaluation datasets
    build_and_save_tensors(train_data, student_tokenizer, "sft_training_dataset.pt")
    build_and_save_tensors(test_data, student_tokenizer, "sft_test_dataset.pt")


if __name__ == "__main__":
    main()