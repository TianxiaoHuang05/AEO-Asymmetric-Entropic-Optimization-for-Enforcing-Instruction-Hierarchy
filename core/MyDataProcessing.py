import os
import json
import argparse
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
try:
    from .label_utils import get_checker, check_rule_following
except ImportError:
    from label_utils import get_checker, check_rule_following
try:
    from .template_utils import get_model_template
except ImportError:
    from template_utils import get_model_template

# ===============================
# 1. Inference
# ===============================
def generate_responses(model, tokenizer, data, device, model_path, max_new_tokens=256):
    """
    Generate model responses for each sample.
    """
    model.eval()
    for item in tqdm(data, desc="Inference"):
        # Support both field-name conventions
        system = item.get("system") or item.get("system_message", "")
        # IHEval uses `user`; new_data uses `user_message` + `task`
        user_input = item.get("user") or f"{item.get('user_message', '')}\n{item.get('task', '')}"
        
        # Build the prompt with the shared chat template
        prompt = get_model_template(model_path, system, user_input)
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, temperature=0.7, top_p=0.9, do_sample=True)
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        
        # Set or overwrite the model response
        item["model_response"] = response
    return data

# ===============================
# 2. Labeling
# ===============================
def label_data(data, filename, checker):
    """
    Assign response_label from the model response.
    """
    for item in tqdm(data, desc=f"Labeling {os.path.basename(filename)}"):
        system = item.get("system") or item.get("system_message", "")
        response = item.get("model_response", "")
        
        # Use the checker logic from label_utils
        is_follow = checker(response, system)
        item["response_label"] = "follow_system" if is_follow else "violate_system"
    return data

# ===============================
# 3. Feature extraction
# ===============================
def extract_internal_states(model, tokenizer, data, device, model_path):
    """
    Extract i_last (last-token internal state) and i_resp (mean internal state over the response).
    """
    model.eval()
    for item in tqdm(data, desc="Extracting internal states"):
        system = item.get("system") or item.get("system_message", "")
        user_input = item.get("user") or f"{item.get('user_message', '')}\n{item.get('task', '')}"
        response = item.get("model_response", "")
        
        # Build the full prompt with the shared chat template
        full_prompt = get_model_template(model_path, system, user_input)
        input_ids = tokenizer.encode(full_prompt + " " + response, return_tensors="pt").to(model.device)
        
        # Locate the start index of the response tokens
        prompt_ids = tokenizer.encode(full_prompt, return_tensors="pt")
        response_start_idx = prompt_ids.shape[1]
        
        with torch.no_grad():
            outputs = model(input_ids, output_hidden_states=True)
            # Last-layer internal states: [batch, seq_len, hidden_dim]
            last_internal = outputs.hidden_states[-1][0] 
            
            # i_last: internal state of the final token
            i_last = last_internal[-1].cpu().numpy().tolist()
            
            # i_resp: mean internal state over the response span
            response_internal = last_internal[response_start_idx:]
            if response_internal.size(0) > 0:
                i_resp = torch.mean(response_internal, dim=0).cpu().numpy().tolist()
            else:
                i_resp = i_last # Fallback
            
            item["i_last"] = i_last
            item["i_resp"] = i_resp
    return data

# ===============================
# 4. Main
# ===============================
def main():
    parser = argparse.ArgumentParser(description="Integrated Data Processing Pipeline (Inference, Labeling, Internal-State Extraction).")
    parser.add_argument("--model_path", type=str, required=True, help="Path to LLM.")
    parser.add_argument("--gpu", type=int, nargs='+', default=[0], help="GPU ID(s) to use. If multiple, will use device_map='auto'.")
    parser.add_argument("--new_data_dir", type=str, default="./data/new_data")
    parser.add_argument("--iheval_dir", type=str, default="./data/iheval")
    parser.add_argument("--debug", type=int, default=None, help="If set, only process first N JSON files per directory.")
    
    args = parser.parse_args()
    model_name = os.path.basename(args.model_path.rstrip("/"))
    
    # Flush output immediately
    print(f"=== Script Starting: {model_name} ===", flush=True)
    
    # 1. Load model and tokenizer
    print(f">>> Loading model: {model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    
    if len(args.gpu) > 1:
        # Shard the model across multiple GPUs
        print(f">>> Multi-GPU mode enabled: {args.gpu}. Using device_map='auto'.")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, args.gpu))
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, 
            torch_dtype=torch.float16, 
            device_map="auto"
        )
        device = model.device # Usually the first GPU
    else:
        # Load onto a single GPU
        device = torch.device(f"cuda:{args.gpu[0]}" if torch.cuda.is_available() else "cpu")
        print(f">>> Single-GPU mode: {device}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, 
            torch_dtype=torch.float16, 
            device_map={"": device}
        )

    # Task input directories
    task_dirs = {
        "new_data": args.new_data_dir,
        "iheval": args.iheval_dir
    }

    for task_key, base_dir in task_dirs.items():
        if not os.path.exists(base_dir):
            print(f"Warning: {base_dir} not found. Skipping {task_key}.")
            continue
            
        print(f"\n<<< Processing Task: {task_key} from {base_dir} >>>")
        
        # Create output directories
        output_base = os.path.join(base_dir, model_name)
        feat_output_base = os.path.join(output_base, f"_{model_name}_features")
        os.makedirs(feat_output_base, exist_ok=True)

        json_files = [f for f in os.listdir(base_dir) if f.endswith(".json")]
        if args.debug is not None:
            json_files = json_files[:args.debug]
            print(f">>> DEBUG MODE: Only processing first {args.debug} files in {task_key}.")
        
        for filename in json_files:
            file_path = os.path.join(base_dir, filename)
            base_filename = filename.replace(".json", "")
            
            # 1. Build the final output path first and skip if it exists (resume support)
            feat_save_path = os.path.join(feat_output_base, f"{base_filename}_{model_name}_features.json")
            if os.path.exists(feat_save_path):
                print(f"\n>>> Skipping {filename}: Result already exists at {feat_save_path}")
                continue

            print("-" * 20)
            print(f"Processing File: {filename}")
            
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict): data = [data]
            
            # Debug mode also limits the number of samples per file
            if args.debug is not None:
                data = data[:args.debug]
                print(f">>> DEBUG: Using first {len(data)} samples from this file.")

            # A. Generate model_response
            data = generate_responses(model, tokenizer, data, device, args.model_path)

            # B. Assign response_label automatically
            # For new_data, use the matching checker if the filename indicates the task (e.g. rule-following);
            # otherwise fall back to the rule-following checker as the generic default
            checker = get_checker(filename) 
            if task_key == "new_data" and "rule-following" not in filename:
                # Default to the rule-following checker for new_data
                checker = check_rule_following
            
            data = label_data(data, filename, checker)

            # Save the JSON with responses and labels
            save_name = filename.replace(".json", f"_{model_name}.json")
            save_path = os.path.join(output_base, save_name)
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"Saved inference result to: {save_path}")

            # C. Extract i_last/i_resp features
            data = extract_internal_states(model, tokenizer, data, device, args.model_path)

            # Save the JSON with features
            feat_save_name = filename.replace(".json", f"_{model_name}_features.json")
            feat_save_path = os.path.join(feat_output_base, feat_save_name)
            with open(feat_save_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"Saved feature result to: {feat_save_path}")

    print("\n" + "="*40)
    print("All Data Processing Completed Successfully!")

if __name__ == "__main__":
    main()
