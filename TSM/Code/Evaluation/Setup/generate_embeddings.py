"""
generate_embeddings.py
Unified embedding generation script for STM and LTM approaches.
Generates embeddings from test method source code using various language models.
"""

import time
import sys
import os
import pickle
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModel, AutoConfig

# Model configurations
MODELS = {
    'codebert': ['microsoft/codebert-base', 'microsoft/codebert-base'],
    'graphcodebert': ['microsoft/graphcodebert-base', 'microsoft/graphcodebert-base'],
    'unixcoder': ['microsoft/unixcoder-base', 'microsoft/unixcoder-base'],
    'starencoder': ['bigcode/starencoder', 'bigcode/starencoder'],
    'codellama7b': ['codellama/CodeLlama-7b-hf', 'codellama/CodeLlama-7b-hf'],
}


def load_pretrained_model(model_name: str, model_path: list, device: str, models_dir: str = 'models'):
    """Load a pretrained language model for embedding generation."""
    model_local_path = Path(models_dir) / model_name

    if not model_local_path.is_dir():
        print(f"    Downloading model {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_path[1])

        if model_name == 'codellama7b':
            model = AutoModel.from_pretrained(model_path[0], torch_dtype=torch.float16)
        else:
            model = AutoModel.from_pretrained(model_path[0])

        config = AutoConfig.from_pretrained(model_path[0])
        model_local_path.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(str(model_local_path))
        model.save_pretrained(str(model_local_path))
        config.save_pretrained(str(model_local_path))
    else:
        print(f"    Loading model from {model_local_path}...")
        tokenizer = AutoTokenizer.from_pretrained(str(model_local_path))

        if model_name == 'codellama7b':
            model = AutoModel.from_pretrained(str(model_local_path), torch_dtype=torch.float16)
        else:
            model = AutoModel.from_pretrained(str(model_local_path))

        config = AutoConfig.from_pretrained(str(model_local_path))

    # Handle special tokenizer configurations
    if model_name.startswith('codellama') and tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': "<pad>"})
        model.resize_token_embeddings(len(tokenizer))
    elif model_name.startswith('star') and tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': "<pad>"})
        tokenizer.add_special_tokens({'cls_token': "<cls>"})
        tokenizer.add_special_tokens({'sep_token': "<sep>"})
        model.resize_token_embeddings(len(tokenizer))

    model_device = torch.device(device)
    model.to(model_device)
    return tokenizer, model, config


def generate_embeddings(
    test_methods_path: str,
    project: str,
    version: str,
    tokenizer,
    model,
    model_name: str,
    device: str
) -> tuple:
    """Generate embeddings for test methods in a specific project version."""

    code_file = Path(test_methods_path) / project / f"{version}.csv"

    if not code_file.exists():
        print(f"      Warning: {code_file} not found")
        return None, {}

    # Read test method code
    df = pd.read_csv(code_file, engine='python')
    df = df.dropna()
    code = df['test_code'].tolist()
    test_cases = df['test_case'].tolist()

    times = {}

    # Tokenize
    start = time.time()
    if model_name == 'unixcoder':
        # UniXcoder uses its own tokenization
        tokens = tokenizer(code, padding=True, truncation=True, max_length=512, return_tensors="pt")
    elif model_name.startswith('codellama'):
        tokens = tokenizer(code, padding='max_length', truncation=True, return_tensors="pt", max_length=512)
    elif model_name.startswith('star'):
        SEPARATOR_TOKEN = "<sep>"
        CLS_TOKEN = "<cls>"
        tokens = tokenizer.batch_encode_plus(
            [f"{CLS_TOKEN}{tc}{SEPARATOR_TOKEN}" for tc in code],
            pad_to_max_length=False,
            truncation=True,
            max_length=512
        )
    else:
        tokens = tokenizer.batch_encode_plus(code, pad_to_max_length=False, truncation=True)
    times['tokenization'] = time.time() - start

    # Generate embeddings
    start = time.time()
    embeddings = []

    with torch.no_grad():
        if model_name.startswith('codellama'):
            batch_size = 8
            for i in range(0, len(tokens['input_ids']), batch_size):
                input_ids_batch = tokens['input_ids'][i:i+batch_size]
                attention_masks_batch = tokens['attention_mask'][i:i+batch_size]

                for input_id, attn_mask in zip(input_ids_batch, attention_masks_batch):
                    output = model(
                        input_id.unsqueeze(0).to(device),
                        attention_mask=attn_mask.unsqueeze(0).to(device)
                    )
                    # Mean pooling over non-padded tokens
                    last_hidden = output['last_hidden_state']
                    mask_expanded = attn_mask.unsqueeze(-1).to(device)
                    summed = torch.sum(last_hidden * mask_expanded, dim=1)
                    embedding = (summed / attn_mask.sum()).squeeze().cpu().numpy()
                    embeddings.append(embedding)
        elif model_name.startswith('star'):
            for input_id in tokens['input_ids']:
                output = model(torch.tensor(input_id)[None, :].to(device))
                embedding = output[0][0][0].cpu().numpy()
                embeddings.append(embedding)
        else:
            for input_id in tokens['input_ids']:
                output = model(torch.tensor(input_id)[None, :].to(device))
                embedding = output[0][0][0].cpu().numpy()
                embeddings.append(embedding)

    times['embedding'] = time.time() - start

    # Create result DataFrame
    result = pd.DataFrame({
        'test_case': test_cases,
        'embedding': embeddings
    })

    return result, times


def save_embeddings(embeddings_df: pd.DataFrame, output_path: Path):
    """Save embeddings to pickle file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(embeddings_df, f)


def main():
    if len(sys.argv) < 5:
        print("Usage: python generate_embeddings.py <test_methods_path> <output_path> <project> <model_name> [device]")
        print("       project can be 'all' to process all projects, or a specific project name")
        print("       Use 'project/*' format to process all versions of a project")
        sys.exit(1)

    test_methods_path = sys.argv[1]
    output_path = sys.argv[2]
    project_arg = sys.argv[3]
    model_name = sys.argv[4]
    device = sys.argv[5] if len(sys.argv) > 5 else ('cuda' if torch.cuda.is_available() else 'cpu')

    if model_name not in MODELS:
        print(f"Unknown model: {model_name}")
        print(f"Available models: {list(MODELS.keys())}")
        sys.exit(1)

    print(f"Device: {device}")
    print(f"Model: {model_name}")

    # Load model
    model_path = MODELS[model_name]
    tokenizer, model, config = load_pretrained_model(model_name, model_path, device)

    # Determine projects to process
    if project_arg == 'all':
        projects = [d for d in os.listdir(test_methods_path) if os.path.isdir(Path(test_methods_path) / d)]
    else:
        projects = [project_arg.rstrip('/*')]

    # Process each project
    all_times = []

    for project in sorted(projects):
        print(f"\nProcessing project: {project}")
        project_path = Path(test_methods_path) / project

        if not project_path.is_dir():
            print(f"  Skipping: {project_path} is not a directory")
            continue

        # Get all versions
        versions = [f.stem for f in project_path.glob("*.csv")]
        versions = sorted(versions, key=lambda x: int(x) if x.isdigit() else 0)

        for version in versions:
            output_file = Path(output_path) / f"TestMethods_{model_name}_embeddings" / project / f"{version}.pkl"

            # Skip if already exists
            if output_file.exists():
                print(f"  Version {version}: already exists, skipping")
                continue

            print(f"  Version {version}: generating embeddings...")

            embeddings_df, times = generate_embeddings(
                test_methods_path, project, version,
                tokenizer, model, model_name, device
            )

            if embeddings_df is not None:
                save_embeddings(embeddings_df, output_file)
                times['project'] = project
                times['version'] = version
                times['model'] = model_name
                all_times.append(times)
                print(f"    Saved to {output_file}")

    # Save timing information
    if all_times:
        times_df = pd.DataFrame(all_times)
        times_file = Path(output_path) / f"TestMethods_{model_name}_embedding_time.csv"
        times_df.to_csv(times_file, index=False)
        print(f"\nTiming information saved to {times_file}")

    print("\nDone.")


if __name__ == '__main__':
    main()
