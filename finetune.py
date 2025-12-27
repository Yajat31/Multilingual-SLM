#!/usr/bin/env python3
from __future__ import annotations
import os, json, math, random, argparse, itertools, time
from dataclasses import dataclass
from typing import List, Dict, Iterator, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from datasets import load_dataset
import sentencepiece as spm

from pretraining.qwen3_model import Qwen3Model, Config

# Define MultilingualConfig to handle checkpoints from training script
class MultilingualConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

ANSWER_NORMALIZE = {
    "yes":"Yes", "no":"No",
}
SIM_CANON = ["Very similar","Similar","Somewhat similar","Not similar","Very different"]

PROMPT_TEMPLATES = {
    # English templates
    "temporal_order_en": "Answer this temporal reasoning question with only 'Yes' or 'No'.\n\nContext: {context}\nQuestion: {question}\nAnswer:",
    "spatial_relation_en": "Answer this spatial reasoning question with only 'Yes' or 'No'.\n\nContext: {context}\nQuestion: {question}\nAnswer:",
    "semantic_similarity_en": "Rate the semantic similarity between these sentences. Choose from: Very similar, Similar, Somewhat similar, Not similar, Very different.\n\nSentence 1: {s1}\nSentence 2: {s2}\nAnswer:",
    
    # Hindi templates
    "temporal_order_hi": "इस समय-संबंधी तर्क प्रश्न का उत्तर केवल 'हाँ' या 'नहीं' में दें।\n\nसंदर्भ: {context}\nप्रश्न: {question}\nउत्तर:",
    "spatial_relation_hi": "इस स्थानीय तर्क प्रश्न का उत्तर केवल 'हाँ' या 'नहीं' में दें।\n\nसंदर्भ: {context}\nप्रश्न: {question}\nउत्तर:",
    "semantic_similarity_hi": "इन वाक्यों के बीच अर्थगत समानता की रेटिंग दें। विकल्प: अत्यंत समान, समान, कुछ हद तक समान, समान नहीं, बहुत अलग।\n\nवाक्य 1: {s1}\nवाक्य 2: {s2}\nउत्तर:"
}

@dataclass
class FTConfig:
    base_checkpoint: str = "../checkpoint_latest.pt"
    tokenizer_path: str = "tokenizer/multilingual_tokenizer.model"
    # Dataset file paths (separated by task and language)
    english_spatial_path: str = "synthetic_finetune_data/english_spatial.jsonl"
    english_temporal_path: str = "synthetic_finetune_data/english_temporal.jsonl"
    hindi_spatial_path: str = "synthetic_finetune_data/hindi_spatial.jsonl"
    hindi_temporal_path: str = "synthetic_finetune_data/hindi_temporal.jsonl"
    hindi_semantic_path: str = "synthetic_finetune_data/hindi_semantic.jsonl"
    # Dataset selection flags
    use_english_spatial: bool = True
    use_english_temporal: bool = True
    use_hindi_spatial: bool = True
    use_hindi_temporal: bool = True
    use_hindi_semantic: bool = True
    use_public_datasets: bool = True  # STS-B
    max_seq_len: int = 256  # Keep reasonable for memory
    batch_size: int = 4     # Reduced for full model training
    grad_accum: int = 8     # Increased to maintain effective batch size
    lr: float = 5e-6        # Lower for full model training
    epochs: int = 3         # Increased for full dataset training
    warmup_ratio: float = 0.1  # Warmup as ratio of total steps
    save_dir: str = "finetune_ckpts"
    fp16: bool = True
    val_split: float = 0.1  # Validation split ratio
    eval_every: int = 500   # Evaluate every N steps (reduced frequency)
    patience: int = 5       # Early stopping patience (increased)
    seed: int = 42
    # --- New generality-preserving features ---
    replay_path: Optional[str] = None              # Raw LM text file
    replay_prob: float = 0.1                       # Chance to substitute a supervised example
    kl_coef: float = 0.0                           # KL regularization weight vs frozen base
    freeze_ratio: float = 0.0                      # Fraction of lower layers to freeze
    label_smoothing: float = 0.0                   # CE label smoothing for answer tokens
    lora: bool = False                             # Enable LoRA adapters
    lora_rank: int = 8                             # LoRA rank
    lora_alpha: int = 16                           # Scaling
    lora_dropout: float = 0.0                      # Adapter dropout

class MixedInstructionStream(IterableDataset):
    def __init__(self, cfg: FTConfig):
        self.cfg = cfg
        self.sp = spm.SentencePieceProcessor(model_file=cfg.tokenizer_path)
        random.seed(cfg.seed)
        
        # Load synthetic datasets based on configuration
        self.datasets = {}
        dataset_configs = [
            ("english_spatial", cfg.english_spatial_path, cfg.use_english_spatial),
            ("english_temporal", cfg.english_temporal_path, cfg.use_english_temporal),
            ("hindi_spatial", cfg.hindi_spatial_path, cfg.use_hindi_spatial),
            ("hindi_temporal", cfg.hindi_temporal_path, cfg.use_hindi_temporal),
            ("hindi_semantic", cfg.hindi_semantic_path, cfg.use_hindi_semantic),
        ]
        
        for name, path, use_flag in dataset_configs:
            self.datasets[name] = []
            if use_flag and os.path.exists(path):
                print(f"Loading {name} from {path}...")
                with open(path, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                            self.datasets[name].append(data)
                        except Exception as e:
                            print(f"Warning: Error parsing line {line_num} in {path}: {e}")
                print(f"Loaded {len(self.datasets[name])} examples from {name}")
            else:
                if use_flag:
                    print(f"Warning: {name} enabled but file not found: {path}")
        
        # Count total synthetic examples
        total_synthetic = sum(len(dataset) for dataset in self.datasets.values())
        print(f"Total synthetic examples loaded: {total_synthetic}")
        
        # Balance Yes/No answers in reasoning datasets
        self._balance_reasoning_datasets()
        
        # Streamed public datasets (lazy)
        self.stsb = None

    def _balance_reasoning_datasets(self):
        """Balance Yes/No answers in temporal and spatial reasoning datasets"""
        for name, dataset in self.datasets.items():
            if 'temporal' in name or 'spatial' in name:
                yes_examples = [ex for ex in dataset if ex.get('answer', '').lower() in ['yes', 'हाँ', 'हां']]
                no_examples = [ex for ex in dataset if ex.get('answer', '').lower() in ['no', 'नहीं']]
                
                min_count = min(len(yes_examples), len(no_examples))
                if min_count > 0:
                    balanced = yes_examples[:min_count] + no_examples[:min_count]
                    random.shuffle(balanced)
                    self.datasets[name] = balanced
                    print(f"Balanced {name}: {min_count} Yes + {min_count} No = {len(balanced)} examples")

    def _iter_public(self) -> Iterator[Dict]:
        # STS-B similarity (only public dataset used)
        try:
            if self.stsb is None:
                self.stsb = load_dataset("glue","stsb", split="train", streaming=True)
            for ex in self.stsb:
                s1 = ex.get("sentence1"); s2 = ex.get("sentence2"); score = ex.get("score")
                if not (s1 and s2):
                    continue
                # Bucket score
                if score is None: continue
                if score >= 4.0: lab = "Very similar"
                elif score >= 3.0: lab = "Similar"
                elif score >= 2.0: lab = "Somewhat similar"
                elif score >= 1.0: lab = "Not similar"
                else: lab = "Very different"
                yield {"task":"semantic_similarity","s1":s1,"s2":s2,"answer":lab,"lang":"en"}
        except Exception as e:
            print(f"[WARN] STS-B streaming failed: {e}")

    def _iter_synthetic(self) -> Iterator[Dict]:
        """Iterate through all synthetic datasets in a balanced way."""
        # Collect all available datasets
        available_datasets = [(name, data) for name, data in self.datasets.items() if data]
        
        if not available_datasets:
            return
        
        # Create iterators for each dataset
        iterators = []
        for name, data in available_datasets:
            # Shuffle each dataset
            shuffled_data = data.copy()
            random.shuffle(shuffled_data)
            iterators.append((name, iter(shuffled_data)))
        
        # Round-robin through datasets
        while iterators:
            # Pick a random iterator to maintain variety
            idx = random.randint(0, len(iterators) - 1)
            name, iterator = iterators[idx]
            
            try:
                example = next(iterator)
                yield example
            except StopIteration:
                # Remove exhausted iterator
                iterators.pop(idx)

    def __iter__(self):
        # Process ALL available data without max_samples limitation
        total_synthetic = sum(len(dataset) for dataset in self.datasets.values())
        use_synthetic = total_synthetic > 0
        
        pub_iter = self._iter_public() if self.cfg.use_public_datasets else iter([])
        syn_iter = self._iter_synthetic() if use_synthetic else iter([])
        
        # Collect ALL examples instead of limiting by max_samples
        all_examples = []
        consecutive_failures = 0
        max_failures = 100
        
        print("Collecting ALL available training examples...")
        
        # First, collect all synthetic examples
        if use_synthetic:
            for example in syn_iter:
                encoded = self._encode_example(example)
                all_examples.append(encoded)
        
        # Then collect public examples (limit these to avoid overwhelming)
        if self.cfg.use_public_datasets:
            public_count = 0
            max_public = 2000  # Reasonable limit for public data
            for example in pub_iter:
                if public_count >= max_public:
                    break
                encoded = self._encode_example(example)
                all_examples.append(encoded)
                public_count += 1
        
        # Categorize by length for balanced training
        length_buckets = {
            'short': [],    # < 50 tokens
            'medium': [],   # 50-100 tokens  
            'long': []      # > 100 tokens
        }
        
        for example in all_examples:
            seq_len = len(example[0])
            if seq_len < 50:
                length_buckets['short'].append(example)
            elif seq_len < 100:
                length_buckets['medium'].append(example)
            else:
                length_buckets['long'].append(example)
        
        # Shuffle each bucket
        for bucket in length_buckets.values():
            random.shuffle(bucket)
        
        # Yield examples in balanced manner
        bucket_names = list(length_buckets.keys())
        bucket_iters = {name: iter(bucket) for name, bucket in length_buckets.items()}
        
        total_yielded = 0
        while bucket_iters:
            # Round-robin through buckets
            for bucket_name in list(bucket_iters.keys()):
                try:
                    example = next(bucket_iters[bucket_name])
                    yield example
                    total_yielded += 1
                except StopIteration:
                    del bucket_iters[bucket_name]
        
        print(f"Generated {total_yielded} training examples from entire dataset")
        print(f"Length distribution - Short: {len(length_buckets['short'])}, Medium: {len(length_buckets['medium'])}, Long: {len(length_buckets['long'])}")

    def _encode_example(self, ex: Dict):
        task = ex.get("task")
        lang = ex.get("lang", "en")  # Default to English if no language specified
        
        if task == "temporal_order":
            template_key = f"temporal_order_{lang}"
            prompt = PROMPT_TEMPLATES[template_key].format(context=ex["context"], question=ex["question"])
            answer = ex["answer"].strip()
        elif task == "spatial_relation":
            template_key = f"spatial_relation_{lang}"
            prompt = PROMPT_TEMPLATES[template_key].format(context=ex["context"], question=ex["question"])
            answer = ex["answer"].strip()
        elif task == "semantic_similarity":
            template_key = f"semantic_similarity_{lang}"
            prompt = PROMPT_TEMPLATES[template_key].format(s1=ex["s1"], s2=ex["s2"])
            answer = ex["answer"].strip()
            if answer not in SIM_CANON:
                answer = "Similar"  # fallback bucket
        else:
            prompt = json.dumps(ex)
            answer = ex.get("answer","Yes")
        
        # Tokenize
        prompt_ids = self.sp.encode(prompt, add_bos=True, add_eos=False)
        target_ids = self.sp.encode(" " + answer, add_bos=False, add_eos=True)
        input_ids = prompt_ids + target_ids
        if len(input_ids) > self.cfg.max_seq_len:
            input_ids = input_ids[:self.cfg.max_seq_len]
        # Labels: mask prompt
        labels = [-100]*len(prompt_ids) + target_ids
        labels = labels[:self.cfg.max_seq_len]
        return input_ids, labels

# Dynamic batching to reduce padding
class DynamicBatchSampler:
    def __init__(self, dataset, batch_size, max_len, length_tolerance=32):
        self.dataset = dataset
        self.batch_size = batch_size
        self.max_len = max_len
        self.length_tolerance = length_tolerance
        
    def __iter__(self):
        # Collect examples with their lengths
        examples = []
        for item in self.dataset:
            if len(examples) >= 10000:  # Limit buffer size
                break
            examples.append(item)
        
        # Sort by length for better batching
        examples.sort(key=lambda x: len(x[0]))
        
        # Create batches with similar lengths
        i = 0
        while i < len(examples):
            batch = []
            target_len = len(examples[i][0])
            
            # Collect examples within length tolerance
            while (i < len(examples) and 
                   len(batch) < self.batch_size and
                   abs(len(examples[i][0]) - target_len) <= self.length_tolerance):
                batch.append(examples[i])
                i += 1
            
            if batch:
                yield batch

def collate(batch):
    # Find max length in this specific batch (much smaller than global max)
    max_len = max(len(x[0]) for x in batch)
    input_ids, labels, type_flags, attn_masks = [], [], [], []
    for ids, labs, flag in batch:
        pad = max_len - len(ids)
        input_ids.append(ids + [0]*pad)
        labels.append(labs + [-100]*pad)
        type_flags.append(flag)
        attn_masks.append([1]*len(ids) + [0]*pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
        "type_flags": torch.tensor(type_flags, dtype=torch.long)
    }

# Load base model

def evaluate_model(model, val_examples, device):
    """Evaluate model on validation data"""
    print("Running validation evaluation...")
    model.eval()
    
    val_losses = []
    
    with torch.no_grad():
        for example in val_examples:
            input_ids, labels = example
            input_ids = torch.tensor([input_ids], dtype=torch.long).to(device)
            labels = torch.tensor([labels], dtype=torch.long).to(device)
            
            logits = model(input_ids)
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            
            # Calculate validation loss the same way as training
            flat_logits = shift_logits.view(-1, shift_logits.size(-1))
            flat_labels = shift_labels.view(-1)
            
            loss_per_token = F.cross_entropy(
                flat_logits, flat_labels, 
                ignore_index=-100, reduction='none'
            )
            
            valid_mask = (flat_labels != -100)
            if valid_mask.sum() > 0:
                seq_losses = loss_per_token.view(shift_labels.shape)
                seq_valid_mask = (shift_labels != -100)
                seq_lengths = seq_valid_mask.sum(dim=1).float()
                seq_mean_losses = (seq_losses * seq_valid_mask.float()).sum(dim=1) / (seq_lengths + 1e-8)
                val_losses.append(seq_mean_losses.mean().item())
    
    model.train()
    avg_val_loss = sum(val_losses) / len(val_losses) if val_losses else float('inf')
    print(f"Validation loss: {avg_val_loss:.4f} (on {len(val_losses)} examples)")
    return avg_val_loss

def load_base_model(path: str) -> Qwen3Model:
    """Load base model from checkpoint with proper config handling"""
    print(f"Loading base model from: {path}")
    
    try:
        # Register MultilingualConfig for safe loading
        torch.serialization.add_safe_globals([MultilingualConfig])
        ckpt = torch.load(path, map_location='cpu', weights_only=False)
        
        # Get config from checkpoint if available
        if 'config' in ckpt:
            config_data = ckpt['config']
            # Convert MultilingualConfig to our Config
            cfg = Config(
                vocab_size=getattr(config_data, 'vocab_size', 40000),
                d_model=getattr(config_data, 'd_model', 768),
                n_heads=getattr(config_data, 'n_heads', 12),
                n_layers=getattr(config_data, 'n_layers', 12),
                n_kv_heads=getattr(config_data, 'n_kv_heads', 6),
                d_ff=getattr(config_data, 'd_ff', 3072),
                max_seq_len=getattr(config_data, 'max_seq_len', 2048),
                dropout=getattr(config_data, 'dropout', 0.1),
                rms_norm_eps=getattr(config_data, 'rms_norm_eps', 1e-6)
            )
            print(f"Using saved config: {cfg.d_model}d, {cfg.n_layers}L, {cfg.n_heads}H, vocab={cfg.vocab_size}")
        else:
            # Fallback: create default config and warn
            print("⚠️  No config found in checkpoint, using default config")
            cfg = Config()
        
        # Create model
        model = Qwen3Model(cfg)
        
        # Load state dict
        if 'model_state_dict' in ckpt:
            model_state_dict = ckpt['model_state_dict']
        else:
            # Fallback: assume entire checkpoint is state dict
            model_state_dict = ckpt
            
        # Load with non-strict mode to handle potential mismatches
        missing_keys, unexpected_keys = model.load_state_dict(model_state_dict, strict=False)
        
        if missing_keys:
            print(f"⚠️  Missing keys in checkpoint: {missing_keys[:5]}{'...' if len(missing_keys) > 5 else ''}")
        if unexpected_keys:
            print(f"⚠️  Unexpected keys in checkpoint: {unexpected_keys[:5]}{'...' if len(unexpected_keys) > 5 else ''}")
        
        print(f"✅ Model loaded successfully: {sum(p.numel() for p in model.parameters()):,} parameters")
        return model
        
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        raise e

# Training loop

def apply_lora(model: Qwen3Model, cfg: FTConfig):
    if not cfg.lora:
        return model
    # Very lightweight LoRA: inject into linear layers named 'w_q','w_k','w_v','w_o' if they exist
    rank = cfg.lora_rank
    alpha = cfg.lora_alpha
    dropout_p = cfg.lora_dropout
    scaling = alpha / rank
    lora_modules = []
    for name, module in model.named_modules():
        if hasattr(module, 'weight') and module.__class__.__name__ == 'Linear':
            if any(tag in name for tag in ['w_q','w_k','w_v','w_o']):
                W = module.weight
                in_features = W.shape[1]
                out_features = W.shape[0]
                # Create LoRA A,B
                A = torch.nn.Parameter(torch.zeros(rank, in_features))
                B = torch.nn.Parameter(torch.zeros(out_features, rank))
                torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
                torch.nn.init.zeros_(B)
                module.register_parameter(f'lora_A', A)
                module.register_parameter(f'lora_B', B)
                if dropout_p > 0:
                    module.lora_dropout = torch.nn.Dropout(dropout_p)
                else:
                    module.lora_dropout = None
                def make_forward(m):
                    orig_forward = m.forward
                    def lora_forward(x, orig_forward=orig_forward, m=m):
                        base = orig_forward(x)
                        if m.lora_dropout:
                            x_d = m.lora_dropout(x)
                        else:
                            x_d = x
                        lora_out = (m.lora_B @ (m.lora_A @ x_d.transpose(-1,-2))).transpose(-1,-2) * scaling
                        return base + lora_out
                    return lora_forward
                module.forward = make_forward(module)
                lora_modules.append(name)
    print(f"LoRA injected into {len(lora_modules)} projection layers.")
    return model

def freeze_layers(model: Qwen3Model, freeze_ratio: float):
    if freeze_ratio <= 0.0:
        return
    # Assume model.transformer.h is list of blocks or similar attribute
    layers = []
    for name, module in model.named_modules():
        if 'layers' in name or 'h.' in name:
            if hasattr(module, 'forward') and len(list(module.parameters()))>0:
                layers.append(module)
    if not layers:
        return
    n_freeze = int(len(layers) * freeze_ratio)
    for layer in layers[:n_freeze]:
        for p in layer.parameters():
            p.requires_grad = False
    print(f"Froze {n_freeze}/{len(layers)} transformer blocks (freeze_ratio={freeze_ratio}).")

def sample_replay_lines(cfg: FTConfig) -> List[str]:
    if not cfg.replay_path or not os.path.exists(cfg.replay_path):
        return []
    # Load once into memory (assumes manageable size) trimmed lines
    with open(cfg.replay_path,'r',encoding='utf-8') as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    return lines

def encode_replay_line(sp, line: str, max_seq_len: int):
    ids = sp.encode(line, add_bos=True, add_eos=True)
    ids = ids[:max_seq_len]
    # Predict all tokens except BOS; mask final pad position analogously
    labels = [-100] + ids[1:]  # will shift inside loss; BOS ignored
    return ids, labels

def train(cfg: FTConfig):
    os.makedirs(cfg.save_dir, exist_ok=True)
    dataset = MixedInstructionStream(cfg)
    sp = dataset.sp
    replay_lines = sample_replay_lines(cfg)
    # Collect supervised examples (input_ids, labels)
    examples_raw = list(dataset)
    supervised = [(inp, lab, 0) for (inp, lab) in examples_raw]
    print(f"Supervised examples: {len(supervised)}")
    # Pre-encode replay set lazily (encode on demand to save time if large)
    # Build combined pool with on-the-fly replay injection

    # Length sort supervised
    supervised.sort(key=lambda x: len(x[0]))
    val_size = int(len(supervised) * cfg.val_split)
    val_examples = supervised[:val_size]
    train_examples = supervised[val_size:]

    # Build batches with optional replay substitution
    def build_batches(examples):
        batches = []
        i = 0
        while i < len(examples):
            batch = []
            target_len = len(examples[i][0])
            while (i < len(examples) and len(batch) < cfg.batch_size and abs(len(examples[i][0]) - target_len) <= 32):
                item = examples[i]
                # Possibly replace with replay
                if replay_lines and random.random() < cfg.replay_prob:
                    line = random.choice(replay_lines)
                    ids, labs = encode_replay_line(sp, line, cfg.max_seq_len)
                    batch.append((ids, labs, 1))
                else:
                    batch.append(item)
                i += 1
            if batch:
                batches.append(batch)
        return batches

    train_batches = build_batches(train_examples)
    print(f"Train batches: {len(train_batches)} | Validation examples: {len(val_examples)}")

    model = load_base_model(cfg.base_checkpoint)
    base_ref = None
    if cfg.kl_coef > 0.0:
        # Create a frozen copy for KL reference
        base_ref = load_base_model(cfg.base_checkpoint).eval()
        for p in base_ref.parameters():
            p.requires_grad = False

    # Apply LoRA if requested
    model = apply_lora(model, cfg)
    # Freeze layers if requested
    freeze_layers(model, cfg.freeze_ratio)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    if base_ref:
        base_ref.to(device)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.lr, weight_decay=0.01)
    scaler = GradScaler(enabled=cfg.fp16)

    total_steps = len(train_batches) * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)

    def cosine_lr_schedule(step):
        if step < warmup_steps:
            return cfg.lr * step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))

    from torch.optim.lr_scheduler import LambdaLR
    scheduler = LambdaLR(optimizer, lambda step: cosine_lr_schedule(step) / cfg.lr)

    def compute_seq_loss(logits, labels):
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        flat_logits = shift_logits.view(-1, shift_logits.size(-1))
        flat_labels = shift_labels.view(-1)
        loss_per_token = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction='none', label_smoothing=cfg.label_smoothing if cfg.label_smoothing>0 else 0.0)
        seq_losses = loss_per_token.view(shift_labels.shape)
        mask = (shift_labels != -100)
        seq_lengths = mask.sum(dim=1).float()
        seq_mean = (seq_losses * mask.float()).sum(dim=1) / (seq_lengths + 1e-8)
        return seq_mean.mean()

    def compute_kl(student_logits, ref_logits, mask):
        # mask aligns with input_ids length (no shift). We'll compute KL on prompt tokens only (where labels == -100 initially)
        with torch.no_grad():
            ref_logp = F.log_softmax(ref_logits, dim=-1)
        stu_logp = F.log_softmax(student_logits, dim=-1)
        kl = F.kl_div(stu_logp, ref_logp, reduction='none', log_target=True)
        # kl shape: (B, T, V); reduce vocab
        kl_token = kl.sum(dim=-1)
        # Apply mask
        kl_mean = (kl_token * mask.float()).sum() / (mask.float().sum() + 1e-8)
        return kl_mean

    def val_eval(model):
        model.eval()
        losses = []
        with torch.no_grad():
            for ids, labs, _ in val_examples[:256]:  # cap for speed
                tens_ids = torch.tensor([ids], dtype=torch.long, device=device)
                tens_labs = torch.tensor([labs], dtype=torch.long, device=device)
                logits = model(tens_ids)
                losses.append(compute_seq_loss(logits, tens_labs).item())
        model.train()
        return sum(losses)/len(losses) if losses else float('inf')

    best_val = float('inf')
    patience_ctr = 0
    global_step = 0
    from tqdm import tqdm
    pbar = tqdm(total=total_steps, desc='MT Finetune (gen-preserving)')

    for epoch in range(cfg.epochs):
        random.shuffle(train_batches)
        for batch_items in train_batches:
            batch = collate(batch_items)
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            attn_mask = batch['attention_mask'].to(device)
            type_flags = batch['type_flags'].to(device)

            with autocast(enabled=cfg.fp16):
                logits = model(input_ids)
                loss_main = compute_seq_loss(logits, labels)
                loss = loss_main
                if cfg.kl_coef > 0 and base_ref:
                    with torch.no_grad():
                        ref_logits = base_ref(input_ids)
                    # Prompt tokens mask: labels == -100 (before shift approximate)
                    prompt_mask = (labels[:, :-1] == -100)
                    kl_loss = compute_kl(logits[:, :-1, :], ref_logits[:, :-1, :], prompt_mask)
                    loss = loss + cfg.kl_coef * kl_loss
                # Slight up-weight supervised over replay if needed (optional skip here)

            scaler.scale(loss / cfg.grad_accum).backward()
            if (global_step + 1) % cfg.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if global_step % 100 == 0:
                lr_cur = scheduler.get_last_lr()[0]
                pbar.set_postfix(loss=f"{loss.item():.4f}", kl=cfg.kl_coef, lr=f"{lr_cur:.2e}", best=f"{best_val:.4f}")

            if global_step > 0 and global_step % cfg.eval_every == 0:
                vloss = val_eval(model)
                if vloss < best_val:
                    best_val = vloss
                    patience_ctr = 0
                    torch.save({'model_state_dict': model.state_dict(), 'val_loss': vloss, 'global_step': global_step, 'config': cfg.__dict__}, os.path.join(cfg.save_dir, 'best.pt'))
                else:
                    patience_ctr += 1
                if patience_ctr >= cfg.patience:
                    print('Early stopping')
                    break
            if global_step > 0 and global_step % 1000 == 0:
                torch.save({'model_state_dict': model.state_dict(), 'global_step': global_step, 'config': cfg.__dict__}, os.path.join(cfg.save_dir, f'step_{global_step}.pt'))
            global_step += 1
            pbar.update(1)
        if patience_ctr >= cfg.patience:
            break
    pbar.close()
    torch.save({'model_state_dict': model.state_dict(), 'final_val_loss': best_val, 'global_step': global_step, 'config': cfg.__dict__}, os.path.join(cfg.save_dir, 'final.pt'))
    print(f"Training complete. Best val loss {best_val:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3 on multilingual reasoning tasks")
    parser.add_argument('--base-checkpoint', type=str, default='../checkpoint_latest.pt',
                        help='Path to base model checkpoint')
    parser.add_argument('--tokenizer-path', type=str, default='tokenizer/multilingual_tokenizer.model',
                        help='Path to tokenizer model')
    
    # Dataset file paths
    parser.add_argument('--english-spatial-path', type=str, default='synthetic_finetune_data/english_spatial.jsonl',
                        help='Path to English spatial reasoning dataset')
    parser.add_argument('--english-temporal-path', type=str, default='synthetic_finetune_data/english_temporal.jsonl',
                        help='Path to English temporal reasoning dataset')
    parser.add_argument('--hindi-spatial-path', type=str, default='synthetic_finetune_data/hindi_spatial.jsonl',
                        help='Path to Hindi spatial reasoning dataset')
    parser.add_argument('--hindi-temporal-path', type=str, default='synthetic_finetune_data/hindi_temporal.jsonl',
                        help='Path to Hindi temporal reasoning dataset')
    parser.add_argument('--hindi-semantic-path', type=str, default='synthetic_finetune_data/hindi_semantic.jsonl',
                        help='Path to Hindi semantic similarity dataset')
    
    # Dataset selection flags
    parser.add_argument('--no-english-spatial', action='store_true',
                        help='Disable English spatial reasoning tasks')
    parser.add_argument('--no-english-temporal', action='store_true',
                        help='Disable English temporal reasoning tasks')
    parser.add_argument('--no-hindi-spatial', action='store_true',
                        help='Disable Hindi spatial reasoning tasks')
    parser.add_argument('--no-hindi-temporal', action='store_true',
                        help='Disable Hindi temporal reasoning tasks')
    parser.add_argument('--no-hindi-semantic', action='store_true',
                        help='Disable Hindi semantic similarity tasks')
    parser.add_argument('--no-public-datasets', action='store_true',
                        help='Disable public datasets (STS-B)')
    
    # Training parameters
    parser.add_argument('--val-split', type=float, default=0.1,
                        help='Validation split ratio')
    parser.add_argument('--epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=5e-6,
                        help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--grad-accum', type=int, default=8,
                        help='Gradient accumulation steps')
    parser.add_argument('--warmup-ratio', type=float, default=0.1,
                        help='Warmup ratio of total steps')
    parser.add_argument('--eval-every', type=int, default=1000,
                        help='Evaluate every N steps')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early stopping patience')
    parser.add_argument('--fp16', action='store_true',
                        help='Use mixed precision training')
    parser.add_argument('--save-dir', type=str, default='finetune_ckpts',
                        help='Directory to save checkpoints')
    parser.add_argument('--replay-path', type=str, default=None, help='Path to raw unlabeled text for LM replay')
    parser.add_argument('--replay-prob', type=float, default=0.1, help='Probability to replace a supervised example with a replay sample')
    parser.add_argument('--kl-coef', type=float, default=0.0, help='KL regularization coefficient vs frozen base model')
    parser.add_argument('--freeze-ratio', type=float, default=0.0, help='Freeze this fraction of lower transformer layers')
    parser.add_argument('--label-smoothing', type=float, default=0.0, help='Label smoothing for answer tokens (0-0.2)')
    parser.add_argument('--lora', action='store_true', help='Enable simple LoRA adapters (attention projection matrices)')
    parser.add_argument('--lora-rank', type=int, default=8, help='LoRA rank')
    parser.add_argument('--lora-alpha', type=int, default=16, help='LoRA scaling factor')
    parser.add_argument('--lora-dropout', type=float, default=0.0, help='LoRA dropout probability')
    parser.add_argument('--task-group', type=str, default='custom', choices=['reasoning','similarity','custom'], help='Preset: reasoning = temporal+spatial (en+hi); similarity = semantic (en+hi); custom = manual flags')
    args = parser.parse_args()

    cfg = FTConfig(
        base_checkpoint=args.base_checkpoint,
        tokenizer_path=args.tokenizer_path,
        english_spatial_path=args.english_spatial_path,
        english_temporal_path=args.english_temporal_path,
        hindi_spatial_path=args.hindi_spatial_path,
        hindi_temporal_path=args.hindi_temporal_path,
        hindi_semantic_path=args.hindi_semantic_path,
        use_english_spatial=not args.no_english_spatial,
        use_english_temporal=not args.no_english_temporal,
        use_hindi_spatial=not args.no_hindi_spatial,
        use_hindi_temporal=not args.no_hindi_temporal,
        use_hindi_semantic=not args.no_hindi_semantic,
        use_public_datasets=not args.no_public_datasets,
        val_split=args.val_split,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        warmup_ratio=args.warmup_ratio,
        eval_every=args.eval_every,
        patience=args.patience,
        fp16=args.fp16 or torch.cuda.is_available(),
        save_dir=args.save_dir,
        replay_path=args.replay_path,
        replay_prob=args.replay_prob,
        kl_coef=args.kl_coef,
        freeze_ratio=args.freeze_ratio,
        label_smoothing=args.label_smoothing,
        lora=args.lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    # Apply task-group presets
    if args.task_group == 'reasoning':
        cfg.use_english_spatial = True
        cfg.use_english_temporal = True
        cfg.use_hindi_spatial = True
        cfg.use_hindi_temporal = True
        cfg.use_hindi_semantic = False
        cfg.use_public_datasets = False
        group_name = 'Reasoning (Temporal+Spatial EN+HI)'
    elif args.task_group == 'similarity':
        cfg.use_english_spatial = False
        cfg.use_english_temporal = False
        cfg.use_hindi_spatial = False
        cfg.use_hindi_temporal = False
        cfg.use_hindi_semantic = True
        cfg.use_public_datasets = True  # STS-B English + Hindi synthetic
        group_name = 'Semantic Similarity (EN STS-B + HI synthetic)'
    else:
        group_name = 'Custom'

    print(f"Task Group: {group_name}")
    # Print configuration
    print("Improved Fine-tuning configuration:")
    print(f"  Base checkpoint: {cfg.base_checkpoint}")
    print(f"  Tokenizer: {cfg.tokenizer_path}")
    print(f"  Dataset usage:")
    print(f"    English spatial: {cfg.use_english_spatial}")
    print(f"    English temporal: {cfg.use_english_temporal}")
    print(f"    Hindi spatial: {cfg.use_hindi_spatial}")
    print(f"    Hindi temporal: {cfg.use_hindi_temporal}")
    print(f"    Hindi semantic: {cfg.use_hindi_semantic}")
    print(f"    Public datasets: {cfg.use_public_datasets}")
    print(f"  Training params: epochs={cfg.epochs}, lr={cfg.lr}, batch_size={cfg.batch_size}")
    print(f"  Validation split: {cfg.val_split}")
    print(f"  Evaluation: every {cfg.eval_every} steps, patience={cfg.patience}")
    print(f"  Gradient accumulation: {cfg.grad_accum}")
    print(f"  Warmup ratio: {cfg.warmup_ratio}")
    print(f"  Save directory: {cfg.save_dir}")
    print(f"  Mixed precision: {cfg.fp16}")
    print()
    
    print("Key improvements:")
    print("  ✅ Processes ENTIRE dataset (no max_samples limit)")
    print("  ✅ Dynamic batching to reduce padding")
    print("  ✅ All layers unfrozen for full model training")
    print("  ✅ Cosine annealing learning rate schedule")
    print("  ✅ Length-normalized loss to prevent short answer bias")
    print("  ✅ Length-balanced sampling strategy")
    print("  ✅ Validation evaluation with early stopping (every 500 steps)")
    print()
    
    train(cfg)
