#!/usr/bin/env python3
"""
Minimal Qwen3 Inference Script
Load trained model and generate text
"""

import torch
import torch.nn.functional as F
import sentencepiece as smp
from qwen3_model import Qwen3Model, Config

# Define MultilingualConfig to handle checkpoints from training script
class MultilingualConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

class Qwen3Inference:
    def __init__(self, model_path: str, tokenizer_path: str = "multilingual_tokenizer.model"):
        """Initialize inference with model and tokenizer"""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🔥 Device: {self.device}")
        
        # Load tokenizer
        print(f"📝 Loading tokenizer from: {tokenizer_path}")
        self.tokenizer = smp.SentencePieceProcessor(model_file=tokenizer_path)
        print(f"📝 Tokenizer loaded: {len(self.tokenizer)} vocab")
        
        # Load model
        print(f"🧠 Loading model...")
        self.model = self._load_model(model_path)
        self.model.eval()
        print(f"🧠 Model loaded: {sum(p.numel() for p in self.model.parameters()):,} params")
    
    def _load_model(self, model_path: str):
        """Load model from checkpoint"""
        print(f"📂 Loading checkpoint: {model_path}")
        
        try:
            # Load checkpoint
            torch.serialization.add_safe_globals([MultilingualConfig])
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            print("✅ Checkpoint loaded successfully")
            
            # Use saved config if available, otherwise use default config
            if 'config' in checkpoint:
                config_data = checkpoint['config']
                # Convert MultilingualConfig to our Config
                config = Config(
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
                print(f"📋 Using saved config: {config.d_model}d, {config.n_layers}L, {config.n_heads}H, vocab={config.vocab_size}")
                model_state_dict = checkpoint['model_state_dict']
            else:
                # Fine-tuned checkpoint format (model_state_dict only)
                print("📋 Using default config for fine-tuned model")
                config = Config(
                    vocab_size=40000,
                    d_model=768,
                    n_heads=12,
                    n_layers=12,
                    n_kv_heads=6,
                    d_ff=3072,
                    max_seq_len=2048,
                    dropout=0.1,
                    rms_norm_eps=1e-6
                )
                # Check if this is a fine-tuned checkpoint (only model_state_dict)
                if 'model_state_dict' in checkpoint:
                    model_state_dict = checkpoint['model_state_dict']
                else:
                    # Assume entire checkpoint is state dict
                    model_state_dict = checkpoint
                print(f"📋 Config: {config.d_model}d, {config.n_layers}L, {config.n_heads}H, vocab={config.vocab_size}")
            
            # Create and load model
            model = Qwen3Model(config).to(self.device)
            model.load_state_dict(model_state_dict)
            return model
            
        except Exception as e:
            print(f"❌ Failed to load checkpoint: {e}")
            import traceback
            traceback.print_exc()
            raise e
    
    def generate(self, prompt: str, max_length: int = 100, temperature: float = 0.8, top_p: float = 0.9, repetition_penalty: float = 1.1):
        """Generate text from prompt with repetition penalty"""
        # Tokenize prompt
        input_ids = torch.tensor(self.tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0).to(self.device)
        
        generated = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(max_length):
                # Get logits
                logits = self.model(generated)
                next_token_logits = logits[0, -1, :] / temperature
                
                # Apply repetition penalty
                if repetition_penalty != 1.0:
                    # Get tokens from the current generation
                    generated_tokens = generated[0]
                    
                    # Count frequency of each token in the generated sequence
                    token_counts = {}
                    for token in generated_tokens:
                        token_id = token.item()
                        token_counts[token_id] = token_counts.get(token_id, 0) + 1
                    
                    # Apply penalty based on frequency - more frequent tokens get higher penalty
                    for token_id, count in token_counts.items():
                        if token_id < len(next_token_logits):
                            # Apply penalty proportional to frequency
                            penalty = repetition_penalty ** count
                            if next_token_logits[token_id] > 0:
                                next_token_logits[token_id] /= penalty
                            else:
                                next_token_logits[token_id] *= penalty
                
                # Apply top-p sampling
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                    sorted_indices_to_remove[0] = 0
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_token_logits[indices_to_remove] = float('-inf')
                
                # Sample next token
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Append to generated sequence
                generated = torch.cat([generated, next_token.unsqueeze(0)], dim=1)
                
                # Check for end of sequence
                if next_token.item() == self.tokenizer.eos_id():
                    break
        
        # Decode generated text
        generated_text = self.tokenizer.decode(generated[0].cpu().tolist())
        return generated_text
    
    def chat(self):
        """Interactive chat mode"""
        print("\n🤖 Qwen3 Chat Mode (type 'quit' to exit)")
        print("-" * 40)
        
        while True:
            try:
                prompt = input("\n👤 You: ").strip()
                if prompt.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not prompt:
                    continue
                
                print("🤖 Qwen3:", end=" ", flush=True)
                response = self.generate(prompt, max_length=50, repetition_penalty=1.1)
                
                # Extract only the generated part (after prompt)
                if prompt in response:
                    generated_part = response[len(prompt):].strip()
                else:
                    generated_part = response.strip()
                
                print(generated_part)
                
            except KeyboardInterrupt:
                break
        
        print("\n👋 Goodbye!")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Qwen3 Inference')
    parser.add_argument('--model', required=True, help='Path to model checkpoint')
    parser.add_argument('--tokenizer', default='../tokenizer/multilingual_tokenizer.model', help='Tokenizer path')
    parser.add_argument('--prompt', help='Generate from this prompt')
    parser.add_argument('--max-length', type=int, default=100, help='Max generation length')
    parser.add_argument('--temperature', type=float, default=0.8, help='Sampling temperature')
    parser.add_argument('--top-p', type=float, default=0.9, help='Top-p sampling')
    parser.add_argument('--repetition-penalty', type=float, default=1.1, help='Repetition penalty (1.0 = no penalty)')
    parser.add_argument('--chat', action='store_true', help='Interactive chat mode')
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = Qwen3Inference(args.model, args.tokenizer)
    
    if args.chat:
        # Interactive chat
        inference.chat()
    elif args.prompt:
        # Single generation
        print(f"📝 Prompt: {args.prompt}")
        print(f"🤖 Generated:")
        print("-" * 40)
        result = inference.generate(args.prompt, args.max_length, args.temperature, args.top_p, args.repetition_penalty)
        print(result)
        print("-" * 40)
    else:
        # Default prompts for testing
        test_prompts = [
            "The quick brown fox",
            "भारत एक सुंदर",  # Hindi
            "ᱟᱹᱢ ᱫᱚ"  # Santali
        ]
        
        for prompt in test_prompts:
            print(f"\n📝 Prompt: {prompt}")
            result = inference.generate(prompt, max_length=30, repetition_penalty=1.1)
            print(f"🤖 Generated: {result}")

if __name__ == "__main__":
    main()
