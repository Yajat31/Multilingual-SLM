#!/usr/bin/env python3
"""
Comprehensive evaluation script for fine-tuned Qwen3 model
- Calculates perplexity for both pretrained and fine-tuned models
- Tests performance on temporal, spatial, and semantic similarity tasks
- Provides detailed error analysis and statistical significance testing
- Generates comprehensive evaluation report with visualizations
"""

import torch
import torch.nn.functional as F
import json
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional
import argparse
from pathlib import Path
import sys
import math
from scipy import stats
import sentencepiece as spm

# Optional imports with fallbacks
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False
    print("Note: seaborn not available, using matplotlib only")

try:
    from sklearn.metrics import confusion_matrix, classification_report
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Note: sklearn not available, using custom confusion matrix implementation")

sys.path.append('pretraining')
from pretraining.qwen3_model import Qwen3Model, Config

# Define MultilingualConfig to handle checkpoints from training script
class MultilingualConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

def create_confusion_matrix(y_true: List[str], y_pred: List[str], labels: List[str]) -> List[List[int]]:
    """Custom confusion matrix implementation when sklearn is not available"""
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    n_labels = len(labels)
    cm = [[0] * n_labels for _ in range(n_labels)]
    
    for true_label, pred_label in zip(y_true, y_pred):
        if true_label in label_to_idx and pred_label in label_to_idx:
            true_idx = label_to_idx[true_label]
            pred_idx = label_to_idx[pred_label]
            cm[true_idx][pred_idx] += 1
    
    return cm

class ComprehensiveEvaluator:
    # Prompt templates for different tasks and languages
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
    
    def __init__(self, original_model_path: str, tokenizer_path: str,
                 reasoning_model_path: Optional[str] = None,
                 similarity_model_path: Optional[str] = None):
        """Initialize evaluator with base + optional specialized models.
        reasoning_model_path: checkpoint fine-tuned on temporal/spatial reasoning
        similarity_model_path: checkpoint fine-tuned on semantic similarity
        """
        print("🔄 Loading models for comprehensive evaluation...")

        self.tokenizer = spm.SentencePieceProcessor(model_file=tokenizer_path)

        print("📦 Loading original pretrained (baseline) model...")
        self.original_model = self._load_model(original_model_path)

        self.reasoning_model = None
        self.similarity_model = None

        if reasoning_model_path and Path(reasoning_model_path).exists():
            print(f"🧠 Loading reasoning model from {reasoning_model_path} ...")
            self.reasoning_model = self._load_model(reasoning_model_path)
        elif reasoning_model_path:
            print(f"⚠️ Reasoning model path provided but not found: {reasoning_model_path}")

        if similarity_model_path and Path(similarity_model_path).exists():
            print(f"🔗 Loading similarity model from {similarity_model_path} ...")
            self.similarity_model = self._load_model(similarity_model_path)
        elif similarity_model_path:
            print(f"⚠️ Similarity model path provided but not found: {similarity_model_path}")

        # Backward compatibility: if neither specialized provided, treat reasoning_model as legacy single finetuned model
        if self.reasoning_model is None and self.similarity_model is None:
            print("ℹ️  No specialized models supplied; only baseline metrics will be produced.")

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.original_model.to(self.device)
        if self.reasoning_model:
            self.reasoning_model.to(self.device)
        if self.similarity_model:
            self.similarity_model.to(self.device)

        print("✅ Model initialization complete!")

        self.results = {
            'perplexity': {},
            'accuracy': {},
            'error_analysis': {},
            'statistical_tests': {}
        }
    
    def _load_model(self, model_path: str) -> Qwen3Model:
        """Load model from checkpoint with proper config handling"""
        print(f"Loading model from: {model_path}")
        
        try:
            # Register MultilingualConfig for safe loading
            torch.serialization.add_safe_globals([MultilingualConfig])
            
            if model_path.endswith('final.pt') or 'step_' in model_path:
                # Loading fine-tuned checkpoint
                ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
                model_state_dict = ckpt['model_state_dict']
                
                # Load original model to get config
                orig_ckpt = torch.load(model_path.replace('finetune_ckpts/final.pt', '../checkpoint_latest.pt').replace('finetune_ckpts/step_', '../checkpoint_latest'), 
                                     map_location='cpu', weights_only=False)
                config_data = orig_ckpt.get('config', None)
            else:
                # Loading original checkpoint
                ckpt = torch.load(model_path, map_location='cpu', weights_only=False)
                config_data = ckpt.get('config', None)
                model_state_dict = ckpt.get('model_state_dict', ckpt)
            
            # Create config
            if config_data:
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
            else:
                cfg = Config()
            
            # Create and load model
            model = Qwen3Model(cfg)
            model.load_state_dict(model_state_dict, strict=False)
            model.eval()
            
            return model
            
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise e
    
    def calculate_perplexity(self, model: Qwen3Model, examples: List[Tuple], model_name: str) -> float:
        """Calculate perplexity on a set of examples"""
        print(f"📊 Calculating perplexity for {model_name}...")
        
        total_loss = 0.0
        total_tokens = 0
        
        model.eval()
        with torch.no_grad():
            for input_ids, labels in examples:
                input_ids = torch.tensor([input_ids], dtype=torch.long).to(self.device)
                labels = torch.tensor([labels], dtype=torch.long).to(self.device)
                
                logits = model(input_ids)
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                
                # Calculate loss only on valid tokens
                flat_logits = shift_logits.view(-1, shift_logits.size(-1))
                flat_labels = shift_labels.view(-1)
                
                loss = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction='none')
                
                # Sum loss and count valid tokens
                valid_mask = (flat_labels != -100)
                total_loss += loss[valid_mask].sum().item()
                total_tokens += valid_mask.sum().item()
        
        # Calculate perplexity
        avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
        perplexity = math.exp(avg_loss)
        
        print(f"  {model_name} perplexity: {perplexity:.2f} (avg loss: {avg_loss:.4f})")
        return perplexity
    
    def evaluate_task_accuracy(self, model: Qwen3Model, examples: List[Dict], task_type: str, model_name: str) -> Dict:
        """Evaluate accuracy on a specific task"""
        print(f"📋 Evaluating {task_type} accuracy for {model_name}...")
        
        correct = 0
        total = 0
        predictions = []
        expected_labels = []
        detailed_results = []
        
        model.eval()
        with torch.no_grad():
            for example in examples:
                # Initialize default values
                prediction = "Unknown"
                response = ""
                expected = ""
                
                # Detect language based on task name - only use Hindi if task name contains 'hindi'
                is_hindi = 'hindi' in task_type.lower()
                
                # Create prompt based on task type and language using templates
                if task_type in ['temporal_reasoning', 'spatial_reasoning', 'temporal_order', 'spatial_relation']:
                    # Determine template key
                    base_task = 'temporal_order' if 'temporal' in task_type else 'spatial_relation'
                    lang_suffix = 'hi' if is_hindi else 'en'
                    template_key = f"{base_task}_{lang_suffix}"
                    
                    # Get prompt template and format it
                    template = self.PROMPT_TEMPLATES[template_key]
                    prompt = template.format(
                        context=example['context'],
                        question=example['question']
                    )
                    
                    if is_hindi:
                        expected = example.get('answer', example.get('answer_en', 'Unknown')).strip()  # Prefer Hindi answer
                    else:
                        expected = example.get('answer_en', example.get('answer', 'Unknown')).strip()  # Prefer English answer
                    
                    # Generate response
                    response = self._generate_response(model, prompt, max_length=10)
                    if is_hindi:
                        prediction = self._extract_yes_no_hindi(response)
                    else:
                        prediction = self._extract_yes_no(response)
                    
                elif task_type == 'semantic_similarity' or 'semantic' in task_type:
                    # Determine template key
                    lang_suffix = 'hi' if is_hindi else 'en'
                    template_key = f"semantic_similarity_{lang_suffix}"
                    
                    # Get prompt template and format it
                    template = self.PROMPT_TEMPLATES[template_key]
                    prompt = template.format(
                        s1=example.get('s1', example.get('sentence1', '')),
                        s2=example.get('s2', example.get('sentence2', ''))
                    )
                    
                    if is_hindi:
                        expected = example.get('answer', example.get('answer_en', 'Unknown')).strip()  # Prefer Hindi answer
                    else:
                        expected = example.get('answer_en', example.get('answer', 'Unknown')).strip()  # Prefer English answer
                    
                    # Generate response
                    response = self._generate_response(model, prompt, max_length=20)
                    if is_hindi:
                        prediction = self._extract_similarity_hindi(response)
                    else:
                        prediction = self._extract_similarity(response)
                
                else:
                    # Default case for unknown task types
                    prompt = f"Unknown task type: {task_type}"
                    expected = example.get('answer', 'Unknown')
                    response = "Unknown task"
                    prediction = "Unknown"
                
                # Check correctness
                is_correct = self._check_correctness(prediction, expected, task_type)
                if is_correct:
                    correct += 1
                total += 1
                
                predictions.append(prediction)
                expected_labels.append(expected)
                
                detailed_results.append({
                    'example_id': total,
                    'prompt': prompt,
                    'response': response,
                    'prediction': prediction,
                    'expected': expected,
                    'correct': is_correct
                })
        
        accuracy = correct / total if total > 0 else 0.0
        print(f"  {model_name} {task_type} accuracy: {accuracy:.2%} ({correct}/{total})")
        
        return {
            'accuracy': accuracy,
            'correct': correct,
            'total': total,
            'predictions': predictions,
            'expected': expected_labels,
            'detailed_results': detailed_results
        }
    
    def _generate_response(self, model: Qwen3Model, prompt: str, max_length: int = 50) -> str:
        """Generate response from model"""
        # Tokenize prompt
        input_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        input_tensor = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        
        # Generate
        with torch.no_grad():
            for _ in range(max_length):
                logits = model(input_tensor)
                next_token_logits = logits[0, -1, :]
                
                # Apply temperature and sample
                temperature = 0.1
                next_token_logits = next_token_logits / temperature
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Check for EOS
                if next_token.item() == self.tokenizer.eos_id():
                    break
                
                # Append token
                input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)
        
        # Decode response
        generated_ids = input_tensor[0, len(input_ids):].tolist()
        response = self.tokenizer.decode(generated_ids)
        
        return response.strip()
    
    def _extract_yes_no(self, response: str) -> str:
        """Extract Yes/No answer from model response"""
        response_lower = response.lower().strip()
        
        # Check for direct answers at the beginning
        if response.strip().startswith(('Yes', 'yes')):
            return 'Yes'
        elif response.strip().startswith(('No', 'no')):
            return 'No'
        elif response.strip().startswith(('हाँ', 'हां')):
            return 'Yes'
        elif response.strip().startswith('नहीं'):
            return 'No'
        
        # Check first word
        words = response.strip().split()
        if words:
            first_word = words[0].lower()
            if first_word in ['yes', 'हाँ', 'हां']:
                return 'Yes'
            elif first_word in ['no', 'नहीं']:
                return 'No'
        
        return 'Unknown'
    
    def _extract_similarity(self, response: str) -> str:
        """Extract similarity level from model response"""
        response_lower = response.lower()
        
        # English responses
        if 'very similar' in response_lower:
            return 'Very similar'
        elif 'very different' in response_lower:
            return 'Very different'
        elif 'somewhat similar' in response_lower:
            return 'Somewhat similar'
        elif 'not similar' in response_lower:
            return 'Not similar'
        elif 'similar' in response_lower:
            return 'Similar'
        
        # Hindi responses
        if 'अत्यंत समान' in response:
            return 'Very similar'
        elif 'समान' in response and 'नहीं' not in response:
            return 'Similar'
        elif 'कुछ हद तक समान' in response:
            return 'Somewhat similar'
        elif 'समान नहीं' in response:
            return 'Not similar'
        elif 'बहुत अलग' in response:
            return 'Very different'
        
        return 'Unknown'
    
    def _extract_yes_no_hindi(self, response: str) -> str:
        """Extract yes/no answer from Hindi model response"""
        response_lower = response.lower()
        
        # Hindi responses
        if 'हाँ' in response or 'हां' in response:
            return 'हाँ'
        elif 'नहीं' in response:
            return 'नहीं'
        
        # English responses (fallback)
        if 'yes' in response_lower:
            return 'हाँ'
        elif 'no' in response_lower:
            return 'नहीं'
        
        return 'Unknown'
    
    def _extract_similarity_hindi(self, response: str) -> str:
        """Extract similarity level from Hindi model response"""
        # Hindi responses
        if 'अत्यंत समान' in response:
            return 'अत्यंत समान'
        elif 'बेहद भिन्न' in response or 'बहुत अलग' in response:
            return 'बेहद भिन्न'
        elif 'कुछ हद तक समान' in response:
            return 'कुछ हद तक समान'
        elif 'असमान' in response or 'समान नहीं' in response:
            return 'असमान'
        elif 'समान' in response and 'नहीं' not in response and 'हद तक' not in response:
            return 'समान'
        
        # English responses (fallback) - convert to Hindi
        response_lower = response.lower()
        if 'very similar' in response_lower:
            return 'अत्यंत समान'
        elif 'very different' in response_lower:
            return 'बेहद भिन्न'
        elif 'somewhat similar' in response_lower:
            return 'कुछ हद तक समान'
        elif 'not similar' in response_lower:
            return 'असमान'
        elif 'similar' in response_lower:
            return 'समान'
        
        return 'Unknown'
    
    def _check_correctness(self, prediction: str, expected: str, task_type: str) -> bool:
        """Check if prediction is correct"""
        if prediction == expected:
            return True
        
        if task_type == 'semantic_similarity' or 'semantic' in task_type:
            # Allow some tolerance for similarity ratings
            # English similarity groups
            similarity_groups = {
                'Very similar': 0, 'Similar': 1, 'Somewhat similar': 2,
                'Not similar': 3, 'Very different': 4
            }
            
            # Hindi similarity groups
            hindi_similarity_groups = {
                'अत्यंत समान': 0, 'समान': 1, 'कुछ हद तक समान': 2,
                'असमान': 3, 'बेहद भिन्न': 4
            }
            
            # Try English groups first
            pred_group = similarity_groups.get(prediction, -1)
            exp_group = similarity_groups.get(expected, -1)
            
            # If not found, try Hindi groups
            if pred_group == -1:
                pred_group = hindi_similarity_groups.get(prediction, -1)
            if exp_group == -1:
                exp_group = hindi_similarity_groups.get(expected, -1)
            
            if pred_group != -1 and exp_group != -1:
                return abs(pred_group - exp_group) <= 1  # Allow 1-level difference
        
        return False
    
    def perform_error_analysis(self, results: Dict, task_type: str) -> Dict:
        """Perform detailed error analysis"""
        print(f"🔍 Performing error analysis for {task_type}...")
        
        original_results = results['original']
        finetuned_results = results['finetuned']
        
        error_analysis = {
            'confusion_matrices': {},
            'error_patterns': {},
            'improvement_analysis': {},
            'common_mistakes': {}
        }
        
        # Create confusion matrices - determine labels from actual data
        all_expected = original_results['expected'] + finetuned_results['expected']
        all_predictions = original_results['predictions'] + finetuned_results['predictions']
        unique_labels = sorted(list(set(all_expected + all_predictions)))
        
        # Filter out empty labels if any
        labels = [label for label in unique_labels if label and label.strip()]
        
        for model_name, model_results in [('original', original_results), ('finetuned', finetuned_results)]:
            if HAS_SKLEARN and labels:
                try:
                    cm = confusion_matrix(model_results['expected'], model_results['predictions'], labels=labels)
                    error_analysis['confusion_matrices'][model_name] = cm.tolist()
                except ValueError as e:
                    print(f"⚠️  Could not create confusion matrix for {model_name}: {e}")
                    error_analysis['confusion_matrices'][model_name] = None
            else:
                if labels:
                    cm = create_confusion_matrix(model_results['expected'], model_results['predictions'], labels)
                    error_analysis['confusion_matrices'][model_name] = cm
                else:
                    error_analysis['confusion_matrices'][model_name] = None
        
        # Analyze error patterns
        orig_errors = []
        ft_errors = []
        improvements = []
        regressions = []
        
        for i, (orig_result, ft_result) in enumerate(zip(original_results['detailed_results'], 
                                                        finetuned_results['detailed_results'])):
            orig_correct = orig_result['correct']
            ft_correct = ft_result['correct']
            
            if not orig_correct:
                orig_errors.append(i)
            if not ft_correct:
                ft_errors.append(i)
            
            if not orig_correct and ft_correct:
                improvements.append(i)
            elif orig_correct and not ft_correct:
                regressions.append(i)
        
        error_analysis['error_patterns'] = {
            'original_errors': len(orig_errors),
            'finetuned_errors': len(ft_errors),
            'improvements': len(improvements),
            'regressions': len(regressions),
            'improvement_rate': len(improvements) / max(len(orig_errors), 1),
            'regression_rate': len(regressions) / max(original_results['total'] - len(orig_errors), 1)
        }
        
        # Analyze common mistakes
        orig_mistakes = Counter()
        ft_mistakes = Counter()
        
        for result in original_results['detailed_results']:
            if not result['correct']:
                mistake = f"{result['expected']} -> {result['prediction']}"
                orig_mistakes[mistake] += 1
        
        for result in finetuned_results['detailed_results']:
            if not result['correct']:
                mistake = f"{result['expected']} -> {result['prediction']}"
                ft_mistakes[mistake] += 1
        
        error_analysis['common_mistakes'] = {
            'original': orig_mistakes.most_common(5),
            'finetuned': ft_mistakes.most_common(5)
        }
        
        return error_analysis
    
    def statistical_significance_test(self, original_acc: float, finetuned_acc: float, n: int) -> Dict:
        """Perform statistical significance test for accuracy improvement"""
        # McNemar's test for paired accuracy comparison would be ideal,
        # but we'll use a simpler z-test for proportions
        
        # Standard error for difference in proportions
        p1, p2 = original_acc, finetuned_acc
        se_diff = math.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n)
        
        # Z-statistic
        z_stat = (p2 - p1) / se_diff if se_diff > 0 else 0
        
        # Two-tailed p-value
        p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))
        
        # Effect size (Cohen's h)
        h = 2 * (math.asin(math.sqrt(p2)) - math.asin(math.sqrt(p1)))
        
        return {
            'z_statistic': z_stat,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'effect_size_h': h,
            'interpretation': self._interpret_significance(p_value, h)
        }
    
    def _interpret_significance(self, p_value: float, effect_size: float) -> str:
        """Interpret statistical significance results"""
        if p_value < 0.001:
            significance = "highly significant (p < 0.001)"
        elif p_value < 0.01:
            significance = "very significant (p < 0.01)"
        elif p_value < 0.05:
            significance = "significant (p < 0.05)"
        else:
            significance = "not significant"
        
        if abs(effect_size) < 0.2:
            effect = "small effect"
        elif abs(effect_size) < 0.5:
            effect = "medium effect"
        else:
            effect = "large effect"
        
        return f"{significance}, {effect}"
    
    def generate_visualizations(self, results: Dict, output_dir: str):
        """Generate visualization plots"""
        print("📊 Generating visualizations...")
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Set style if seaborn is available
        if HAS_SEABORN:
            sns.set_style("whitegrid")
        
        # Plot 1: Perplexity comparison
        plt.figure(figsize=(10, 6))
        perplexities = results['perplexity']
        models = list(perplexities.keys())
        values = list(perplexities.values())
        
        # Choose a dynamic color palette sized to number of models
        base_colors = ['skyblue', 'lightcoral', 'mediumseagreen', 'gold', 'plum', 'lightsalmon']
        if HAS_SEABORN:
            try:
                palette = sns.color_palette('Set2', n_colors=len(models))
                colors = palette
            except Exception:
                colors = [base_colors[i % len(base_colors)] for i in range(len(models))]
        else:
            colors = [base_colors[i % len(base_colors)] for i in range(len(models))]
        bars = plt.bar(models, values, color=colors)
        plt.title('Model Perplexity Comparison (Lower is Better)')
        plt.ylabel('Perplexity (lower is better)')
        plt.yscale('log')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), 
                    f'{value:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(output_path / 'perplexity_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Plot 2: Accuracy comparison across tasks
        plt.figure(figsize=(12, 8))
        task_names = []
        original_accs = []
        finetuned_accs = []
        
        for task, task_results in results['accuracy'].items():
            task_names.append(task.replace('_', ' ').title())
            original_accs.append(task_results['original']['accuracy'])
            finetuned_accs.append(task_results['finetuned']['accuracy'])
        
        x = np.arange(len(task_names))
        width = 0.35
        
        bars1 = plt.bar(x - width/2, original_accs, width, label='Original', color='skyblue')
        bars2 = plt.bar(x + width/2, finetuned_accs, width, label='Fine-tuned', color='lightcoral')
        
        plt.title('Accuracy Comparison Across Tasks')
        plt.xlabel('Tasks')
        plt.ylabel('Accuracy')
        plt.xticks(x, task_names, rotation=45)
        plt.legend()
        plt.ylim(0, 1)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2, height + 0.01,
                        f'{height:.2%}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(output_path / 'accuracy_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📈 Visualizations saved to {output_path}")
    
    def run_comprehensive_evaluation(self, test_data_paths: Dict[str, str], use_stsb_test: bool = True, output_dir: str = "evaluation_results"):
        """Run comprehensive evaluation on all tasks"""
        print("🚀 Starting comprehensive evaluation...")
        print("=" * 60)
        
        # Load test data
        test_examples = self._load_test_data(test_data_paths, use_stsb_test)
        
        # 1. Calculate perplexity
        print("\n1️⃣ PERPLEXITY EVALUATION")
        print("-" * 30)
        # Separate perplexity pools for reasoning vs similarity so each specialized model is judged on relevant domain
        reasoning_pool = []
        similarity_pool = []
        for task_name, task_examples in test_examples.items():
            subset = task_examples[:50]
            target_pool = similarity_pool if 'semantic' in task_name else reasoning_pool
            for example in subset:
                if 'context' in example:
                    prompt = f"Context: {example['context']}\nQuestion: {example['question']}\nAnswer:"
                    answer = example['answer']
                else:
                    prompt = f"Sentence 1: {example['s1']}\nSentence 2: {example['s2']}\nAnswer:"
                    answer = example['answer']
                prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
                answer_ids = self.tokenizer.encode(" " + answer, add_bos=False, add_eos=True)
                input_ids = prompt_ids + answer_ids
                labels = [-100] * len(prompt_ids) + answer_ids
                target_pool.append((input_ids, labels))

        if reasoning_pool:
            self.results['perplexity']['baseline_reasoning'] = self.calculate_perplexity(self.original_model, reasoning_pool, "Baseline (Reasoning subset)")
            if self.reasoning_model:
                self.results['perplexity']['reasoning_model'] = self.calculate_perplexity(self.reasoning_model, reasoning_pool, "Reasoning Model")
        if similarity_pool:
            self.results['perplexity']['baseline_similarity'] = self.calculate_perplexity(self.original_model, similarity_pool, "Baseline (Similarity subset)")
            if self.similarity_model:
                self.results['perplexity']['similarity_model'] = self.calculate_perplexity(self.similarity_model, similarity_pool, "Similarity Model")
        
        # 2. Task-specific accuracy evaluation
        print("\n2️⃣ TASK ACCURACY EVALUATION")
        print("-" * 30)

        for task_name, examples in test_examples.items():
            print(f"\n📋 Evaluating {task_name}...")
            
            # Limit examples for manageable evaluation
            eval_examples = examples[:100]  # Use first 100 examples
            
            original_results = self.evaluate_task_accuracy(
                self.original_model, eval_examples, task_name, "Baseline"
            )
            # Select specialized model
            if 'semantic' in task_name:
                specialized = self.similarity_model
                spec_name = 'SimilarityModel'
            else:
                specialized = self.reasoning_model
                spec_name = 'ReasoningModel'

            if specialized is not None:
                finetuned_results = self.evaluate_task_accuracy(
                    specialized, eval_examples, task_name, spec_name
                )
            else:
                finetuned_results = {k: (0 if k=='accuracy' else []) for k in ['accuracy','correct','total','predictions','expected','detailed_results']}
                finetuned_results['accuracy'] = 0.0
                finetuned_results['correct'] = 0
                finetuned_results['total'] = len(eval_examples)
                finetuned_results['predictions'] = ['N/A'] * len(eval_examples)
                finetuned_results['expected'] = [ex.get('answer','') for ex in eval_examples]
                finetuned_results['detailed_results'] = []
            
            self.results['accuracy'][task_name] = {
                'original': original_results,
                'finetuned': finetuned_results
            }
            
            # Statistical significance test
            if specialized is not None:
                stat_test = self.statistical_significance_test(
                    original_results['accuracy'],
                    finetuned_results['accuracy'],
                    len(eval_examples)
                )
                self.results['statistical_tests'][task_name] = stat_test
            else:
                self.results['statistical_tests'][task_name] = {
                    'z_statistic': 0.0,
                    'p_value': 1.0,
                    'significant': False,
                    'effect_size_h': 0.0,
                    'interpretation': 'No specialized model provided'
                }
            
            # Error analysis
            error_analysis = self.perform_error_analysis(
                self.results['accuracy'][task_name], task_name
            )
            self.results['error_analysis'][task_name] = error_analysis

        # 3. Generate report and visualizations
        print("\n3️⃣ GENERATING REPORT")
        print("-" * 30)

        self.generate_visualizations(self.results, output_dir)
        self.generate_comprehensive_report(output_dir)

        print("\n🎉 Comprehensive evaluation complete!")
        return self.results
    
    def _load_test_data(self, test_data_paths: Dict[str, str], use_stsb_test: bool = True) -> Dict[str, List[Dict]]:
        """Load test data from files"""
        print("📚 Loading test data...")
        
        test_examples = {}
        
        for task_name, file_path in test_data_paths.items():
            if Path(file_path).exists():
                examples = []
                with open(file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            examples.append(json.loads(line))
                
                test_examples[task_name] = examples
                print(f"  Loaded {len(examples)} examples for {task_name}")
            else:
                print(f"  ⚠️  Test file not found: {file_path}")
        
        # Add STS-B test set for English semantic similarity
        if use_stsb_test:
            try:
                print("  Loading STS-B validation set for English semantic similarity...")
                from datasets import load_dataset
                # Use validation set since test set labels are not public
                stsb_val = load_dataset("glue", "stsb", split="validation")
                
                english_semantic_examples = []
                for ex in stsb_val:
                    s1 = ex.get("sentence1")
                    s2 = ex.get("sentence2") 
                    score = ex.get("label")  # This should be the similarity score
                    
                    if s1 and s2 and score is not None:
                        # Convert score to similarity label (same bucketing as training)
                        if score >= 4.0:
                            lab = "Very similar"
                        elif score >= 3.0:
                            lab = "Similar"
                        elif score >= 2.0:
                            lab = "Somewhat similar"
                        elif score >= 1.0:
                            lab = "Not similar"
                        else:
                            lab = "Very different"
                        
                        english_semantic_examples.append({
                            "task": "semantic_similarity",
                            "s1": s1,
                            "s2": s2,
                            "answer": lab,
                            "lang": "en"
                        })
                
                test_examples['english_semantic_similarity'] = english_semantic_examples
                print(f"  Loaded {len(english_semantic_examples)} examples from STS-B validation set")
                
            except Exception as e:
                print(f"  ⚠️  Failed to load STS-B validation set: {e}")
        
        return test_examples
    
    def generate_comprehensive_report(self, output_dir: str):
        """Generate comprehensive evaluation report"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        report_file = output_path / "comprehensive_evaluation_report.md"
        
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("# Comprehensive Model Evaluation Report\n\n")
            
            # Executive Summary
            f.write("## Executive Summary\n\n")
            
            # Perplexity results
            orig_perp = self.results['perplexity']['original']
            ft_perp = self.results['perplexity']['finetuned']
            perp_improvement = (orig_perp - ft_perp) / orig_perp * 100
            
            f.write(f"**Perplexity Improvement**: {perp_improvement:.1f}% ")
            f.write(f"(from {orig_perp:.2f} to {ft_perp:.2f})\n\n")
            
            # Overall accuracy
            task_improvements = []
            for task, results in self.results['accuracy'].items():
                orig_acc = results['original']['accuracy']
                ft_acc = results['finetuned']['accuracy']
                improvement = (ft_acc - orig_acc) * 100
                task_improvements.append(improvement)
                
                f.write(f"**{task.replace('_', ' ').title()}**: ")
                f.write(f"{orig_acc:.1%} → {ft_acc:.1%} ")
                f.write(f"({improvement:+.1f}%)\n\n")
            
            avg_improvement = sum(task_improvements) / len(task_improvements)
            f.write(f"**Average Improvement**: {avg_improvement:+.1f}%\n\n")
            
            # Detailed Results
            f.write("## Detailed Results\n\n")
            
            # Perplexity Analysis
            f.write("### Perplexity Analysis\n\n")
            f.write("Perplexity measures how well the model predicts the next token. Lower values indicate better performance.\n\n")
            f.write(f"- **Original Model**: {orig_perp:.2f}\n")
            f.write(f"- **Fine-tuned Model**: {ft_perp:.2f}\n")
            f.write(f"- **Improvement**: {perp_improvement:.1f}%\n\n")
            
            if perp_improvement > 10:
                f.write("✅ **Significant improvement** in language modeling capability.\n\n")
            elif perp_improvement > 0:
                f.write("✅ **Moderate improvement** in language modeling capability.\n\n")
            else:
                f.write("❌ **No improvement** or regression in language modeling capability.\n\n")
            
            # Task-specific Analysis
            f.write("### Task-specific Analysis\n\n")
            
            for task, results in self.results['accuracy'].items():
                f.write(f"#### {task.replace('_', ' ').title()}\n\n")
                
                orig_results = results['original']
                ft_results = results['finetuned']
                
                f.write(f"- **Original Accuracy**: {orig_results['accuracy']:.1%} ({orig_results['correct']}/{orig_results['total']})\n")
                f.write(f"- **Specialized Model Accuracy**: {ft_results['accuracy']:.1%} ({ft_results['correct']}/{ft_results['total']})\n")
                
                improvement = (ft_results['accuracy'] - orig_results['accuracy']) * 100
                f.write(f"- **Improvement**: {improvement:+.1f}%\n\n")
                
                # Statistical significance
                stat_test = self.results['statistical_tests'][task]
                f.write(f"**Statistical Significance**: {stat_test['interpretation']}\n")
                f.write(f"- Z-statistic: {stat_test['z_statistic']:.3f}\n")
                f.write(f"- P-value: {stat_test['p_value']:.4f}\n")
                f.write(f"- Effect size (Cohen's h): {stat_test['effect_size_h']:.3f}\n\n")
                
                # Error analysis
                error_analysis = self.results['error_analysis'][task]
                error_patterns = error_analysis['error_patterns']
                
                f.write("**Error Analysis**:\n")
                f.write(f"- Examples fixed: {error_patterns['improvements']}\n")
                f.write(f"- Examples broken: {error_patterns['regressions']}\n")
                f.write(f"- Net improvement rate: {error_patterns['improvement_rate']:.1%}\n\n")
                
                # Common mistakes
                f.write("**Most Common Mistakes**:\n\n")
                f.write("Original Model:\n")
                for mistake, count in error_analysis['common_mistakes']['original']:
                    f.write(f"- {mistake}: {count} times\n")
                
                f.write("\nSpecialized Model:\n")
                for mistake, count in error_analysis['common_mistakes']['finetuned']:
                    f.write(f"- {mistake}: {count} times\n")
                
                f.write("\n")
            
            # Conclusions
            f.write("## Conclusions\n\n")
            
            if avg_improvement > 5:
                f.write("🎉 **Strong Overall Improvement**: The fine-tuning process has significantly enhanced model performance across multiple tasks.\n\n")
            elif avg_improvement > 0:
                f.write("✅ **Positive Results**: The fine-tuning process has improved model performance, though improvements are modest.\n\n")
            else:
                f.write("⚠️ **Mixed Results**: The fine-tuning process shows mixed results with some tasks improving and others regressing.\n\n")
            
            # Recommendations
            f.write("### Recommendations\n\n")
            
            if perp_improvement > 0 and avg_improvement > 0:
                f.write("- The model shows improvement in both language modeling (perplexity) and task-specific performance\n")
                f.write("- Consider deploying the fine-tuned model for production use\n")
                f.write("- Monitor performance on additional test sets to ensure generalization\n\n")
            else:
                f.write("- Consider adjusting hyperparameters or training approach\n")
                f.write("- Investigate data quality issues that might be causing performance problems\n")
                f.write("- Consider task-specific fine-tuning strategies\n\n")
        
        # Save detailed results as JSON
        with open(output_path / "detailed_results.json", 'w', encoding='utf-8') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = self._convert_for_json(self.results)
            json.dump(json_results, f, indent=2, ensure_ascii=False)
        
        print(f"📄 Comprehensive report saved to {report_file}")
        print(f"📊 Detailed results saved to {output_path / 'detailed_results.json'}")
    
    def _convert_for_json(self, obj):
        """Convert numpy arrays and other non-serializable objects for JSON"""
        if isinstance(obj, dict):
            return {k: self._convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_for_json(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif hasattr(obj, 'item'):  # Handle any other numpy scalars
            return obj.item()
        else:
            return obj

def main():
    parser = argparse.ArgumentParser(description='Comprehensive evaluation with optional specialized reasoning & similarity models')
    parser.add_argument('--original-model', type=str, default='../checkpoint_latest.pt',
                        help='Path to original pretrained (baseline) model')
    parser.add_argument('--reasoning-model', type=str, default='finetune_ckpts/final_r.pt',
                        help='Path to reasoning fine-tuned checkpoint (temporal/spatial)')
    parser.add_argument('--similarity-model', type=str, default='finetune_ckpts/final_s.pt',
                        help='Path to semantic similarity fine-tuned checkpoint')
    parser.add_argument('--tokenizer', type=str, default='tokenizer/multilingual_tokenizer.model',
                        help='Path to sentencepiece tokenizer model file')
    parser.add_argument('--output-dir', type=str, default='evaluation_results',
                        help='Output directory for reports & artifacts')
    
    # Test data paths
    parser.add_argument('--english-temporal', type=str, default='synthetic_finetune_data/english_temporal.jsonl',
                        help='Path to English temporal test data')
    parser.add_argument('--english-spatial', type=str, default='synthetic_finetune_data/english_spatial.jsonl',
                        help='Path to English spatial test data')
    parser.add_argument('--hindi-temporal', type=str, default='synthetic_finetune_data/hindi_temporal.jsonl',
                        help='Path to Hindi temporal test data')
    parser.add_argument('--hindi-spatial', type=str, default='synthetic_finetune_data/hindi_spatial.jsonl',
                        help='Path to Hindi spatial test data')
    parser.add_argument('--hindi-semantic', type=str, default='synthetic_finetune_data/hindi_semantic.jsonl',
                        help='Path to Hindi semantic test data')
    parser.add_argument('--use-stsb-test', action='store_true', default=True,
                        help='Use STS-B test set for English semantic similarity evaluation')
    
    args = parser.parse_args()
    
    # Prepare test data paths
    test_data_paths = {
        'temporal_reasoning': args.english_temporal,
        'spatial_reasoning': args.english_spatial,
        'hindi_semantic_similarity': args.hindi_semantic
    }
    
    # Add Hindi test data if available
    if Path(args.hindi_temporal).exists():
        test_data_paths['hindi_temporal_reasoning'] = args.hindi_temporal
    if Path(args.hindi_spatial).exists():
        test_data_paths['hindi_spatial_reasoning'] = args.hindi_spatial
    
    # Initialize evaluator
    evaluator = ComprehensiveEvaluator(
        original_model_path=args.original_model,
        tokenizer_path=args.tokenizer,
        reasoning_model_path=args.reasoning_model,
        similarity_model_path=args.similarity_model
    )
    
    # Run comprehensive evaluation
    results = evaluator.run_comprehensive_evaluation(test_data_paths, args.use_stsb_test, args.output_dir)
    
    print(f"\n📁 All results saved to: {args.output_dir}")
    print("🔍 Check the comprehensive_evaluation_report.md for detailed analysis!")

if __name__ == "__main__":
    main()
