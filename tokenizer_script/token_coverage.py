# Add this comprehensive token coverage evaluation script

import sentencepiece as smp
from datasets import load_dataset
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import matplotlib.pyplot as plt

def evaluate_token_coverage(tokenizer_path, sample_size=1000):
    """Comprehensive token coverage evaluation for multilingual tokenizer"""
    
    # Load tokenizer
    sp = smp.SentencePieceProcessor()
    sp.load(tokenizer_path)
    
    print(f"🔍 TOKENIZER COVERAGE ANALYSIS")
    print(f"=" * 50)
    print(f"Tokenizer: {tokenizer_path}")
    print(f"Vocab size: {sp.vocab_size():,}")
    print(f"Sample size per language: {sample_size:,}")
    
    # Load test data for each language
    test_data = load_test_data(sample_size)
    
    # Analyze coverage for each language
    coverage_results = {}
    
    for language, texts in test_data.items():
        print(f"\n📊 Analyzing {language} coverage...")
        
        # Calculate coverage metrics
        coverage = analyze_language_coverage(sp, texts, language)
        coverage_results[language] = coverage
        
        # Print results
        print_coverage_results(coverage, language)
    
    # Overall analysis
    print_overall_analysis(coverage_results)
    
    # Generate coverage report
    generate_coverage_report(coverage_results, tokenizer_path)
    
    return coverage_results

def load_test_data(sample_size):
    """Load test data for coverage analysis"""
    
    test_data = {}
    
    # English from C4
    print("📚 Loading English test data...")
    try:
        english_dataset = load_dataset("allenai/c4", "en", split="validation", streaming=True)
        english_texts = []
        for i, example in enumerate(english_dataset):
            if len(english_texts) >= sample_size:
                break
            text = example.get('text', '').strip()
            if 50 < len(text) < 5000:
                english_texts.append(text)
        test_data['English'] = english_texts[:sample_size]
        print(f"✅ Loaded {len(test_data['English'])} English texts")
    except Exception as e:
        print(f"❌ Failed to load English data: {str(e)}")
        test_data['English'] = []
    
    # Hindi from AI4Bharat
    print("📚 Loading Hindi test data...")
    try:
        hindi_dataset = load_dataset("ai4bharat/sangraha", "verified", split="hin", streaming=True)
        hindi_texts = []
        for i, example in enumerate(hindi_dataset):
            if len(hindi_texts) >= sample_size:
                break
            text = example.get('text', '').strip()
            if 30 < len(text) < 5000:
                hindi_texts.append(text)
        test_data['Hindi'] = hindi_texts[:sample_size]
        print(f"✅ Loaded {len(test_data['Hindi'])} Hindi texts")
    except Exception as e:
        print(f"❌ Failed to load Hindi data: {str(e)}")
        test_data['Hindi'] = []
    
    # Santali from local file
    print("📚 Loading Santali test data...")
    try:
        # Try validation split first
        santali_file = '../Santali/santali_corpus_val_20250827_183428.txt'
        try:
            with open(santali_file, 'r', encoding='utf-8') as f:
                santali_texts = []
                for line in f:
                    line = line.strip()
                    if line and len(line) > 10:  # Filter very short texts
                        santali_texts.append(line)
                        if len(santali_texts) >= sample_size:
                            break
            test_data['Santali'] = santali_texts[:sample_size]
            print(f"✅ Loaded {len(test_data['Santali'])} Santali texts from validation set")
        except FileNotFoundError:
            # Fallback to other Santali files
            fallback_files = [
                '../Santali/cleaned_santali.txt',
                '../Santali/santali_clean_dataset1.txt',
                '../Santali/santali_clean_dataset2.txt'
            ]
            
            santali_texts = []
            for fallback_file in fallback_files:
                try:
                    with open(fallback_file, 'r', encoding='utf-8') as f:
                        for line in f:
                            line = line.strip()
                            if line and len(line) > 10:
                                santali_texts.append(line)
                                if len(santali_texts) >= sample_size:
                                    break
                    if santali_texts:
                        break
                except FileNotFoundError:
                    continue
            
            test_data['Santali'] = santali_texts[:sample_size]
            print(f"✅ Loaded {len(test_data['Santali'])} Santali texts from fallback files")
    except Exception as e:
        print(f"❌ Failed to load Santali data: {str(e)}")
        test_data['Santali'] = []
    
    return test_data

def analyze_language_coverage(tokenizer, texts, language):
    """Analyze token coverage for a specific language"""
    
    total_chars = 0
    total_tokens = 0
    unk_tokens = 0
    unk_chars = 0
    
    compression_ratios = []
    unk_rates = []
    token_lengths = []
    
    char_coverage = Counter()
    token_coverage = Counter()
    unk_examples = []
    
    for text in texts:
        # Tokenize
        tokens = tokenizer.encode_as_pieces(text)
        token_ids = tokenizer.encode_as_ids(text)
        
        # Count stats
        total_chars += len(text)
        total_tokens += len(tokens)
        
        # Calculate UNK rate
        text_unk_tokens = sum(1 for tid in token_ids if tid == tokenizer.unk_id())
        unk_tokens += text_unk_tokens
        
        # UNK character estimation
        unk_pieces = [token for token in tokens if tokenizer.piece_to_id(token) == tokenizer.unk_id()]
        text_unk_chars = sum(len(piece.replace('▁', '')) for piece in unk_pieces)
        unk_chars += text_unk_chars
        
        # Metrics
        compression_ratios.append(len(text) / len(tokens))
        unk_rates.append(text_unk_tokens / len(tokens))
        token_lengths.extend([len(token.replace('▁', '')) for token in tokens])
        
        # Character and token frequency
        for char in text:
            char_coverage[char] += 1
        for token in tokens:
            token_coverage[token] += 1
        
        # Collect UNK examples
        if text_unk_tokens > 0:
            unk_examples.append({
                'text': text[:100] + '...' if len(text) > 100 else text,
                'unk_count': text_unk_tokens,
                'unk_rate': text_unk_tokens / len(tokens)
            })
    
    # Calculate coverage metrics
    coverage = {
        'total_chars': total_chars,
        'total_tokens': total_tokens,
        'unk_tokens': unk_tokens,
        'unk_chars': unk_chars,
        'token_coverage_rate': (total_tokens - unk_tokens) / total_tokens if total_tokens > 0 else 0,
        'char_coverage_rate': (total_chars - unk_chars) / total_chars if total_chars > 0 else 0,
        'avg_compression': np.mean(compression_ratios) if compression_ratios else 0,
        'avg_unk_rate': np.mean(unk_rates) if unk_rates else 0,
        'avg_token_length': np.mean(token_lengths) if token_lengths else 0,
        'unique_chars': len(char_coverage),
        'unique_tokens': len(token_coverage),
        'most_common_chars': char_coverage.most_common(10),
        'most_common_tokens': token_coverage.most_common(10),
        'worst_unk_examples': sorted(unk_examples, key=lambda x: x['unk_rate'], reverse=True)[:5]
    }
    
    return coverage

def print_coverage_results(coverage, language):
    """Print detailed coverage results"""
    
    print(f"\n📈 {language} Coverage Results:")
    print(f"   Token Coverage: {coverage['token_coverage_rate']:.2%}")
    print(f"   Character Coverage: {coverage['char_coverage_rate']:.2%}")
    print(f"   Average Compression: {coverage['avg_compression']:.2f} chars/token")
    print(f"   Average UNK Rate: {coverage['avg_unk_rate']:.2%}")
    print(f"   Average Token Length: {coverage['avg_token_length']:.1f} chars")
    print(f"   Unique Characters: {coverage['unique_chars']:,}")
    print(f"   Unique Tokens Used: {coverage['unique_tokens']:,}")
    
    # Show problematic examples
    if coverage['worst_unk_examples']:
        print(f"\n   🚨 Highest UNK Examples:")
        for i, example in enumerate(coverage['worst_unk_examples'][:3], 1):
            print(f"      {i}. UNK Rate: {example['unk_rate']:.1%} - '{example['text']}'")

def print_overall_analysis(results):
    """Print overall analysis across languages"""
    
    print(f"\n🎯 OVERALL COVERAGE ANALYSIS")
    print(f"=" * 40)
    
    # Coverage comparison
    coverages = [(lang, result['token_coverage_rate']) for lang, result in results.items()]
    coverages.sort(key=lambda x: x[1], reverse=True)
    
    print(f"📊 Token Coverage Ranking:")
    for i, (lang, coverage) in enumerate(coverages, 1):
        status = "✅" if coverage > 0.95 else "⚠️" if coverage > 0.90 else "❌"
        print(f"   {i}. {lang}: {coverage:.2%} {status}")
    
    # Compression comparison
    compressions = [(lang, result['avg_compression']) for lang, result in results.items()]
    compressions.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n⚡ Compression Efficiency:")
    for lang, compression in compressions:
        print(f"   {lang}: {compression:.2f} chars/token")
    
    # Overall quality assessment
    avg_coverage = np.mean([r['token_coverage_rate'] for r in results.values()])
    print(f"\n✨ Quality Assessment:")
    print(f"   Average Coverage: {avg_coverage:.2%}")
    print(f"   Coverage Balance: {'✅ Good' if max(r['token_coverage_rate'] for r in results.values()) - min(r['token_coverage_rate'] for r in results.values()) < 0.05 else '⚠️ Imbalanced'}")
    print(f"   Overall Quality: {'✅ Excellent' if avg_coverage > 0.95 else '⚠️ Good' if avg_coverage > 0.90 else '❌ Needs Improvement'}")

def generate_coverage_report(results, tokenizer_path):
    """Generate a detailed coverage report file"""
    
    report_path = "./tokenizer_coverage_report.txt"
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("TOKENIZER COVERAGE ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Tokenizer: {tokenizer_path}\n")
        f.write(f"Analysis Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        for language, coverage in results.items():
            f.write(f"{language.upper()} COVERAGE ANALYSIS\n")
            f.write("-" * 30 + "\n")
            f.write(f"Token Coverage Rate: {coverage['token_coverage_rate']:.4f} ({coverage['token_coverage_rate']:.2%})\n")
            f.write(f"Character Coverage Rate: {coverage['char_coverage_rate']:.4f} ({coverage['char_coverage_rate']:.2%})\n")
            f.write(f"Average Compression: {coverage['avg_compression']:.2f} chars/token\n")
            f.write(f"Average UNK Rate: {coverage['avg_unk_rate']:.4f} ({coverage['avg_unk_rate']:.2%})\n")
            f.write(f"Total Characters: {coverage['total_chars']:,}\n")
            f.write(f"Total Tokens: {coverage['total_tokens']:,}\n")
            f.write(f"UNK Tokens: {coverage['unk_tokens']:,}\n")
            f.write(f"Unique Characters: {coverage['unique_chars']:,}\n")
            f.write(f"Unique Tokens Used: {coverage['unique_tokens']:,}\n\n")
            
            f.write("Most Common Characters:\n")
            for char, count in coverage['most_common_chars']:
                f.write(f"  '{char}': {count:,}\n")
            
            f.write("\nMost Common Tokens:\n")
            for token, count in coverage['most_common_tokens']:
                f.write(f"  '{token}': {count:,}\n")
            f.write("\n" + "="*50 + "\n\n")
    
    print(f"\n📄 Detailed report saved to: {report_path}")

# Run the coverage analysis
if __name__ == "__main__":
    # Evaluate coverage for your tokenizer
    tokenizer_path = "../tokenizer/multilingual_tokenizer.model"
    coverage_results = evaluate_token_coverage(tokenizer_path, sample_size=2500)
