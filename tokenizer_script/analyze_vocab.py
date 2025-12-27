#!/usr/bin/env python3
"""
Vocabulary Analysis Script for Multilingual SentencePiece Model
Analyzes the distribution of tokens across different languages and categories.
"""

import re
import unicodedata
from collections import defaultdict, Counter

def detect_script(text):
    """Detect the primary script of a text token."""
    # Remove the sentence piece prefix
    clean_text = text.replace('▁', '')
    
    if not clean_text:
        return 'other'
    
    script_counts = {
        'latin': 0,
        'devanagari': 0,
        'ol_chiki': 0,  # Added Santali script
        'digit': 0,
        'punctuation': 0,
        'other': 0
    }
    
    for char in clean_text:
        # Extended Latin range (includes accented characters)
        if ('\u0041' <= char <= '\u005A' or '\u0061' <= char <= '\u007A' or 
            '\u00C0' <= char <= '\u00FF' or '\u0100' <= char <= '\u017F'):  # Basic + Extended Latin
            script_counts['latin'] += 1
        elif '\u0900' <= char <= '\u097F':  # Devanagari
            script_counts['devanagari'] += 1
        elif '\u1C50' <= char <= '\u1C7F':  # Ol Chiki (Santali script)
            script_counts['ol_chiki'] += 1
        elif char.isdigit() or '\u0660' <= char <= '\u0669':  # Arabic-Indic digits
            script_counts['digit'] += 1
        elif char in '.,!?;:()[]{}"\'-/\\@#$%^&*+=<>|~`_':
            script_counts['punctuation'] += 1
        else:
            script_counts['other'] += 1
    
    # Return the script with the highest count
    max_script = max(script_counts.items(), key=lambda x: x[1])
    return max_script[0]

def categorize_token(token):
    """Categorize a token based on its content."""
    # Remove score if present
    token_text = token.split('\t')[0] if '\t' in token else token
    
    # Special tokens
    if token_text.startswith('<') and token_text.endswith('>'):
        if 'pad' in token_text.lower() or 'unk' in token_text.lower() or token_text in ['<s>', '</s>']:
            return 'control_tokens'
        elif token_text.startswith('<0x'):
            return 'byte_tokens'
        else:
            return 'special_tokens'
    
    # Numbers
    if re.match(r'^▁?\d+$', token_text):
        return 'numbers'
    
    # Punctuation
    if re.match(r'^[^\w\s]+$', token_text.replace('▁', '')):
        return 'punctuation'
    
    # Detect script for text tokens
    script = detect_script(token_text)
    
    if script == 'latin':
        return 'english'
    elif script == 'devanagari':
        return 'hindi'  # Simplified - just categorize all Devanagari as Hindi
    elif script == 'ol_chiki':
        return 'santali'
    elif script == 'digit':
        return 'numbers'
    elif script == 'punctuation':
        return 'punctuation'
    else:
        # Additional checks for mixed/ambiguous tokens
        clean_text = token_text.replace('▁', '')
        
        # Check if it's mostly Latin characters (for English fragments)
        latin_chars = sum(1 for c in clean_text if c.isalpha() and c.isascii())
        devanagari_chars = sum(1 for c in clean_text if '\u0900' <= c <= '\u097F')
        ol_chiki_chars = sum(1 for c in clean_text if '\u1C50' <= c <= '\u1C7F')
        
        total_chars = len(clean_text)
        if total_chars > 0:
            if latin_chars / total_chars > 0.5:
                return 'english'
            elif devanagari_chars / total_chars > 0.5:
                return 'hindi'
            elif ol_chiki_chars / total_chars > 0.5:
                return 'santali'
        
        return 'other'

def analyze_vocabulary():
    """Analyze the vocabulary file and categorize tokens."""
    print("Analyzing multilingual vocabulary...")
    
    categories = defaultdict(int)
    token_examples = defaultdict(list)

    with open('../tokenizer/multilingual_tokenizer.vocab', 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            
            # Parse token and score
            parts = line.split('\t')
            token = parts[0] if parts else line
            score = float(parts[1]) if len(parts) > 1 and parts[1] else 0.0
            
            # Categorize token
            category = categorize_token(token)
            categories[category] += 1
            
            # Store examples (first 5 per category)
            if len(token_examples[category]) < 5:
                token_examples[category].append(token)
    
    return categories, token_examples

def print_analysis_results(categories, token_examples):
    """Print the analysis results in a formatted way."""
    total_tokens = sum(categories.values())
    
    print(f"\n{'='*60}")
    print(f"VOCABULARY ANALYSIS RESULTS")
    print(f"{'='*60}")
    print(f"Total tokens: {total_tokens:,}")
    print()
    
    # Sort categories by count (descending)
    sorted_categories = sorted(categories.items(), key=lambda x: x[1], reverse=True)
    
    print(f"{'Category':<20} {'Count':<10} {'Percentage':<12} {'Examples'}")
    print(f"{'-'*70}")
    
    for category, count in sorted_categories:
        percentage = (count / total_tokens) * 100
        examples = ', '.join(token_examples[category][:3])  # Show first 3 examples
        print(f"{category:<20} {count:<10} {percentage:<11.2f}% {examples}")
    
    print()
    
    # Language-specific summary
    language_tokens = {
        'English': categories['english'],
        'Hindi': categories['hindi'],
        'Santali': categories['santali'],
        'Numbers': categories['numbers'],
        'Punctuation': categories['punctuation'],
        'Control/Special': categories['control_tokens'] + categories['special_tokens'] + categories['byte_tokens'],
        'Other': categories['other']
    }
    
    print(f"LANGUAGE DISTRIBUTION SUMMARY:")
    print(f"{'-'*40}")
    for lang, count in language_tokens.items():
        percentage = (count / total_tokens) * 100
        if count > 0:  # Only show languages/categories that have tokens
            print(f"{lang:<15}: {count:>8,} ({percentage:>5.1f}%)")
    
    # Additional analysis for the three target languages
    print(f"\nTARGET LANGUAGES ANALYSIS:")
    print(f"{'-'*30}")
    target_total = categories['english'] + categories['hindi'] + categories['santali']
    if target_total > 0:
        eng_pct = (categories['english'] / target_total) * 100
        hin_pct = (categories['hindi'] / target_total) * 100
        san_pct = (categories['santali'] / target_total) * 100
        print(f"English  : {categories['english']:>6,} ({eng_pct:>5.1f}% of target languages)")
        print(f"Hindi    : {categories['hindi']:>6,} ({hin_pct:>5.1f}% of target languages)")
        print(f"Santali  : {categories['santali']:>6,} ({san_pct:>5.1f}% of target languages)")
        print(f"Total    : {target_total:>6,} ({(target_total/total_tokens)*100:>5.1f}% of all tokens)")
    else:
        print("No target language tokens detected. Check tokenizer training data.")

def main():
    """Main function to run the vocabulary analysis."""
    try:
        categories, token_examples = analyze_vocabulary()
        print_analysis_results(categories, token_examples)
        
        # Save detailed results to file
        with open('/home/yajat/Documents/LMA/vocab_analysis.txt', 'w', encoding='utf-8') as f:
            f.write("Detailed Vocabulary Analysis\n")
            f.write("="*50 + "\n\n")
            
            total_tokens = sum(categories.values())
            f.write(f"Total tokens: {total_tokens:,}\n\n")
            
            for category, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
                percentage = (count / total_tokens) * 100
                f.write(f"{category}: {count:,} ({percentage:.2f}%)\n")
                f.write(f"Examples: {', '.join(token_examples[category])}\n\n")
        
        print(f"\nDetailed results saved to: vocab_analysis.txt")
        
    except Exception as e:
        print(f"Error analyzing vocabulary: {e}")
        raise

if __name__ == "__main__":
    main()
