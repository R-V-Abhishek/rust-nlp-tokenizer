#!/usr/bin/env python3
"""
Test script for the Rust NLP tokenizer
"""

import time
import subprocess
import sys

# Install the wheel first
try:
    subprocess.run([
        sys.executable, "-m", "pip", "install", 
        "target/wheels/rust_nlp_tokenizer-0.1.0-cp313-cp313-win_amd64.whl",
        "--force-reinstall"
    ], check=True)
    print("✅ Installed rust_nlp_tokenizer successfully!")
except subprocess.CalledProcessError as e:
    print(f"❌ Failed to install: {e}")
    sys.exit(1)

# Now test the tokenizer
try:
    import rust_nlp
    print("✅ Successfully imported rust_nlp!")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test data
sample_text = """
Hello World! This is a test of the RUST-powered NLP tokenizer. 
It should handle various punctuation marks, numbers like 123, and 
normalize text efficiently. Let's see how fast it can process this text!
The quick brown fox jumps over the lazy dog. 
This sentence contains common stop words that we might want to filter out.
"""

print("\n" + "="*50)
print("🚀 TESTING RUST NLP TOKENIZER")
print("="*50)

print(f"\nInput text:\n{repr(sample_text)}")

# Test 1: Basic text cleaning
print("\n1️⃣ Testing text cleaning...")
cleaned = rust_nlp.clean_text(sample_text)
print(f"Cleaned: {repr(cleaned)}")

# Test 2: Simple tokenization
print("\n2️⃣ Testing simple tokenization...")
tokens = rust_nlp.tokenize(cleaned)
print(f"Tokens ({len(tokens)}): {tokens[:10]}..." if len(tokens) > 10 else f"Tokens: {tokens}")

# Test 3: Fast tokenization without stop words
print("\n3️⃣ Testing fast tokenization (keeping stop words)...")
fast_tokens = rust_nlp.fast_tokenize(sample_text, False)
print(f"Fast tokens ({len(fast_tokens)}): {fast_tokens[:10]}..." if len(fast_tokens) > 10 else f"Fast tokens: {fast_tokens}")

# Test 4: Fast tokenization with stop word removal
print("\n4️⃣ Testing fast tokenization (removing stop words)...")
no_stop_tokens = rust_nlp.fast_tokenize(sample_text, True)
print(f"No-stop tokens ({len(no_stop_tokens)}): {no_stop_tokens[:10]}..." if len(no_stop_tokens) > 10 else f"No-stop tokens: {no_stop_tokens}")

# Test 5: Word counting
print("\n5️⃣ Testing word counting...")
word_counts = rust_nlp.word_count(fast_tokens)
print(f"Word counts (top 10): {dict(list(word_counts.items())[:10])}")

# Test 6: All-in-one processing (return tokens)
print("\n6️⃣ Testing all-in-one processing (tokens)...")
processed_tokens = rust_nlp.process_text(sample_text, True, False)
print(f"Processed tokens ({len(processed_tokens)}): {processed_tokens[:8]}...")

# Test 7: All-in-one processing (return counts)
print("\n7️⃣ Testing all-in-one processing (counts)...")
processed_counts = rust_nlp.process_text(sample_text, True, True)
print(f"Processed counts (top 8): {dict(list(processed_counts.items())[:8])}")

print("\n" + "="*50)
print("🎉 ALL TESTS COMPLETED!")
print("="*50)

# Benchmark section
def benchmark_python_vs_rust():
    print("\n📊 BENCHMARK: Python vs Rust")
    print("="*30)
    
    # Python implementation
    import re
    import string
    from collections import Counter
    
    def python_tokenize(text, remove_stop_words=False):
        # Simple Python equivalent
        stop_words = {
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
            "to", "was", "will", "with", "this", "but", "they", "have"
        }
        
        # Clean and tokenize
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        tokens = text.split()
        
        if remove_stop_words:
            tokens = [t for t in tokens if t not in stop_words]
            
        return tokens
    
    # Create a larger test text
    large_text = sample_text * 1000  # Make it bigger for meaningful benchmark
    
    # Benchmark Python
    start_time = time.time()
    for _ in range(100):
        python_result = python_tokenize(large_text, True)
    python_time = time.time() - start_time
    
    # Benchmark Rust
    start_time = time.time()
    for _ in range(100):
        rust_result = rust_nlp.fast_tokenize(large_text, True)
    rust_time = time.time() - start_time
    
    print(f"Python time (100 iterations): {python_time:.4f}s")
    print(f"Rust time (100 iterations):   {rust_time:.4f}s")
    
    speedup = python_time / rust_time
    print(f"🚀 Rust is {speedup:.1f}x faster!")
    
    print(f"Python result length: {len(python_result)}")
    print(f"Rust result length:   {len(rust_result)}")

# Run benchmark
benchmark_python_vs_rust()
