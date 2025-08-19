#!/usr/bin/env python3
"""
Enhanced benchmark comparing Python vs different Rust implementations
"""

import time
import subprocess
import sys
import re
from collections import Counter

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

# Test the new optimized function
sample_text = """
Hello World! This is a test of the RUST-powered NLP tokenizer. 
It should handle various punctuation marks, numbers like 123, and 
normalize text efficiently. Let's see how fast it can process this text!
The quick brown fox jumps over the lazy dog. 
This sentence contains common stop words that we might want to filter out.
"""

print("\n🚀 Testing new optimized functions...")

# Test fast_tokenize_v2
print("\n8️⃣ Testing optimized fast_tokenize_v2...")
v2_tokens = rust_nlp.fast_tokenize_v2(sample_text, True)
print(f"V2 tokens ({len(v2_tokens)}): {v2_tokens[:8]}...")

# Test advanced_tokenize
print("\n9️⃣ Testing advanced_tokenize...")
advanced_tokens = rust_nlp.advanced_tokenize(
    sample_text, 
    "regex",      # algorithm
    True,         # remove stop words
    3,            # min word length
    20            # max words
)
print(f"Advanced tokens ({len(advanced_tokens)}): {advanced_tokens}")

print("\n" + "="*60)
print("📊 COMPREHENSIVE BENCHMARK: Python vs Rust Implementations")
print("="*60)

def python_tokenize(text, remove_stop_words=False):
    """Simple Python implementation"""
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

def python_tokenize_optimized(text, remove_stop_words=False):
    """Optimized Python implementation"""
    # Pre-compile regex (simulating what Rust does)
    import re
    
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
        "to", "was", "will", "with", "this", "but", "they", "have"
    }
    
    text = re.sub(r'[^\w\s]+', ' ', text.lower())
    tokens = text.split()
    
    if remove_stop_words:
        # Use set lookup for faster filtering
        tokens = [t for t in tokens if t and t not in stop_words]
        
    return tokens

# Create larger test text for meaningful benchmarking
large_text = sample_text * 2000  # Even bigger for clearer differences
iterations = 50

print(f"Testing with text of {len(large_text)} characters, {iterations} iterations each...")

# Python baseline
start_time = time.time()
for _ in range(iterations):
    python_result = python_tokenize(large_text, True)
python_time = time.time() - start_time

# Python optimized
start_time = time.time()
for _ in range(iterations):
    python_opt_result = python_tokenize_optimized(large_text, True)
python_opt_time = time.time() - start_time

# Rust original (character-by-character)
start_time = time.time()
for _ in range(iterations):
    rust_v1_result = rust_nlp.fast_tokenize(large_text, True)
rust_v1_time = time.time() - start_time

# Rust optimized (regex-based)
start_time = time.time()
for _ in range(iterations):
    rust_v2_result = rust_nlp.fast_tokenize_v2(large_text, True)
rust_v2_time = time.time() - start_time

# Rust advanced
start_time = time.time()
for _ in range(iterations):
    rust_advanced_result = rust_nlp.advanced_tokenize(large_text, "regex", True, 1, None)
rust_advanced_time = time.time() - start_time

# Results
print(f"\n📈 RESULTS:")
print(f"{'Method':<25} {'Time (s)':<12} {'Tokens':<8} {'Speedup vs Python':<20}")
print("-" * 70)

baseline_time = python_time
print(f"{'Python (baseline)':<25} {python_time:<12.4f} {len(python_result):<8} {'1.0x':<20}")
print(f"{'Python (optimized)':<25} {python_opt_time:<12.4f} {len(python_opt_result):<8} {baseline_time/python_opt_time:<20.1f}x")
print(f"{'Rust (char-by-char)':<25} {rust_v1_time:<12.4f} {len(rust_v1_result):<8} {baseline_time/rust_v1_time:<20.1f}x")
print(f"{'Rust (regex)':<25} {rust_v2_time:<12.4f} {len(rust_v2_result):<8} {baseline_time/rust_v2_time:<20.1f}x")
print(f"{'Rust (advanced)':<25} {rust_advanced_time:<12.4f} {len(rust_advanced_result):<8} {baseline_time/rust_advanced_time:<20.1f}x")

print(f"\n🏆 WINNER: ", end="")
times = [
    ("Python (baseline)", python_time),
    ("Python (optimized)", python_opt_time),
    ("Rust (char-by-char)", rust_v1_time),
    ("Rust (regex)", rust_v2_time),
    ("Rust (advanced)", rust_advanced_time),
]
winner = min(times, key=lambda x: x[1])
print(f"{winner[0]} - {winner[1]:.4f}s")

print(f"\n🎯 KEY LEARNINGS:")
print("1. Algorithm choice matters more than language sometimes!")
print("2. Python's built-in string operations are highly optimized")
print("3. Rust shines when you can avoid PyO3 conversion overhead")
print("4. Regex can be faster than character-by-character processing")
print("5. The 'fast' solution isn't always the obvious one!")

# Let's also test with a very specific NLP task where Rust might excel
print(f"\n🔬 STRESS TEST: Complex text processing...")

def complex_python_processing(text):
    """More complex processing that Rust might handle better"""
    # Multiple passes, complex operations
    text = re.sub(r'[^\w\s]', ' ', text.lower())
    words = text.split()
    
    # Filter by length, deduplicate, sort
    words = [w for w in words if len(w) > 2]
    words = list(set(words))  # deduplicate
    words.sort()
    return words[:50]  # top 50

def rust_equivalent(text):
    """Using Rust's advanced_tokenize for similar complexity"""
    tokens = rust_nlp.advanced_tokenize(text, "regex", False, 3, 50)
    # Convert to set and back to list to deduplicate, then sort
    unique_tokens = list(set(tokens))
    unique_tokens.sort()
    return unique_tokens[:50]

# Stress test
stress_iterations = 100
very_large_text = sample_text * 5000

start_time = time.time()
for _ in range(stress_iterations):
    complex_python_result = complex_python_processing(very_large_text)
complex_python_time = time.time() - start_time

start_time = time.time()
for _ in range(stress_iterations):
    rust_equiv_result = rust_equivalent(very_large_text)
rust_equiv_time = time.time() - start_time

print(f"Complex Python processing: {complex_python_time:.4f}s ({len(complex_python_result)} unique words)")
print(f"Rust equivalent:          {rust_equiv_time:.4f}s ({len(rust_equiv_result)} unique words)")
print(f"Rust speedup:             {complex_python_time/rust_equiv_time:.1f}x")

print("\n🎉 Benchmark completed! Check the results above.")
