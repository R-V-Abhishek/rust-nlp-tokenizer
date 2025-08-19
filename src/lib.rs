use pyo3::prelude::*;
use std::collections::HashSet;
use regex::Regex;

/// Clean text by removing special characters and normalizing whitespace
#[pyfunction]
fn clean_text(text: &str) -> PyResult<String> {
    let cleaned = text
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
                c.to_lowercase().collect::<String>()
            } else {
                " ".to_string()
            }
        })
        .collect::<String>()
        // Normalize multiple spaces to single space
        .split_whitespace()
        .collect::<Vec<&str>>()
        .join(" ");
    
    Ok(cleaned)
}

/// Simple tokenizer that splits text into words
#[pyfunction]
fn tokenize(text: &str) -> PyResult<Vec<String>> {
    let tokens: Vec<String> = text
        .split_whitespace()
        .map(|s| s.to_string())
        .collect();
    
    Ok(tokens)
}

/// Super fast tokenizer using regex and optimized string operations
#[pyfunction]
fn fast_tokenize_v2(text: &str, remove_stop_words: Option<bool>) -> PyResult<Vec<String>> {
    // Use lazy_static for regex compilation (compile once, use many times)
    use std::sync::OnceLock;
    static REGEX: OnceLock<Regex> = OnceLock::new();
    let re = REGEX.get_or_init(|| Regex::new(r"[^\w\s]+").unwrap());
    
    // Basic English stop words as static set
    static STOP_WORDS: OnceLock<HashSet<&'static str>> = OnceLock::new();
    let stop_words = STOP_WORDS.get_or_init(|| {
        [
            "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
            "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
            "to", "was", "will", "with", "this", "but", "they", "have",
            "had", "what", "said", "each", "which", "do", "how", "their", "if",
        ].iter().cloned().collect()
    });
    
    let should_remove_stop_words = remove_stop_words.unwrap_or(false);
    
    // Use regex to clean, then split efficiently
    let cleaned = re.replace_all(text, " ");
    let tokens: Vec<String> = cleaned
        .to_lowercase()
        .split_whitespace()
        .filter(|word| {
            !word.is_empty() && 
            (!should_remove_stop_words || !stop_words.contains(word))
        })
        .map(|s| s.to_string())
        .collect();
    
    Ok(tokens)
}

/// Original fast tokenizer (character-by-character processing)
#[pyfunction]
fn fast_tokenize(text: &str, remove_stop_words: Option<bool>) -> PyResult<Vec<String>> {
    // Basic English stop words
    let stop_words: HashSet<&str> = [
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
        "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
        "to", "was", "will", "with", "the", "this", "but", "they", "have",
        "had", "what", "said", "each", "which", "do", "how", "their", "if",
        "up", "out", "many", "then", "them", "these", "so", "some", "her",
        "would", "make", "like", "into", "him", "time", "two", "more", "go",
        "no", "way", "could", "my", "than", "first", "been", "call", "who",
        "oil", "sit", "now", "find", "down", "day", "did", "get", "come",
        "made", "may", "part"
    ].iter().cloned().collect();
    
    let should_remove_stop_words = remove_stop_words.unwrap_or(false);
    
    let tokens: Vec<String> = text
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c.is_whitespace() {
                c.to_lowercase().collect::<String>()
            } else {
                " ".to_string()
            }
        })
        .collect::<String>()
        .split_whitespace()
        .filter(|word| {
            !word.is_empty() && 
            (!should_remove_stop_words || !stop_words.contains(word))
        })
        .map(|s| s.to_string())
        .collect();
    
    Ok(tokens)
}

/// Count word frequencies
#[pyfunction]
fn word_count(tokens: Vec<String>) -> PyResult<std::collections::HashMap<String, usize>> {
    let mut counts = std::collections::HashMap::new();
    for token in tokens {
        *counts.entry(token).or_insert(0) += 1;
    }
    Ok(counts)
}

/// Advanced text processing with multiple algorithms and options
#[pyfunction]
fn advanced_tokenize(
    text: &str,
    algorithm: Option<&str>, // "fast", "regex", or "thorough"
    remove_stop_words: Option<bool>,
    min_word_length: Option<usize>,
    max_words: Option<usize>,
) -> PyResult<Vec<String>> {
    let algo = algorithm.unwrap_or("regex");
    let min_len = min_word_length.unwrap_or(1);
    let max_count = max_words.unwrap_or(usize::MAX);
    
    let mut tokens = match algo {
        "regex" => fast_tokenize_v2(text, remove_stop_words)?,
        "thorough" => fast_tokenize(text, remove_stop_words)?,
        _ => fast_tokenize_v2(text, remove_stop_words)?, // default to regex
    };
    
    // Apply additional filters
    tokens.retain(|word| word.len() >= min_len);
    tokens.truncate(max_count);
    
    Ok(tokens)
}

/// All-in-one text processing pipeline
#[pyfunction]
fn process_text(
    text: &str, 
    remove_stop_words: Option<bool>,
    return_counts: Option<bool>
) -> PyResult<PyObject> {
    Python::with_gil(|py| {
        let tokens = fast_tokenize_v2(text, remove_stop_words)?;  // Use optimized version
        
        if return_counts.unwrap_or(false) {
            let counts = word_count(tokens)?;
            Ok(counts.into_pyobject(py)?.into())
        } else {
            Ok(tokens.into_pyobject(py)?.into())
        }
    })
}

/// A Python module implemented in Rust for fast NLP preprocessing.
#[pymodule]
fn rust_nlp(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(clean_text, m)?)?;
    m.add_function(wrap_pyfunction!(tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(fast_tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(fast_tokenize_v2, m)?)?;
    m.add_function(wrap_pyfunction!(word_count, m)?)?;
    m.add_function(wrap_pyfunction!(advanced_tokenize, m)?)?;
    m.add_function(wrap_pyfunction!(process_text, m)?)?;
    Ok(())
}
